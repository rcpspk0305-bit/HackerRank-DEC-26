"""CLI entry point to run the marketing allocation agent with media pre-warm, checkpoint/resume, and trace-based reporting."""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import solve_case  # noqa: E402
from data_tools import DatasetStore  # noqa: E402
from media_tools import MediaCache, prewarm_media_cache  # noqa: E402
from retry_utils import build_genai_client  # noqa: E402
from schemas import OUTPUT_CSV_COLUMNS, CampaignPlanOutput, CaseTrace, MarketingRequest  # noqa: E402
from usage import UsageTracker  # noqa: E402
from verifier import verify_plan  # noqa: E402


def _load_valid_checkpoint(
    req: MarketingRequest,
    store: DatasetStore,
    traces_dir: Path,
    allow_offline_fallback: bool = False,
) -> tuple[CampaignPlanOutput, CaseTrace] | None:
    """Return (plan, trace) if traces/<case_id>.json exists, is clean, and passes verify_plan."""
    trace_path = traces_dir / f"{req.case_id}.json"
    if not trace_path.exists():
        return None
    try:
        trace = CaseTrace.model_validate_json(trace_path.read_text(encoding="utf-8"))
        if trace.final_plan is None or trace.case_id != req.case_id:
            return None
        if not allow_offline_fallback:
            has_unrecovered_api_err = (
                any(i.code == "API_ERROR" for vr in trace.verifier_history for i in vr.issues)
                and not any(
                    (c.provider.startswith("Google GenAI") or c.provider.startswith("OpenRouter"))
                    and not c.purpose.endswith(":error")
                    and (c.input_tokens > 0 or c.output_tokens > 0)
                    for c in trace.model_calls
                )
            )
            if trace.used_deterministic_fallback or has_unrecovered_api_err:
                return None
        plan = CampaignPlanOutput.model_validate(trace.final_plan)
    except Exception:
        return None

    evidence = store.build_case_evidence(req)
    vres = verify_plan(plan, req, evidence)
    if not vres.passed:
        return None
    if trace.retrieved_source_ids:
        trace_ids = set(trace.retrieved_source_ids)
        if any(ref.source_id not in trace_ids for ref in plan.evidence_refs):
            return None
    return plan, trace


def _rebuild_usage_tracker(
    media_cache: MediaCache,
    traces: list[CaseTrace],
    store: DatasetStore | None = None,
) -> UsageTracker:
    """Rebuild full-run UsageTracker deterministically from pre-warm media cache + all completed traces."""
    tracker = UsageTracker()
    seen_media_purposes: set[str] = set()
    prewarm_paths: set[str] = set()
    for mcall in media_cache.prewarm_usages():
        tracker.record(mcall)
        seen_media_purposes.add(mcall.purpose)
        if mcall.purpose.startswith("media_extract:"):
            prewarm_paths.add(mcall.purpose.split("media_extract:", 1)[1])

    for tr in traces:
        for call in tr.model_calls:
            if call.purpose.endswith(":error") and call.input_tokens == 0 and call.output_tokens == 0:
                continue
            if call.purpose.startswith("media_extract:"):
                if call.purpose in seen_media_purposes:
                    continue
                target = call.purpose.split("media_extract:", 1)[1]
                if store is not None and target in store.ads_by_id:
                    ad_paths = [
                        p.strip()
                        for p in (store.ads_by_id[target].get("media_path") or "").splitlines()
                        if p.strip()
                    ]
                    if ad_paths and all(p in prewarm_paths for p in ad_paths):
                        continue
                seen_media_purposes.add(call.purpose)
            tracker.record(call)
    return tracker


async def run_pipeline(
    requests_csv: Path,
    output_csv: Path,
    traces_dir: Path,
    usage_report_path: Path,
    concurrency: int = 3,
    limit: int | None = None,
    cases_filter: set[str] | None = None,
    run_label: str = "Scored Run",
    allow_offline_fallback: bool = False,
    force: bool = False,
    media_cache_path: Path | None = None,
) -> list[CampaignPlanOutput]:
    load_dotenv(REPO_ROOT / ".env", override=True)
    dataset_dir = REPO_ROOT / "dataset"
    store = DatasetStore(dataset_dir)
    requests = store.load_requests(requests_csv)
    if cases_filter:
        requests = [r for r in requests if r.case_id in cases_filter]
    if limit is not None:
        requests = requests[:limit]

    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not gemini_key and not openrouter_key and not allow_offline_fallback:
        raise SystemExit(
            "Neither GEMINI_API_KEY nor OPENROUTER_API_KEY is set. Add GEMINI_API_KEY and/or OPENROUTER_API_KEY (and optional SARVAM_API_KEY) to .env at the repo root before running."
        )
    gemini_client = build_genai_client(gemini_key) if gemini_key else None
    media_cache = MediaCache(media_cache_path or (CODE_DIR / ".media_cache.json"))
    live_usage = UsageTracker()

    # 1. Pre-warm all 88 unique files in dataset/media/ once before the case loop starts
    if gemini_client is not None or openrouter_key:
        async with httpx.AsyncClient(timeout=60.0) as prewarm_http:
            warmed = await prewarm_media_cache(
                store=store,
                gemini_client=gemini_client,
                cache=media_cache,
                usage_tracker=live_usage,
                concurrency=min(max(1, concurrency), 4),
                openrouter_key=openrouter_key,
                http_client=prewarm_http,
            )
        if warmed:
            print(f"[prewarm] Extracted and cached {len(warmed)} new media file(s) into {media_cache.cache_path}")

    # 2. Check existing traces for resume/checkpointing unless --force is passed
    results: list[CampaignPlanOutput | None] = [None] * len(requests)
    traces: list[CaseTrace | None] = [None] * len(requests)
    pending_indices: list[int] = []

    for idx, req in enumerate(requests):
        if not force:
            ckpt = _load_valid_checkpoint(
                req=req,
                store=store,
                traces_dir=traces_dir,
                allow_offline_fallback=allow_offline_fallback,
            )
            if ckpt is not None:
                results[idx], traces[idx] = ckpt
                continue
        pending_indices.append(idx)

    resumed_count = len(requests) - len(pending_indices)
    if resumed_count > 0:
        print(
            f"[resume] Reusing {resumed_count}/{len(requests)} verified checkpoint traces; "
            f"running {len(pending_indices)} remaining case(s)."
        )

    if pending_indices:
        sem = asyncio.Semaphore(max(1, concurrency))
        completed_live = 0
        total_pending = len(pending_indices)

        async with httpx.AsyncClient(timeout=45.0) as http_client:

            async def _worker(idx: int) -> None:
                nonlocal completed_live
                req = requests[idx]
                async with sem:
                    plan, trace = await solve_case(
                        req=req,
                        store=store,
                        gemini_client=gemini_client,
                        media_cache=media_cache,
                        usage_tracker=live_usage,
                        traces_dir=traces_dir,
                        http_client=http_client,
                    )
                    results[idx] = plan
                    traces[idx] = trace
                    completed_live += 1
                    if completed_live % 10 == 0 or completed_live == total_pending:
                        print(
                            f"[progress] {completed_live}/{total_pending} live cases done "
                            f"({resumed_count + completed_live}/{len(requests)} total)"
                        )

            await asyncio.gather(*(_worker(i) for i in pending_indices))

    # 3. Rebuild output.csv and usage_report.md from all completed traces in exact request order
    plans = [p for p in results if p is not None]
    completed_traces = [t for t in traces if t is not None]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())

    full_usage = _rebuild_usage_tracker(media_cache, completed_traces, store=store)
    full_usage.write_report(usage_report_path, num_requests=len(plans), run_label=run_label)
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate marketing allocation agent.")
    parser.add_argument("--sample", action="store_true", help="Run against dataset/sample_marketing_requests.csv")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--usage-report", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case_ids")
    parser.add_argument("--force", action="store_true", help="Re-run all cases even if valid checkpoint traces exist")
    parser.add_argument("--allow-offline-fallback", action="store_true", help="Allow deterministic fallback without GEMINI_API_KEY")
    args = parser.parse_args()

    is_subset = bool(args.cases or args.limit is not None)
    if args.sample:
        req_csv = args.input or (REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        out_csv = args.output or (CODE_DIR / "evaluation" / "sample_run_output.csv")
        traces_dir = args.traces_dir or (CODE_DIR / "evaluation" / "traces_sample")
        usage_md = args.usage_report or (CODE_DIR / "evaluation" / "usage_report_sample.md")
        label = "Sample Subset Run" if is_subset else "Sample 37 Run"
    elif is_subset:
        req_csv = args.input or (REPO_ROOT / "dataset" / "marketing_requests.csv")
        out_csv = args.output or (CODE_DIR / "evaluation" / "subset_run_output.csv")
        traces_dir = args.traces_dir or (CODE_DIR / "evaluation" / "traces")
        usage_md = args.usage_report or (CODE_DIR / "evaluation" / "usage_report_subset.md")
        label = "Scored Subset Run"
    else:
        req_csv = args.input or (REPO_ROOT / "dataset" / "marketing_requests.csv")
        out_csv = args.output or (REPO_ROOT / "output.csv")
        traces_dir = args.traces_dir or (CODE_DIR / "evaluation" / "traces")
        usage_md = args.usage_report or (CODE_DIR / "evaluation" / "usage_report.md")
        label = "Scored 500 Run"

    cases_filter = {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None
    plans = asyncio.run(
        run_pipeline(
            requests_csv=req_csv,
            output_csv=out_csv,
            traces_dir=traces_dir,
            usage_report_path=usage_md,
            concurrency=args.concurrency,
            limit=args.limit,
            cases_filter=cases_filter,
            run_label=label,
            allow_offline_fallback=args.allow_offline_fallback,
            force=args.force,
        )
    )
    print(f"Wrote {len(plans)} rows to {out_csv} and usage report to {usage_md}")


if __name__ == "__main__":
    main()
