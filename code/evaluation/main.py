"""Evaluator combining deterministic verifier.py checks, sarvam-prism trace judging, and borderline gemini-4-neon escalation."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_tools import CaseEvidence, DatasetStore  # noqa: E402
from decision_gate import MAX_STATE_CHARS, SARVAM_SYSTEMONE_URL, build_gate_state_text  # noqa: E402
from openrouter_tools import (  # noqa: E402
    GEMINI_FREE_ESCALATION_MODELS,
    OPENROUTER_FREE_ESCALATION_MODELS,
    gemini_supports_thinking,
    openrouter_chat_completion,
)
from retry_utils import (  # noqa: E402
    MAX_HTTP_RETRIES,
    MODEL_COOLDOWN,
    MODEL_RATE_LIMITER,
    atomic_write_json,
    build_genai_client,
    is_non_retryable_quota_error,
    post_with_retries,
    with_backoff_retries,
)
from schemas import (  # noqa: E402
    OUTPUT_CSV_COLUMNS,
    AllocationItem,
    CampaignPlanOutput,
    CaseTrace,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    EvidenceRef,
    MarketingRequest,
)
from skills.budget_allocation import strip_json_fences  # noqa: E402
from verifier import verify_plan  # noqa: E402

JUDGE_ESCALATION_MODEL = "gemini-3.8-flash"


def parse_plan_from_csv_row(row: dict[str, str]) -> CampaignPlanOutput:
    return CampaignPlanOutput(
        case_id=row["case_id"],
        allocations=[AllocationItem.model_validate(x) for x in json.loads(row["allocations_json"])],
        unallocated_budget_usd=float(row["unallocated_budget_usd"]),
        decision_metrics=[
            DecisionMetricItem.model_validate(x) for x in json.loads(row["decision_metrics_json"])
        ],
        creative_recommendations=[
            CreativeRecommendation.model_validate(x)
            for x in json.loads(row["creative_recommendations_json"])
        ],
        comparisons=[ComparisonItem.model_validate(x) for x in json.loads(row["comparisons_json"])],
        evidence_refs=[EvidenceRef.model_validate(x) for x in json.loads(row["evidence_refs_json"])],
        rationale=row["rationale"],
    )


def _norm_alloc_set(allocs: list[AllocationItem]) -> tuple[tuple[str, str, float], ...]:
    return tuple(
        sorted((a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2)) for a in allocs)
    )


def _build_judge_state(
    req: MarketingRequest,
    plan: CampaignPlanOutput,
    trace: CaseTrace | None,
    evidence: CaseEvidence,
) -> str:
    base_state = build_gate_state_text(req, evidence)
    tool_summary = (
        [f"{tc.name}({tc.summary})" for tc in trace.tool_calls] if trace else ["no_trace_recorded"]
    )
    plan_summary = {
        "case_id": plan.case_id,
        "allocations": [a.model_dump(mode="json") for a in plan.allocations],
        "unallocated_budget_usd": plan.unallocated_budget_usd,
        "creative_recommendations": [c.model_dump(mode="json") for c in plan.creative_recommendations],
        "comparisons": [c.model_dump(mode="json") for c in plan.comparisons],
        "evidence_refs_count": len(plan.evidence_refs),
        "cited_source_ids": [r.source_id for r in plan.evidence_refs[:25]],
        "rationale": plan.rationale,
    }
    combined = (
        f"{base_state[:48_000]}\n\n"
        f"AGENT TRACE TOOLS: {', '.join(tool_summary)}\n\n"
        f"SUBMITTED CAMPAIGN PLAN (passed deterministic verifier):\n"
        f"{json.dumps(plan_summary, ensure_ascii=False, indent=2)}"
    )
    return combined[:MAX_STATE_CHARS]


async def _judge_case_with_prism(
    req: MarketingRequest,
    plan: CampaignPlanOutput,
    trace: CaseTrace | None,
    evidence: CaseEvidence,
    http_client: httpx.AsyncClient,
    sarvam_key: str,
) -> dict[str, Any]:
    """Run sarvam-prism System 1 trace judge using strictly compliant /v2/systemone schema and raw probabilities."""
    state = _build_judge_state(req, plan, trace, evidence)
    questions: dict[str, dict[str, Any]] = {
        "evidence_grounded": {
            "type": "noul",
            "instructions": (
                "Did the agent retrieve the relevant brief, metrics, and creatives for the right scopes "
                "and ground every claim in cutoff evidence (`reported_on <= as_of`)?"
            ),
        },
        "question_answered": {
            "type": "noul",
            "instructions": (
                "Does the submitted plan (allocations, creative_recommendations, comparisons, rationale) "
                "accurately address every part of the client's question, including creative details or test cost/timing when requested?"
            ),
        },
        "verdict_choice": {
            "type": "choice",
            "instructions": "What evaluation verdict does this agent trace and campaign plan deserve?",
            "criteria": {
                "PASS": "Evidence retrieval, metric calculations, creative/test reasoning, and budget allocation fully and accurately answer the client request within all limits.",
                "WARN": "Budget and limits are valid, but the rationale, creative detail, or test analysis has minor omissions or ambiguities.",
                "FAIL": "Major reasoning defect, contradicted evidence, unaddressed core question, or unsupported claim.",
            },
        },
    }
    payload = {"model": "sarvam-prism", "state": state, "questions": questions}
    resp = await post_with_retries(
        http_client,
        SARVAM_SYSTEMONE_URL,
        headers={"api-subscription-key": sarvam_key, "Content-Type": "application/json"},
        json_payload=payload,
        max_retries=MAX_HTTP_RETRIES,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"sarvam-prism judge HTTP {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    answers = data.get("answers", {})
    ev_p = float((answers.get("evidence_grounded") or {}).get("noul", 0.5))
    qa_p = float((answers.get("question_answered") or {}).get("noul", 0.5))
    vc = answers.get("verdict_choice") or {}
    probs = {str(k): float(v) for k, v in (vc.get("probabilities") or {}).items()}
    choice = str(vc.get("choice") or (max(probs, key=probs.get) if probs else "PASS")).upper()
    if choice not in ("PASS", "WARN", "FAIL"):
        choice = "PASS"
    raw_p = float(probs[choice]) if choice in probs else 0.5
    return {
        "verdict": choice,
        "p": raw_p,
        "evidence_p": ev_p,
        "question_p": qa_p,
        "judge": "sarvam-prism",
        "reason": f"Prism {choice} (p={raw_p:.2f}, evidence={ev_p:.2f}, completeness={qa_p:.2f})",
    }


def _call_gemini_judge_sync(
    gemini_client: genai.Client,
    model: str,
    prompt_text: str,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"response_mime_type": "application/json"}
    if gemini_supports_thinking(model):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)
    cfg = types.GenerateContentConfig(**kwargs)
    resp = gemini_client.models.generate_content(
        model=model,
        contents=prompt_text,
        config=cfg,
    )
    raw = strip_json_fences(resp.text or "{}")
    return json.loads(raw)


async def _escalate_judge_to_neon(
    req: MarketingRequest,
    plan: CampaignPlanOutput,
    trace: CaseTrace | None,
    evidence: CaseEvidence,
    gemini_client: genai.Client | None,
    prism_res: dict[str, Any],
) -> dict[str, Any]:
    """Escalate borderline (0.35 < p < 0.85) Prism trace verdicts to high-reasoning free models (OpenRouter :free + Gemini Free Tier)."""
    state = _build_judge_state(req, plan, trace, evidence)
    prompt = (
        "You are the senior evaluation auditor for a marketing allocation agent.\n"
        "Deterministic checks (budget conservation, eligibility, scope/ad caps, secondary limits, metric math, "
        "and as_of cutoff citations) ALREADY PASSED.\n"
        f"System 1 judge (sarvam-prism) returned a borderline score: {json.dumps(prism_res)}.\n\n"
        "Audit the case evidence, agent trace, and submitted plan across Evidence, Reasoning, and Decision:\n"
        "- PASS: Plan accurately answers every part of the client's question with sound evidence and test/creative grounding.\n"
        "- WARN: Plan respects all hard constraints and core allocation, but omits a secondary detail or minor nuance.\n"
        "- FAIL: Plan makes an unsupported claim, contradicts completed A/B or creative evidence, or misses a core question requirement.\n\n"
        f"{state}\n\n"
        'Return ONLY JSON: {"verdict": "PASS" | "WARN" | "FAIL", "reason": "concise 1-sentence justification"}'
    )

    parsed: dict[str, Any] | None = None
    served_judge_model = JUDGE_ESCALATION_MODEL
    last_err: Exception | None = None
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    if gemini_client is not None:
        free_judge_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            JUDGE_ESCALATION_MODEL,
            "gemma-4-26b-a4b-it",
        ]
        for cand in MODEL_COOLDOWN.filter_available(free_judge_models):
            try:
                async def _paced_judge_call(m: str = cand):
                    await MODEL_RATE_LIMITER.acquire(m)
                    return await asyncio.to_thread(_call_gemini_judge_sync, gemini_client, m, prompt)

                parsed = await with_backoff_retries(
                    _paced_judge_call,
                    max_retries=MAX_HTTP_RETRIES,
                )
                served_judge_model = cand
                break
            except Exception as exc:
                last_err = exc
                msg_s = str(exc)
                if is_non_retryable_quota_error(msg_s) or "404" in msg_s:
                    MODEL_COOLDOWN.mark_exhausted(cand)
                else:
                    MODEL_COOLDOWN.mark_cooldown(cand, 90.0)

    if parsed is None and or_key:
        async with httpx.AsyncClient(timeout=60.0) as or_http:
            try:
                msg, served_model, _, _, _, _, _ = await openrouter_chat_completion(
                    http_client=or_http,
                    api_key=or_key,
                    messages=[{"role": "user", "content": prompt}],
                    candidate_models=OPENROUTER_FREE_ESCALATION_MODELS,
                    reasoning_effort="high",
                    json_mode=False,
                )
                parsed = json.loads(strip_json_fences(str(msg.get("content") or "{}")))
                served_judge_model = served_model
            except Exception as exc:
                last_err = exc

    if parsed is None:
        raise RuntimeError(f"Escalation judge failed across free pools: {last_err}")

    verdict = str(parsed.get("verdict") or prism_res.get("verdict") or "PASS").upper()
    if verdict not in ("PASS", "WARN", "FAIL"):
        verdict = "WARN"
    reason = str(parsed.get("reason") or f"Audited by {served_judge_model}.").strip()
    base_judge = str(prism_res.get("judge") or "sarvam-prism")
    p_disp = prism_res.get("p")
    prefix = f"{base_judge}({float(p_disp):.2f})" if isinstance(p_disp, (int, float)) else base_judge
    return {
        "verdict": verdict,
        "p": p_disp,
        "judge": f"{prefix}->{served_judge_model}",
        "escalated": True,
        "reason": f"{served_judge_model} {verdict}: {reason}",
    }


def _judge_cache_key(cid: str, row: dict[str, str], trace: CaseTrace | None = None) -> str:
    tools_sig = [tc.name for tc in trace.tool_calls] if trace else []
    canonical = json.dumps({"v": 2, "row": row, "tools": tools_sig}, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{cid}:{digest}"


def _is_cacheable_judge_result(res: dict[str, Any]) -> bool:
    j = str(res.get("judge") or "")
    return bool(j) and "error" not in j and j != "no-prism"


async def _run_llm_judges(
    items_to_judge: list[tuple[MarketingRequest, CampaignPlanOutput, CaseTrace | None, CaseEvidence, dict[str, str]]],
    sarvam_key: str,
    gemini_key: str,
    judge_cache_path: Path,
    concurrency: int = 8,
    force_judge: bool = False,
) -> dict[str, dict[str, Any]]:
    cache_data: dict[str, dict[str, Any]] = {}
    if not force_judge and judge_cache_path.exists():
        try:
            loaded = json.loads(judge_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
        except Exception:
            cache_data = {}

    cache_lock = threading.Lock()
    dirty_count = 0
    gemini_client = build_genai_client(gemini_key) if gemini_key else None
    results: dict[str, dict[str, Any]] = {}
    sem = asyncio.Semaphore(max(1, concurrency))

    try:
        async with httpx.AsyncClient(timeout=45.0) as http_client:

            async def _judge_one(
                req: MarketingRequest,
                plan: CampaignPlanOutput,
                trace: CaseTrace | None,
                evidence: CaseEvidence,
                row: dict[str, str],
            ) -> None:
                nonlocal dirty_count
                cid = req.case_id
                ckey = _judge_cache_key(cid, row, trace)
                cached_entry = cache_data.get(ckey) if not force_judge else None
                if isinstance(cached_entry, dict) and _is_cacheable_judge_result(cached_entry):
                    results[cid] = cached_entry
                    return

                async with sem:
                    prism_res: dict[str, Any]
                    if sarvam_key:
                        try:
                            prism_res = await _judge_case_with_prism(
                                req, plan, trace, evidence, http_client, sarvam_key
                            )
                        except Exception as exc:
                            prism_res = {
                                "verdict": "WARN",
                                "p": 0.50,
                                "judge": "sarvam-prism-error",
                                "reason": f"Prism judge error: {exc}",
                            }
                    else:
                        prism_res = {
                            "verdict": "PASS",
                            "p": 0.50,
                            "judge": "no-prism",
                            "reason": "SARVAM_API_KEY absent; escalating directly.",
                        }

                    p_val = float(prism_res.get("p", 0.5))
                    final_res = prism_res
                    or_env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
                    if 0.35 < p_val < 0.85 and (gemini_client is not None or or_env_key):
                        try:
                            final_res = await _escalate_judge_to_neon(
                                req, plan, trace, evidence, gemini_client, prism_res
                            )
                        except Exception as exc:
                            final_res = {
                                **prism_res,
                                "verdict": "WARN" if prism_res.get("verdict") == "PASS" else prism_res.get("verdict", "WARN"),
                                "judge": f"sarvam-prism({p_val:.2f})->escalation-error",
                                "reason": f"{prism_res.get('reason')}; Escalation error: {exc}",
                            }

                    results[cid] = final_res
                    if _is_cacheable_judge_result(final_res):
                        flush_snapshot: dict[str, Any] | None = None
                        with cache_lock:
                            cache_data[ckey] = final_res
                            dirty_count += 1
                            if dirty_count % 20 == 0:
                                flush_snapshot = dict(cache_data)
                        if flush_snapshot is not None:
                            await asyncio.to_thread(atomic_write_json, judge_cache_path, flush_snapshot)

            await asyncio.gather(*(_judge_one(*item) for item in items_to_judge))
    finally:
        with cache_lock:
            final_snapshot = dict(cache_data) if dirty_count > 0 else None
        if final_snapshot is not None:
            atomic_write_json(judge_cache_path, final_snapshot)

    return results


def evaluate_run(
    requests_csv: Path,
    predictions_csv: Path,
    traces_dir: Path,
    output_md: Path,
    ground_truth_csv: Path | None = None,
    usage_report_path: Path | None = None,
    *,
    enable_llm_judge: bool = False,
    judge_concurrency: int = 8,
    sarvam_key: str | None = None,
    gemini_key: str | None = None,
    judge_cache_path: Path | None = None,
    force_judge: bool = False,
) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=True)
    resolved_sarvam = sarvam_key if sarvam_key is not None else os.environ.get("SARVAM_API_KEY", "").strip()
    resolved_gemini = (
        gemini_key
        if gemini_key is not None
        else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    )
    resolved_openrouter = os.environ.get("OPENROUTER_API_KEY", "").strip()
    resolved_cache = judge_cache_path or (EVAL_DIR / ".judge_cache.json")

    store = DatasetStore(REPO_ROOT / "dataset")
    requests = store.load_requests(requests_csv)

    with open(predictions_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        pred_rows = {r["case_id"]: r for r in reader}

    gt_rows: dict[str, dict[str, str]] = {}
    if ground_truth_csv and ground_truth_csv.exists():
        with open(ground_truth_csv, encoding="utf-8", newline="") as f:
            gt_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    header_ok = header == OUTPUT_CSV_COLUMNS
    pre_records: list[dict[str, Any]] = []
    items_to_judge: list[tuple[MarketingRequest, CampaignPlanOutput, CaseTrace | None, CaseEvidence, dict[str, str]]] = []
    fail_categories: dict[str, list[str]] = defaultdict(list)

    bench_counts: Counter[str] = Counter()
    ref_counts: list[int] = []
    key_ref_recalls: list[float] = []
    total_cases = len(requests)

    for req in requests:
        cid = req.case_id
        row = pred_rows.get(cid)
        if row is None:
            pre_records.append(
                {
                    "case_id": cid,
                    "det_verdict": "FAIL",
                    "reasons": ["Missing case_id row in predictions CSV"],
                    "trace_note": "No trace",
                    "gt_diffs": [],
                }
            )
            fail_categories["MISSING_ROW"].append(cid)
            continue

        try:
            plan = parse_plan_from_csv_row(row)
        except Exception as exc:
            pre_records.append(
                {
                    "case_id": cid,
                    "det_verdict": "FAIL",
                    "reasons": [f"Schema parse error: {exc}"],
                    "trace_note": "Parse failed",
                    "gt_diffs": [],
                }
            )
            fail_categories["SCHEMA_ERROR"].append(cid)
            continue

        evidence = store.build_case_evidence(req)
        vres = verify_plan(plan, req, evidence)

        trace_path = traces_dir / f"{cid}.json"
        trace: CaseTrace | None = None
        trace_note = "trace missing"
        trace_issues: list[str] = []
        trace_warnings: list[str] = []
        if trace_path.exists():
            trace = CaseTrace.model_validate_json(trace_path.read_text(encoding="utf-8"))
            gate_info = (
                f"{trace.gate_result.provider}:{trace.gate_result.action_choice}({trace.gate_result.action_confidence:.2f})"
                if trace.gate_result
                else "no-gate"
            )
            trace_note = (
                f"gate={gate_info}, skills={trace.active_skills}, tools={len(trace.tool_calls)}, "
                f"media={len(trace.media_observations)}, retries={trace.retries}, neon={trace.escalated_to_neon}, "
                f"tokens={trace.total_input_tokens}+{trace.total_output_tokens}"
            )
            trace_ids = set(trace.retrieved_source_ids)
            for ref in plan.evidence_refs:
                if ref.source_id not in trace_ids:
                    trace_issues.append(f"TRACE_MISSING_REF:{ref.source_id}")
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
                trace_warnings.append("DETERMINISTIC_FALLBACK_USED: LLM synthesis did not complete; used deterministic fallback")

        all_issues = [f"{i.code}: {i.message}" for i in vres.issues] + trace_issues
        if not header_ok:
            all_issues.insert(0, f"HEADER_MISMATCH: {header}")
        for i in vres.issues:
            fail_categories[i.code].append(cid)
        for ti in trace_issues:
            fail_categories[ti.split(":")[0]].append(cid)

        det_ok = vres.passed and not trace_issues and header_ok
        det_verdict = "PASS" if det_ok else "FAIL"
        if det_ok and trace_warnings:
            det_verdict = "WARN"
            fail_categories["WARN_API_FALLBACK"].append(cid)

        # Ground-truth sample comparison
        gt_diffs: list[str] = []
        if cid in gt_rows:
            gt = parse_plan_from_csv_row(gt_rows[cid])
            if _norm_alloc_set(plan.allocations) == _norm_alloc_set(gt.allocations):
                bench_counts["alloc_exact"] += 1
            else:
                gt_diffs.append("alloc_mismatch")
                fail_categories["BENCH_ALLOC_MISMATCH"].append(cid)

            if abs(float(plan.unallocated_budget_usd) - float(gt.unallocated_budget_usd)) <= 0.01:
                bench_counts["unalloc_exact"] += 1
            else:
                gt_diffs.append("unalloc_mismatch")
                fail_categories["BENCH_UNALLOC_MISMATCH"].append(cid)

            gt_dm_keys = {(d.ad_variant_id, d.scope.scope_id) for d in gt.decision_metrics}
            pred_dm_keys = {(d.ad_variant_id, d.scope.scope_id) for d in plan.decision_metrics}
            if gt_dm_keys == pred_dm_keys:
                bench_counts["dm_pairs_exact"] += 1
            else:
                gt_diffs.append("dm_pairs_mismatch")
                fail_categories["BENCH_DM_PAIRS_MISMATCH"].append(cid)

            if bool(plan.creative_recommendations) == bool(gt.creative_recommendations):
                bench_counts["crec_presence_match"] += 1
            else:
                gt_diffs.append("crec_presence_mismatch")
                fail_categories["BENCH_CREC_PRESENCE_MISMATCH"].append(cid)

            gt_comp_sig = sorted((c.status, c.comparison_id, c.fits_budget) for c in gt.comparisons)
            pred_comp_sig = sorted((c.status, c.comparison_id, c.fits_budget) for c in plan.comparisons)
            if gt_comp_sig == pred_comp_sig:
                bench_counts["comp_sig_match"] += 1
            else:
                gt_diffs.append("comp_sig_mismatch")
                fail_categories["BENCH_COMP_MISMATCH"].append(cid)

            ref_counts.append(len(plan.evidence_refs))
            key_prefixes = ("case_", "scope_", "ad-limit_", "ab-test_", "video-segment_")
            gt_key_refs = {r.source_id for r in gt.evidence_refs if r.source_id.startswith(key_prefixes)}
            pred_key_refs = {r.source_id for r in plan.evidence_refs if r.source_id.startswith(key_prefixes)}
            if gt_key_refs:
                key_ref_recalls.append(len(gt_key_refs & pred_key_refs) / len(gt_key_refs))

        if det_ok and enable_llm_judge and (resolved_sarvam or resolved_gemini or resolved_openrouter):
            items_to_judge.append((req, plan, trace, evidence, row))

        pre_records.append(
            {
                "case_id": cid,
                "det_verdict": det_verdict,
                "reasons": all_issues + trace_warnings,
                "trace_note": trace_note,
                "gt_diffs": gt_diffs,
            }
        )

    judge_results: dict[str, dict[str, Any]] = {}
    if items_to_judge:
        judge_results = asyncio.run(
            _run_llm_judges(
                items_to_judge=items_to_judge,
                sarvam_key=resolved_sarvam,
                gemini_key=resolved_gemini,
                judge_cache_path=resolved_cache,
                concurrency=judge_concurrency,
                force_judge=force_judge,
            )
        )

    verdicts: list[dict[str, Any]] = []
    neon_escalations = 0
    for rec in pre_records:
        cid = rec["case_id"]
        verdict = rec["det_verdict"]
        reasons = list(rec["reasons"])
        judge_label = "verifier-only"

        jres = judge_results.get(cid)
        if jres is not None:
            judge_label = str(jres.get("judge") or "sarvam-prism")
            if jres.get("escalated"):
                neon_escalations += 1
            j_verdict = str(jres.get("verdict") or "PASS").upper()
            j_reason = str(jres.get("reason") or "")
            if j_reason:
                reasons.append(j_reason)
            if verdict == "PASS":
                verdict = j_verdict
            elif verdict == "WARN" and j_verdict == "FAIL":
                verdict = "FAIL"
            if j_verdict in ("WARN", "FAIL"):
                fail_categories[f"JUDGE_{j_verdict}"].append(cid)

        if not reasons:
            reasons = ["All evidence, cutoff, limit, and budget checks passed."]

        verdicts.append(
            {
                "case_id": cid,
                "verdict": verdict,
                "judge": judge_label,
                "reasons": reasons,
                "trace_note": rec["trace_note"],
                "gt_diffs": rec["gt_diffs"],
            }
        )

    pass_count = sum(1 for v in verdicts if v["verdict"] == "PASS")
    warn_count = sum(1 for v in verdicts if v["verdict"] == "WARN")
    fail_count = sum(1 for v in verdicts if v["verdict"] == "FAIL")
    failed_case_ids = [v["case_id"] for v in verdicts if v["verdict"] == "FAIL"]
    warn_case_ids = [v["case_id"] for v in verdicts if v["verdict"] == "WARN"]

    denom = max(total_cases, 1)
    lines = [
        "# Evaluation Report",
        "",
        f"- **Total cases evaluated:** {total_cases}",
        f"- **PASS:** {pass_count}/{total_cases} ({100.0 * pass_count / denom:.1f}%)",
        f"- **WARN:** {warn_count}/{total_cases} ({100.0 * warn_count / denom:.1f}%)",
        f"- **FAIL:** {fail_count}/{total_cases} ({100.0 * fail_count / denom:.1f}%)",
        f"- **CSV header exact match:** {header_ok}",
        f"- **Trace judge evaluated:** {len(judge_results)} (borderline `0.35 < p < 0.85` escalated to `{JUDGE_ESCALATION_MODEL}`: {neon_escalations})",
        "",
    ]

    if gt_rows:
        avg_refs = sum(ref_counts) / max(len(ref_counts), 1)
        avg_key_recall = 100.0 * sum(key_ref_recalls) / max(len(key_ref_recalls), 1)
        lines.extend(
            [
                "## Sample Ground-Truth Benchmark (`dataset/sample_output.csv`)",
                "",
                f"- **Exact `allocations_json` match:** {bench_counts['alloc_exact']}/{total_cases} ({100.0 * bench_counts['alloc_exact'] / denom:.1f}%)",
                f"- **Exact `unallocated_budget_usd` match:** {bench_counts['unalloc_exact']}/{total_cases} ({100.0 * bench_counts['unalloc_exact'] / denom:.1f}%)",
                f"- **Exact `decision_metrics_json` pairs:** {bench_counts['dm_pairs_exact']}/{total_cases} ({100.0 * bench_counts['dm_pairs_exact'] / denom:.1f}%)",
                f"- **`creative_recommendations_json` presence match:** {bench_counts['crec_presence_match']}/{total_cases} ({100.0 * bench_counts['crec_presence_match'] / denom:.1f}%)",
                f"- **`comparisons_json` (status, comparison_id, fits_budget) match:** {bench_counts['comp_sig_match']}/{total_cases} ({100.0 * bench_counts['comp_sig_match'] / denom:.1f}%)",
                f"- **Avg `evidence_refs_json` count:** {avg_refs:.1f} (key `case_`/`scope_`/`ad-limit_`/`ab-test_`/`video-segment_` recall vs GT: {avg_key_recall:.1f}%)",
                "",
            ]
        )

    if fail_categories:
        lines.extend(["## Failure / Warning / Mismatch Categories", ""])
        for code, cids in sorted(fail_categories.items()):
            lines.append(f"- **{code}** ({len(cids)}): {', '.join(cids)}")
        lines.append("")

    if usage_report_path and usage_report_path.exists():
        lines.extend(["## Token & Cost Summary", "", usage_report_path.read_text(encoding="utf-8"), ""])

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Judge | Trace Summary | Ground-Truth Diffs | Details |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for v in verdicts:
        diffs_s = ", ".join(v.get("gt_diffs") or []) or "-"
        details = "; ".join(v["reasons"]).replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['judge']} | {v['trace_note']} | {diffs_s} | {details} |"
        )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "total_cases": total_cases,
        "pass_count": pass_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
        "failed_case_ids": failed_case_ids,
        "warn_case_ids": warn_case_ids,
        "neon_judge_escalations": neon_escalations,
        "bench_counts": dict(bench_counts),
        "fail_categories": dict(fail_categories),
        "output_md": str(output_md),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent output CSV and traces.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample run and compare to sample_output.csv")
    parser.add_argument("--requests", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--no-llm-judge", action="store_true", help="Run deterministic verifier checks only")
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--force-judge", action="store_true", help="Ignore cached trace judge verdicts")
    args = parser.parse_args()

    if args.sample:
        req_csv = args.requests or (REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        pred_csv = args.predictions or (EVAL_DIR / "sample_run_output.csv")
        traces_dir = args.traces_dir or (EVAL_DIR / "traces_sample")
        out_md = args.output_md or (EVAL_DIR / "evaluation_sample.md")
        gt_csv = REPO_ROOT / "dataset" / "sample_output.csv"
        usage_md = EVAL_DIR / "usage_report_sample.md"
    else:
        req_csv = args.requests or (REPO_ROOT / "dataset" / "marketing_requests.csv")
        pred_csv = args.predictions or (REPO_ROOT / "output.csv")
        traces_dir = args.traces_dir or (EVAL_DIR / "traces")
        out_md = args.output_md or (EVAL_DIR / "evaluation.md")
        gt_csv = None
        usage_md = EVAL_DIR / "usage_report.md"

    summary = evaluate_run(
        requests_csv=req_csv,
        predictions_csv=pred_csv,
        traces_dir=traces_dir,
        output_md=out_md,
        ground_truth_csv=gt_csv,
        usage_report_path=usage_md,
        enable_llm_judge=not args.no_llm_judge,
        judge_concurrency=args.judge_concurrency,
        force_judge=args.force_judge,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
