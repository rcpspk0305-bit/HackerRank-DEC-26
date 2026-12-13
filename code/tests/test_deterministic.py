"""Deterministic unit tests covering all 9 data quirks, verifier rules, and 37/37 sample ground truth."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import ESCALATION_MODEL, PRIMARY_MODEL, _build_agent_config  # noqa: E402
from data_tools import DatasetStore  # noqa: E402
from decision_gate import MAX_STATE_CHARS, _parse_answers, build_sarvam_payload  # noqa: E402
from evaluation.main import _norm_alloc_set, parse_plan_from_csv_row  # noqa: E402
from media_tools import _build_media_config  # noqa: E402
from schemas import AllocationItem, CampaignPlanOutput, ScopeRef  # noqa: E402
from skills import build_tool_declarations  # noqa: E402
from skills.budget_allocation import query_case_metrics_tool, verify_candidate_plan_tool  # noqa: E402
from skills.experiment_design import get_ab_and_peer_context_tool  # noqa: E402
from verifier import verify_plan  # noqa: E402


@pytest.fixture(scope="module")
def store() -> DatasetStore:
    return DatasetStore(REPO_ROOT / "dataset")


@pytest.fixture(scope="module")
def all_requests(store: DatasetStore) -> dict:
    reqs = {}
    for p in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        for r in store.load_requests(REPO_ROOT / "dataset" / p):
            reqs[r.case_id] = r
    return reqs


def test_quirk1_future_reported_on_excluded(store: DatasetStore, all_requests: dict) -> None:
    ev76 = store.build_case_evidence(all_requests["case_76"])
    assert "outcome-report_1713" in ev76.future_source_ids
    assert "outcome-report_1713" not in ev76.valid_source_ids
    # delivery_850 must use outcome-report_1710 (288), NOT future outcome-report_1713 (128)
    outs = ev76.outcomes_by_delivery["delivery_850"]
    assert any(o["report_id"] == "outcome-report_1710" and o["count"] == 288 for o in outs)

    ev01 = store.build_case_evidence(all_requests["case_01"])
    assert "secondary-report_05" in ev01.future_source_ids
    assert ev01.secondary_by_delivery["delivery_04"]["report_id"] == "secondary-report_04"
    assert ev01.secondary_by_delivery["delivery_04"]["numerator"] is None

    ev50 = store.build_case_evidence(all_requests["case_50"])
    assert "ad-limit_11" in ev50.future_source_ids
    assert ev50.active_limits[("scope_287", "ad_01")].limit_id == "ad-limit_10"


def test_quirk2_effective_on_future_not_active_cap(store: DatasetStore, all_requests: dict) -> None:
    ev62 = store.build_case_evidence(all_requests["case_62"])
    assert any(u.effective_on > all_requests["case_62"].as_of.isoformat() for u in ev62.upcoming_limits)
    for u in ev62.upcoming_limits:
        assert u.limit_id in ev62.valid_source_ids
        assert (u.scope_id, u.ad_id) not in ev62.active_limits or ev62.active_limits[(u.scope_id, u.ad_id)].limit_id != u.limit_id

    ev115 = store.build_case_evidence(all_requests["case_115"])
    assert len(ev115.upcoming_limits) >= 1


def test_quirk3_multi_row_reconciliation_latest(store: DatasetStore, all_requests: dict) -> None:
    ev161 = store.build_case_evidence(all_requests["case_161"])
    outs = [o for o in ev161.outcomes_by_delivery["delivery_649"] if o["stage"] == "outcome"]
    assert len(outs) == 1
    assert outs[0]["report_id"] == "outcome-report_5217"
    assert outs[0]["count"] == 83  # reconciled down from 90

    ev50 = store.build_case_evidence(all_requests["case_50"])
    assert ev50.active_limits[("scope_287", "ad_01")].max_spend_usd == 47.0


def test_quirk4_ad_limits_reason_preserved(store: DatasetStore, all_requests: dict) -> None:
    ev50 = store.build_case_evidence(all_requests["case_50"])
    lim = ev50.active_limits[("scope_287", "ad_01")]
    assert "$22 for each arm" in lim.reason
    assert "$6 once" in lim.reason


def test_quirk5_two_delivery_pooling(store: DatasetStore, all_requests: dict) -> None:
    ev412 = store.build_case_evidence(all_requests["case_412"])
    dm = next(
        d
        for d in ev412.eligible_metrics
        if d.ad_variant_id == "ad_146" and d.scope.scope_id == "scope_135"
    )
    d536 = store.deliveries_by_id["delivery_536"]
    d537 = store.deliveries_by_id["delivery_537"]
    expected_spend = round(d536["spend_usd"] + d537["spend_usd"], 2)
    assert dm.spend_usd == expected_spend

    ab = next(a for a in ev412.ab_tests if a["comparison_id"] == "ab-test_412")
    arm2 = next(arm for arm in ab["arms"] if arm["arm_id"] == "arm_02")
    assert set(arm2["delivery_ids"]) == {"delivery_536", "delivery_537"}
    assert arm2["spend_usd"] == expected_spend


def test_quirk6_zero_outcomes_no_div_zero(store: DatasetStore, all_requests: dict) -> None:
    ev55 = store.build_case_evidence(all_requests["case_55"])
    dm = next(
        d for d in ev55.eligible_metrics if d.ad_variant_id == "ad_46" and d.scope.scope_id == "scope_338"
    )
    assert dm.qualifying_outcomes == 0
    assert dm.primary.value is None
    assert dm.primary.status == "unavailable"


def test_quirk7_multi_secondary_metrics_filtered(store: DatasetStore, all_requests: dict) -> None:
    ev76 = store.build_case_evidence(all_requests["case_76"])
    sec = ev76.secondary_by_delivery["delivery_850"]
    assert sec["metric"] == "approved_poster_share_of_qr_entries"
    assert sec["numerator"] == 90 and sec["denominator"] == 108
    dm = next(
        d for d in ev76.eligible_metrics if d.ad_variant_id == "ad_21" and d.scope.scope_id == "scope_353"
    )
    assert dm.secondary.value == 83.33
    assert dm.secondary.meets_limit is False


def test_quirk8_net_value_and_incentive_cost(store: DatasetStore, all_requests: dict) -> None:
    ev12 = store.build_case_evidence(all_requests["case_12"])
    dm12 = next(d for d in ev12.eligible_metrics if d.ad_variant_id == "ad_51" and d.scope.scope_id == "scope_46")
    assert dm12.primary.name == "net_value"
    assert dm12.primary.value == 436.0

    ev27 = store.build_case_evidence(all_requests["case_27"])
    dm27 = next(d for d in ev27.eligible_metrics if d.ad_variant_id == "ad_126" and d.scope.scope_id == "scope_26")
    assert dm27.primary.value == 727.0

    req59 = all_requests["case_59"]
    assert req59.incentive_cost_usd == 0.55
    ev59 = store.build_case_evidence(req59)
    assert ev59.needs_prompt_unit_values is True


def test_quirk9_verifier_rejections(store: DatasetStore, all_requests: dict) -> None:
    # Load ground truth for case_01 and case_16 to mutate and test negative verifier cases
    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt = {r["case_id"]: parse_plan_from_csv_row(r) for r in csv.DictReader(f)}

    req01 = all_requests["case_01"]
    ev01 = store.build_case_evidence(req01)
    base01 = gt["case_01"]
    assert verify_plan(base01, req01, ev01).passed

    # Budget mismatch
    bad = base01.model_copy(update={"unallocated_budget_usd": 0})
    res = verify_plan(bad, req01, ev01)
    assert not res.passed and any(i.code == "BUDGET_CONSERVATION" for i in res.issues)

    # Secondary violation (ad_13 in scope_110 fails 12% > 10%)
    bad_sec = base01.model_copy(
        update={
            "allocations": [
                AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55),
                AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_29"), allocation_usd=110),
            ]
        }
    )
    res_sec = verify_plan(bad_sec, req01, ev01)
    assert not res_sec.passed and any(i.code == "SECONDARY_LIMIT_VIOLATION" for i in res_sec.issues)

    # Pending secondary (ad_12 in scope_29)
    bad_pend = base01.model_copy(
        update={
            "allocations": [
                AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55),
                AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_29"), allocation_usd=110),
            ]
        }
    )
    res_pend = verify_plan(bad_pend, req01, ev01)
    assert not res_pend.passed and any(i.code == "SECONDARY_LIMIT_VIOLATION" for i in res_pend.issues)

    # Future source_id citation
    bad_fut = base01.model_copy(
        update={"evidence_refs": base01.evidence_refs + [{"source_id": "secondary-report_05", "detail": "leak"}]}
    )
    bad_fut = CampaignPlanOutput.model_validate(bad_fut.model_dump())
    res_fut = verify_plan(bad_fut, req01, ev01)
    assert not res_fut.passed and any(i.code == "FUTURE_CITATION" for i in res_fut.issues)

    # Scope cap exceeded across multi-ad spill (case_16: scope_93 cap is $75)
    req16 = all_requests["case_16"]
    ev16 = store.build_case_evidence(req16)
    base16 = gt["case_16"]
    bad_cap = base16.model_copy(
        update={
            "allocations": [
                AllocationItem(ad_variant_id="ad_69", scope=ScopeRef(scope_id="scope_93"), allocation_usd=30),
                AllocationItem(ad_variant_id="ad_70", scope=ScopeRef(scope_id="scope_93"), allocation_usd=50),
                AllocationItem(ad_variant_id="ad_70", scope=ScopeRef(scope_id="scope_121"), allocation_usd=84),
            ]
        }
    )
    res_cap = verify_plan(bad_cap, req16, ev16)
    assert not res_cap.passed and any(i.code == "SCOPE_CAP_EXCEEDED" for i in res_cap.issues)


def test_all_37_sample_ground_truth_pass_verifier(store: DatasetStore, all_requests: dict) -> None:
    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt_rows = list(csv.DictReader(f))
    assert len(gt_rows) == 37
    failures = []
    for row in gt_rows:
        cid = row["case_id"]
        plan = parse_plan_from_csv_row(row)
        req = all_requests[cid]
        ev = store.build_case_evidence(req)
        res = verify_plan(plan, req, ev)
        if not res.passed:
            failures.append((cid, [(i.code, i.message) for i in res.issues]))
    assert not failures, f"Sample ground-truth failures: {failures}"


def test_deterministic_baseline_matches_all_37_samples(store: DatasetStore, all_requests: dict) -> None:
    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt = {r["case_id"]: parse_plan_from_csv_row(r) for r in csv.DictReader(f)}
    assert len(gt) == 37
    for cid, gt_plan in gt.items():
        ev = store.build_case_evidence(all_requests[cid])
        assert _norm_alloc_set(ev.baseline_allocations) == _norm_alloc_set(gt_plan.allocations), cid
        assert abs(float(ev.baseline_unallocated_usd) - float(gt_plan.unallocated_budget_usd)) <= 0.01, cid


def test_sarvam_payload_schema_and_32k_limit(store: DatasetStore, all_requests: dict) -> None:
    req = all_requests["case_01"]
    ev = store.build_case_evidence(req)
    payload = build_sarvam_payload(req, ev)
    assert set(payload.keys()) == {"model", "state", "questions"}
    assert payload["model"] == "sarvam-prism"
    assert len(payload["state"]) <= MAX_STATE_CHARS
    for qname, qspec in payload["questions"].items():
        if qspec["type"] == "noul":
            assert set(qspec.keys()) == {"type", "instructions"}, qname
        elif qspec["type"] == "choice":
            assert set(qspec.keys()) == {"type", "instructions", "criteria"}, qname
        else:
            pytest.fail(f"Unexpected question type: {qspec['type']}")


def test_decision_gate_uses_raw_probabilities_not_rescaled_confidence(
    store: DatasetStore, all_requests: dict
) -> None:
    req = all_requests["case_01"]
    ev = store.build_case_evidence(req)
    answers = {
        "creative_audit_skill": {"noul": 0.82, "confidence": 0.99},
        "experiment_design_skill": {"noul": 0.91, "confidence": 0.99},
        "holdback_needed": {"noul": 0.77, "confidence": 0.99},
        "action_mode": {
            "choice": "fund_and_test",
            "probabilities": {"fund": 0.20, "fund_and_test": 0.62, "test_only": 0.10, "hold_unallocated": 0.08},
            "confidence": 0.99,
        },
        "ab_isolated": {"noul": 0.93},
    }
    gate = _parse_answers("sarvam-prism", answers, 1234, ev)
    assert gate.creative_relevant_p == pytest.approx(0.82)
    assert gate.experiment_relevant_p == pytest.approx(0.91)
    assert gate.holdback_p == pytest.approx(0.77)
    assert gate.action_confidence == pytest.approx(0.62)
    assert gate.borderline is True
    assert gate.active_skills == ["budget_allocation", "creative_audit", "experiment_design"]


def test_skills_tools_exclude_baseline_and_enforce_cutoff(store: DatasetStore, all_requests: dict) -> None:
    req01 = all_requests["case_01"]
    ev01 = store.build_case_evidence(req01)
    metrics_out = query_case_metrics_tool(req01, ev01)
    assert "baseline_allocations" not in metrics_out
    assert "baseline_unallocated_usd" not in metrics_out
    assert "eligible_metrics" in metrics_out

    ab_ctx = get_ab_and_peer_context_tool(ev01)
    assert any(ab["comparison_id"] == "ab-test_01" for ab in ab_ctx["ab_tests"])

    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt01 = next(parse_plan_from_csv_row(r) for r in csv.DictReader(f) if r["case_id"] == "case_01")
    ok_res, ok_plan, ok_vres = verify_candidate_plan_tool(gt01.model_dump_json(), req01, ev01)
    assert ok_res["passed"] is True and ok_plan is not None and ok_vres.passed

    bad_dump = gt01.model_copy(update={"unallocated_budget_usd": 0}).model_dump_json()
    bad_res, bad_plan, bad_vres = verify_candidate_plan_tool(bad_dump, req01, ev01)
    assert bad_res["passed"] is False and bad_plan is None and not bad_vres.passed


def test_gemini4_configs_omit_unsupported_sampling_and_cache_fields() -> None:
    from google.genai import types as gtypes

    assert PRIMARY_MODEL == "gemini-3.5-flash-lite"
    assert ESCALATION_MODEL == "gemini-3.8-flash"
    decls = build_tool_declarations(["budget_allocation", "creative_audit", "experiment_design"])
    assert [d.name for d in decls] == [
        "get_brief",
        "query_case_metrics",
        "verify_candidate_plan",
        "inspect_creative_media",
        "get_ab_and_peer_context",
    ]
    cfg_med = _build_agent_config("sys", decls, thinking_level="medium")
    cfg_high = _build_agent_config("sys", decls, thinking_level="high")
    cfg_gemma = _build_agent_config("sys", decls, thinking_level="medium", model="gemma-4-26b-a4b-it")
    assert cfg_med.thinking_config.thinking_level == gtypes.ThinkingLevel.MEDIUM
    assert cfg_high.thinking_config.thinking_level == gtypes.ThinkingLevel.HIGH
    assert cfg_gemma.thinking_config is None

    for cfg in (cfg_med, cfg_high, cfg_gemma, _build_media_config()):
        dumped = cfg.model_dump(exclude_none=True)
        for forbidden in ("temperature", "top_p", "top_k", "cached_content", "max_output_tokens"):
            assert forbidden not in dumped


def test_backoff_retries_429_503_and_fast_fails_non_retryable(
    monkeypatch: pytest.MonkeyPatch, store: DatasetStore, all_requests: dict
) -> None:
    import asyncio
    import httpx
    import decision_gate
    from retry_utils import with_backoff_retries
    from usage import UsageTracker

    # 1. Generic retry helper: 4 transient failures (429/503) -> succeeds on 5th attempt (retry #4)
    attempts = 0

    async def _flaky_gemini() -> str:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit per minute")
        if attempts <= 4:
            raise RuntimeError("503 UNAVAILABLE: backend overloaded")
        return "ok"

    res = asyncio.run(with_backoff_retries(_flaky_gemini, max_retries=4, base_delay=0.001, jitter_max=0.0))
    assert res == "ok"
    assert attempts == 5

    # Exceeding 4 retries raises after 5 attempts
    fail_attempts = 0

    async def _always_503() -> str:
        nonlocal fail_attempts
        fail_attempts += 1
        raise RuntimeError("503 Service Unavailable")

    with pytest.raises(RuntimeError):
        asyncio.run(with_backoff_retries(_always_503, max_retries=4, base_delay=0.001, jitter_max=0.0))
    assert fail_attempts == 5

    # Fast-fail on hard zero/daily quota or 402
    hard_attempts = 0

    async def _hard_quota() -> str:
        nonlocal hard_attempts
        hard_attempts += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier limit: 0")

    with pytest.raises(RuntimeError):
        asyncio.run(with_backoff_retries(_hard_quota, max_retries=4, base_delay=0.001, jitter_max=0.0))
    assert hard_attempts == 1

    # 2. Sarvam Prism HTTP 429/503 retry in run_decision_gate
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setattr(decision_gate, "BACKOFF_BASE_DELAY", 0.001)
    sarvam_calls = 0

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sarvam_calls
        sarvam_calls += 1
        if sarvam_calls == 1:
            return httpx.Response(429, text="Too Many Requests")
        if sarvam_calls == 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={
                "model": "sarvam-prism",
                "answers": {
                    "creative_audit_skill": {"noul": 0.2},
                    "experiment_design_skill": {"noul": 0.2},
                    "holdback_needed": {"noul": 0.8},
                    "action_mode": {"choice": "fund", "probabilities": {"fund": 0.91}},
                },
                "usage": {"input_tokens": 500},
            },
        )

    async def _run_sarvam() -> None:
        transport = httpx.MockTransport(_mock_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            gate, call = await decision_gate.run_decision_gate(
                all_requests["case_01"],
                store.build_case_evidence(all_requests["case_01"]),
                UsageTracker(),
                http_client=client,
            )
            assert gate.provider == "sarvam-prism"
            assert call is not None and call.input_tokens == 500

    asyncio.run(_run_sarvam())
    assert sarvam_calls == 3


def test_media_prewarm_all_88_files_and_multiline_carousel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: DatasetStore
) -> None:
    import asyncio
    import media_tools
    from media_tools import MediaCache, discover_all_media_files, inspect_ad_media, prewarm_media_cache
    from usage import UsageTracker

    files = discover_all_media_files(REPO_ROOT / "dataset")
    assert len(files) == 88

    extract_calls: list[str] = []

    def _fake_extract_sync(client, media_bytes: bytes, mime_type: str, prompt_text: str):
        extract_calls.append(mime_type)
        return (
            {
                "visual_summary": f"extracted ({len(media_bytes)} bytes)",
                "audio_transcript": None,
                "on_screen_text": ["headline"],
                "offers_and_claims": ["offer"],
                "cta_details": "Shop Now",
                "timestamped_events": [],
            },
            100,
            0,
            25,
            10,
            12.5,
        )

    monkeypatch.setattr(media_tools, "_extract_sync", _fake_extract_sync)
    cache_file = tmp_path / ".media_cache.json"
    cache = MediaCache(cache_file)
    tracker = UsageTracker()

    # First pre-warm hits all 88 unique files once
    asyncio.run(
        prewarm_media_cache(
            store=store,
            gemini_client=object(),  # type: ignore[arg-type]
            cache=cache,
            usage_tracker=tracker,
            concurrency=8,
        )
    )
    assert len(extract_calls) == 88
    assert len(cache.prewarm_usages()) == 88

    # Reload from disk: second pre-warm makes 0 API calls
    cache2 = MediaCache(cache_file)
    asyncio.run(
        prewarm_media_cache(
            store=store,
            gemini_client=object(),  # type: ignore[arg-type]
            cache=cache2,
            usage_tracker=UsageTracker(),
            concurrency=8,
        )
    )
    assert len(extract_calls) == 88

    # Multi-line carousel ad in ads.sqlite resolves cleanly from pre-warmed file cache with 0 new calls
    carousel_ad = next(a for a in store.ads_by_id.values() if "\n" in (a.get("media_path") or ""))
    obs, mcall = asyncio.run(
        inspect_ad_media(
            carousel_ad,
            [],
            REPO_ROOT / "dataset",
            object(),  # type: ignore[arg-type]
            cache2,
            UsageTracker(),
        )
    )
    assert mcall is None
    assert len(extract_calls) == 88
    assert obs.model != "unavailable"
    assert "Slide 1" in obs.visual_summary and "Slide 2" in obs.visual_summary


def test_main_resume_checkpoint_and_force_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: DatasetStore, all_requests: dict
) -> None:
    import asyncio
    import main as main_mod
    from schemas import CaseTrace, ModelCallUsage

    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt_by_id = {r["case_id"]: parse_plan_from_csv_row(r) for r in csv.DictReader(f)}

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir(parents=True)
    out_csv = tmp_path / "output.csv"
    usage_md = tmp_path / "usage_report.md"
    cache_path = tmp_path / ".media_cache.json"

    # Pre-seed valid checkpoint trace for case_01
    c1_trace = CaseTrace(
        case_id="case_01",
        campaign_id=all_requests["case_01"].campaign_id,
        as_of=all_requests["case_01"].as_of.isoformat(),
        retrieved_source_ids=sorted(store.build_case_evidence(all_requests["case_01"]).valid_source_ids),
        model_calls=[
            ModelCallUsage(
                provider="Google GenAI",
                model="gemini-4-hydrogen",
                purpose="agent:case_01:h:t0",
                input_tokens=1000,
                output_tokens=200,
                cost_usd=0.003,
            )
        ],
        total_input_tokens=1000,
        total_output_tokens=200,
        total_cost_usd=0.003,
        final_plan=gt_by_id["case_01"].model_dump(mode="json"),
    )
    (traces_dir / "case_01.json").write_text(c1_trace.model_dump_json(indent=2), encoding="utf-8")

    solved_ids: list[str] = []

    async def _fake_solve_case(req, store, gemini_client, media_cache, usage_tracker, traces_dir, http_client=None):
        solved_ids.append(req.case_id)
        plan = gt_by_id[req.case_id]
        call = usage_tracker.record(
            ModelCallUsage(
                provider="Google GenAI",
                model="gemini-4-hydrogen",
                purpose=f"agent:{req.case_id}:h:t0",
                input_tokens=500,
                output_tokens=100,
            )
        )
        tr = CaseTrace(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of.isoformat(),
            retrieved_source_ids=sorted(store.build_case_evidence(req).valid_source_ids),
            model_calls=[call],
            total_input_tokens=500,
            total_output_tokens=100,
            total_cost_usd=call.cost_usd,
            final_plan=plan.model_dump(mode="json"),
        )
        (traces_dir / f"{req.case_id}.json").write_text(tr.model_dump_json(indent=2), encoding="utf-8")
        return plan, tr

    async def _noop_prewarm(*args, **kwargs):
        return []

    monkeypatch.setattr(main_mod, "solve_case", _fake_solve_case)
    monkeypatch.setattr(main_mod, "prewarm_media_cache", _noop_prewarm)

    # Resume mode (force=False): skips case_01, solves case_02, rebuilds CSV + usage report for both
    plans = asyncio.run(
        main_mod.run_pipeline(
            requests_csv=REPO_ROOT / "dataset" / "sample_marketing_requests.csv",
            output_csv=out_csv,
            traces_dir=traces_dir,
            usage_report_path=usage_md,
            cases_filter={"case_01", "case_02"},
            allow_offline_fallback=True,
            force=False,
            media_cache_path=cache_path,
        )
    )
    assert solved_ids == ["case_02"]
    assert [p.case_id for p in plans] == ["case_01", "case_02"]
    with open(out_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]
    report_txt = usage_md.read_text(encoding="utf-8")
    assert "Requests processed:** 2" in report_txt
    assert "1,500" in report_txt  # 1000 from checkpointed case_01 + 500 from newly solved case_02

    # Force mode (force=True): re-runs both case_01 and case_02
    solved_ids.clear()
    asyncio.run(
        main_mod.run_pipeline(
            requests_csv=REPO_ROOT / "dataset" / "sample_marketing_requests.csv",
            output_csv=out_csv,
            traces_dir=traces_dir,
            usage_report_path=usage_md,
            cases_filter={"case_01", "case_02"},
            allow_offline_fallback=True,
            force=True,
            media_cache_path=cache_path,
        )
    )
    assert sorted(solved_ids) == ["case_01", "case_02"]


def test_evaluator_prism_judge_and_borderline_neon_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: DatasetStore, all_requests: dict
) -> None:
    import evaluation.main as eval_mod
    from schemas import CaseTrace, OUTPUT_CSV_COLUMNS

    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt_rows = [r for r in csv.DictReader(f) if r["case_id"] in {"case_01", "case_02"}]

    req_csv = tmp_path / "reqs.csv"
    with open(REPO_ROOT / "dataset" / "sample_marketing_requests.csv", encoding="utf-8", newline="") as fin:
        r_in = csv.DictReader(fin)
        fnames = r_in.fieldnames or []
        sub_reqs = [r for r in r_in if r["case_id"] in {"case_01", "case_02"}]
    with open(req_csv, "w", encoding="utf-8", newline="\n") as fout:
        w = csv.DictWriter(fout, fieldnames=fnames, lineterminator="\n")
        w.writeheader()
        w.writerows(sub_reqs)

    pred_csv = tmp_path / "preds.csv"
    with open(pred_csv, "w", encoding="utf-8", newline="\n") as fout:
        w = csv.DictWriter(fout, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(gt_rows)

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    for cid in ("case_01", "case_02"):
        req = all_requests[cid]
        ev = store.build_case_evidence(req)
        tr = CaseTrace(
            case_id=cid,
            campaign_id=req.campaign_id,
            as_of=req.as_of.isoformat(),
            retrieved_source_ids=sorted(ev.valid_source_ids),
        )
        (traces_dir / f"{cid}.json").write_text(tr.model_dump_json(), encoding="utf-8")

    neon_called_for: list[str] = []

    async def _fake_prism_judge(req, plan, trace, evidence, http_client, sarvam_key):
        if req.case_id == "case_01":
            # Confident PASS (p=0.92 >= 0.85 -> NO neon escalation)
            return {"verdict": "PASS", "p": 0.92, "reason": "Strong cutoff grounding."}
        # Borderline p=0.60 (0.35 < p < 0.85 -> MUST escalate to gemini-4-neon)
        return {"verdict": "PASS", "p": 0.60, "reason": "Borderline rationale."}

    async def _fake_neon_judge(req, plan, trace, evidence, gemini_client, prism_res):
        neon_called_for.append(req.case_id)
        return {"verdict": "WARN", "reason": "Neon review: minor creative detail omission."}

    monkeypatch.setattr(eval_mod, "_judge_case_with_prism", _fake_prism_judge)
    monkeypatch.setattr(eval_mod, "_escalate_judge_to_neon", _fake_neon_judge)

    out_md = tmp_path / "evaluation.md"
    summary = eval_mod.evaluate_run(
        requests_csv=req_csv,
        predictions_csv=pred_csv,
        traces_dir=traces_dir,
        output_md=out_md,
        enable_llm_judge=True,
        sarvam_key="fake-sarvam",
        gemini_key="fake-gemini",
        judge_cache_path=tmp_path / ".judge_cache.json",
    )
    assert neon_called_for == ["case_02"]
    assert summary["pass_count"] == 1
    assert summary["warn_count"] == 1
    assert summary["fail_count"] == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "WARN" in md_text and "PASS" in md_text


def test_all_500_scored_requests_build_evidence_and_pass_baseline_verifier(
    store: DatasetStore,
) -> None:
    from agent import _build_deterministic_fallback_plan

    scored_reqs = store.load_requests(REPO_ROOT / "dataset" / "marketing_requests.csv")
    assert len(scored_reqs) == 500
    failures = []
    for req in scored_reqs:
        ev = store.build_case_evidence(req)
        plan = _build_deterministic_fallback_plan(req, ev)
        res = verify_plan(plan, req, ev)
        if not res.passed:
            failures.append((req.case_id, [(i.code, i.message) for i in res.issues]))
    assert not failures, f"Scored 500 baseline verifier failures: {failures[:5]}"


def test_retry_ignores_402_digits_in_timestamp_and_fast_fails_json_decode() -> None:
    import json as json_mod
    from retry_utils import is_non_retryable_quota_error, is_retryable_429_503

    # "402" inside a timestamp or retryDelay of a 429 error MUST remain retryable
    assert is_retryable_429_503(RuntimeError("429 RESOURCE_EXHAUSTED at 2026-12-12T16:14:02.402Z retryDelay=2.402s"))
    # Per-minute Free Tier RPM 429 containing generate_content_free_tier_requests MUST remain retryable
    rpm_err = RuntimeError(
        "429 RESOURCE_EXHAUSTED: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier, limit: 5, retryDelay: '7s'"
    )
    assert is_non_retryable_quota_error(str(rpm_err)) is False
    assert is_retryable_429_503(rpm_err) is True
    # Per-day Free Tier RPD 429 MUST remain non-retryable
    rpd_err = RuntimeError(
        "429 RESOURCE_EXHAUSTED: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
    )
    assert is_non_retryable_quota_error(str(rpd_err)) is True
    assert is_retryable_429_503(rpd_err) is False
    # Real HTTP 402 prepayment error MUST NOT retry
    assert not is_retryable_429_503(RuntimeError("402 RESOURCE_EXHAUSTED: Your prepayment credits are depleted"))
    # JSONDecodeError mentioning char 429 MUST NOT retry
    try:
        json_mod.loads("{" + " " * 429)
    except json_mod.JSONDecodeError as jerr:
        assert not is_retryable_429_503(jerr)


def test_openrouter_free_tool_agent_and_model_cooldown_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: DatasetStore, all_requests: dict
) -> None:
    import asyncio
    import json as json_mod
    import httpx
    from agent import _run_openrouter_tool_agent
    from media_tools import MediaCache
    from retry_utils import MODEL_COOLDOWN
    from schemas import DecisionGateResult
    from usage import UsageTracker

    with open(REPO_ROOT / "dataset" / "sample_output.csv", encoding="utf-8", newline="") as f:
        gt01 = next(parse_plan_from_csv_row(r) for r in csv.DictReader(f) if r["case_id"] == "case_01")

    req01 = all_requests["case_01"]
    ev01 = store.build_case_evidence(req01)
    gate = DecisionGateResult(
        provider="sarvam-prism",
        creative_relevant_p=0.2,
        action_choice="fund",
        action_confidence=0.90,
        active_skills=["budget_allocation"],
        borderline=False,
    )

    calls_seen: list[str] = []

    def _or_mock(request: httpx.Request) -> httpx.Response:
        body = json_mod.loads(request.content.decode("utf-8"))
        model = body["model"]
        calls_seen.append(model)
        # First free model hits daily/provider limit -> agent must cool it down and fail over to 2nd free model
        if model == "model-a:free":
            return httpx.Response(429, json={"error": {"code": 429, "message": "Provider limit: 0 exhausted"}})
        # Turn 0 on model-b:free -> calls query_case_metrics
        msgs = body["messages"]
        if not any(m.get("role") == "tool" for m in msgs):
            return httpx.Response(
                200,
                json={
                    "model": "model-b:free",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {"name": "query_case_metrics", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 15}},
                },
            )
        # Turn 1 on model-b:free -> calls verify_candidate_plan with valid plan
        return httpx.Response(
            200,
            json={
                "model": "model-b:free",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_2",
                                    "type": "function",
                                    "function": {
                                        "name": "verify_candidate_plan",
                                        "arguments": json_mod.dumps({"plan_json": gt01.model_dump_json()}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 600, "completion_tokens": 180},
            },
        )

    async def _run() -> None:
        MODEL_COOLDOWN._until.clear()
        tracker = UsageTracker()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_or_mock)) as client:
            plan, t_recs, _, m_calls, v_hist, retries = await _run_openrouter_tool_agent(
                http_client=client,
                openrouter_key="test-or-key",
                candidate_models=["model-a:free", "model-b:free"],
                system_instruction="sys",
                tool_declarations=build_tool_declarations(["budget_allocation"]),
                req=req01,
                evidence=ev01,
                gate=gate,
                dataset_dir=REPO_ROOT / "dataset",
                gemini_client=None,
                media_cache=MediaCache(tmp_path / ".mc.json"),
                usage_tracker=tracker,
                purpose_prefix="agent:case_01:or",
            )
            assert plan is not None and plan.case_id == "case_01"
            assert [t.name for t in t_recs] == ["query_case_metrics", "verify_candidate_plan"]
            assert all(c.cost_usd == 0.0 for c in m_calls)
            assert m_calls[0].thinking_tokens == 15 and m_calls[0].output_tokens == 25
            assert v_hist[-1].passed is True and retries == 0

    asyncio.run(_run())
    assert calls_seen[0] == "model-a:free"
    assert "model-b:free" in calls_seen


def test_hydrate_and_verify_historical_spend_and_net_value_overrides(
    store: DatasetStore, all_requests: dict
) -> None:
    from agent import _build_deterministic_fallback_plan, hydrate_decision_metrics

    # 1. Historical spend_usd & qualifying_outcomes mismatch rejection + hydration fix
    req68 = all_requests["case_68"]
    ev68 = store.build_case_evidence(req68)
    base68 = _build_deterministic_fallback_plan(req68, ev68)
    corrupted_dms = [
        dm.model_copy(update={"spend_usd": 125.0, "qualifying_outcomes": 0})
        for dm in base68.decision_metrics
    ]
    bad68 = base64_bad = base68.model_copy(update={"decision_metrics": corrupted_dms})
    vres = verify_plan(bad68, req68, ev68)
    codes = {i.code for i in vres.issues}
    assert "SPEND_USD_MISMATCH" in codes
    assert "QUALIFYING_OUTCOMES_MISMATCH" in codes

    hydrated68 = hydrate_decision_metrics(bad68, req68, ev68)
    assert verify_plan(hydrated68, req68, ev68).passed
    for dm, det in zip(hydrated68.decision_metrics, ev68.eligible_metrics):
        assert dm.spend_usd == det.spend_usd
        assert dm.qualifying_outcomes == det.qualifying_outcomes

    # 2. Prompt-term net_value (case_36) & zero-omission rejection
    req36 = all_requests["case_36"]
    ev36 = store.build_case_evidence(req36)
    dm_map36 = {dm.ad_variant_id: dm for dm in ev36.eligible_metrics}
    assert dm_map36["ad_09"].primary.value == pytest.approx(4819.36)
    assert dm_map36["ad_11"].primary.value == pytest.approx(4259.36)
    plan36 = _build_deterministic_fallback_plan(req36, ev36)
    assert verify_plan(plan36, req36, ev36).passed
    assert [(a.ad_variant_id, a.allocation_usd) for a in plan36.allocations] == [("ad_09", 125)]

    zero_dms36 = [
        dm.model_copy(update={"primary": dm.primary.model_copy(update={"value": 0.0, "status": "projected"})})
        if dm.ad_variant_id == "ad_11"
        else dm
        for dm in plan36.decision_metrics
    ]
    bad36 = plan36.model_copy(update={"decision_metrics": zero_dms36})
    vres36 = verify_plan(bad36, req36, ev36)
    assert not vres36.passed and any(i.code == "NET_VALUE_ZERO_OMISSION" for i in vres36.issues)

    # 3. Finance-terms net_value (case_59 positive, case_470 both negative -> unallocated)
    req59 = all_requests["case_59"]
    ev59 = store.build_case_evidence(req59)
    dm_map59 = {dm.ad_variant_id: dm for dm in ev59.eligible_metrics}
    assert dm_map59["ad_101"].primary.value == pytest.approx(46.65)
    assert dm_map59["ad_102"].primary.value == pytest.approx(26.0)
    plan59 = _build_deterministic_fallback_plan(req59, ev59)
    assert verify_plan(plan59, req59, ev59).passed
    assert [(a.ad_variant_id, a.allocation_usd) for a in plan59.allocations] == [("ad_101", 135)]

    req470 = all_requests["case_470"]
    ev470 = store.build_case_evidence(req470)
    plan470 = _build_deterministic_fallback_plan(req470, ev470)
    assert verify_plan(plan470, req470, ev470).passed
    assert plan470.allocations == []
    assert plan470.unallocated_budget_usd == 135


def test_pending_not_settled_zero_check(store: DatasetStore, all_requests: dict) -> None:
    from agent import _build_deterministic_fallback_plan
    from schemas import CreativeRecommendation

    req232 = all_requests["case_232"]
    ev232 = store.build_case_evidence(req232)
    base232 = _build_deterministic_fallback_plan(req232, ev232)
    bad232 = base232.model_copy(
        update={
            "creative_recommendations": [
                CreativeRecommendation(
                    ad_variant_id="ad_102",
                    element="copy",
                    proposed_change="Revise tiramisu hook.",
                )
            ],
            "rationale": (
                "Commit $67 to ad_101. Because ad_102's current launch cohort has a settled count of zero "
                "fulfilled paid orders, we recommend a follow-up creative test."
            ),
        }
    )
    vres_bad = verify_plan(bad232, req232, ev232)
    codes_bad = {i.code for i in vres_bad.issues}
    assert "PENDING_CLAIMED_SETTLED_ZERO" in codes_bad
    assert "PENDING_TEST_CONDITION_NOT_MET" in codes_bad

    # Negated / unsettled phrasing (like case_210) must pass
    req210 = all_requests["case_210"]
    ev210 = store.build_case_evidence(req210)
    base210 = _build_deterministic_fallback_plan(req210, ev210)
    ok210 = base210.model_copy(
        update={
            "rationale": (
                "Commit $62 to ad_136. Do not fund or revise ad_135 yet: its primary outcome is pending "
                "with a null unsettled count, so the condition for a settled count of zero is not met."
            )
        }
    )
    assert verify_plan(ok210, req210, ev210).passed


def test_indivisible_block_and_scope_attribute_checks(
    store: DatasetStore, all_requests: dict
) -> None:
    from agent import _build_deterministic_fallback_plan

    # Indivisible block (case_54: ad_41=$150 block, ad_42=$71 block, budget=$160, at most one block)
    req54 = all_requests["case_54"]
    ev54 = store.build_case_evidence(req54)
    base54 = _build_deterministic_fallback_plan(req54, ev54)
    assert [(a.ad_variant_id, a.allocation_usd) for a in base54.allocations] == [("ad_41", 150)]
    assert base54.unallocated_budget_usd == 10
    assert verify_plan(base54, req54, ev54).passed

    partial54 = base54.model_copy(
        update={
            "allocations": [
                AllocationItem(ad_variant_id="ad_42", scope=ScopeRef(scope_id="scope_336"), allocation_usd=71),
                AllocationItem(ad_variant_id="ad_41", scope=ScopeRef(scope_id="scope_336"), allocation_usd=89),
            ],
            "unallocated_budget_usd": 0,
        }
    )
    vres_part = verify_plan(partial54, req54, ev54)
    codes_part = {i.code for i in vres_part.issues}
    assert "INDIVISIBLE_PARTIAL_ALLOCATION" in codes_part
    assert "INDIVISIBLE_MULTIPLE_BLOCKS" in codes_part

    # Scope attributes in gate state + verifier OS check (case_49 has iOS and Android, NOT Linux)
    req49 = all_requests["case_49"]
    ev49 = store.build_case_evidence(req49)
    gate_state = build_sarvam_payload(req49, ev49)["state"]
    assert "os=iOS" in gate_state and "os=Android" in gate_state

    base49 = _build_deterministic_fallback_plan(req49, ev49)
    ok49 = base49.model_copy(update={"rationale": f"{base49.rationale} Eligible scope_666 targets mobile iOS."})
    assert verify_plan(ok49, req49, ev49).passed

    bad49 = base49.model_copy(update={"rationale": f"{base49.rationale} Eligible scope_666 targets Linux users."})
    vres49 = verify_plan(bad49, req49, ev49)
    assert not vres49.passed and any(i.code == "UNSUPPORTED_SCOPE_ATTRIBUTE" for i in vres49.issues)

    # Lowercase "return windows" must NOT trigger OS "Windows", while capitalized "Windows" absent from scopes MUST
    ok_win = base49.model_copy(update={"rationale": f"{base49.rationale} Evaluated across return windows."})
    assert verify_plan(ok_win, req49, ev49).passed
    bad_win = base49.model_copy(update={"rationale": f"{base49.rationale} Targets Windows desktop."})
    vres_win = verify_plan(bad_win, req49, ev49)
    assert not vres_win.passed and any(i.code == "UNSUPPORTED_SCOPE_ATTRIBUTE" for i in vres_win.issues)


def test_model_rate_limiter_paces_per_model_independently() -> None:
    import asyncio
    from retry_utils import ModelRateLimiter

    limiter = ModelRateLimiter(rpm_map={"model-fast": 600.0, "model-other": 600.0})  # 0.1s interval

    async def _run() -> tuple[list[float], float]:
        w1, w2, w_other = await asyncio.gather(
            limiter.acquire("model-fast"),
            limiter.acquire("model-fast"),
            limiter.acquire("model-other"),
        )
        return sorted([w1, w2]), w_other

    same_waits, other_wait = asyncio.run(_run())
    assert same_waits[0] == pytest.approx(0.0, abs=0.01)
    assert same_waits[1] >= 0.08
    assert other_wait == pytest.approx(0.0, abs=0.01)
