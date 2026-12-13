"""System 1 Skill Router & Decision Gate via Sarvam Prism (/v2/systemone) with Gemini Decision 1 fallback."""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import httpx

from data_tools import CaseEvidence
from retry_utils import DEFAULT_BASE_DELAY, MAX_HTTP_RETRIES, post_with_retries
from schemas import DecisionGateResult, MarketingRequest, ModelCallUsage
from usage import UsageTracker

SARVAM_SYSTEMONE_URL = "https://api.sarvam.ai/v2/systemone"
GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
# Conservative char cap keeping state + per-question instructions well below Prism's 32,768-token limit.
MAX_STATE_CHARS = 78_000
BACKOFF_BASE_DELAY = DEFAULT_BASE_DELAY


def build_gate_state_text(req: MarketingRequest, evidence: CaseEvidence) -> str:
    """Build compact <=32K-token state summary for System 1 skill routing and gating."""
    lines = [
        f"CASE: {req.case_id} | CAMPAIGN: {req.campaign_id} | AS_OF: {req.as_of} | DEADLINE: {req.decision_deadline}",
        f"BUDGET_USD: {req.budget_usd} | OBJECTIVE: {req.objective} | SUCCESS_EVENT: {req.success_event}",
        f"OUTCOME_VALUE_USD: {req.outcome_value_usd} | INCENTIVE_COST_USD: {req.incentive_cost_usd}",
        f"SECONDARY_RULE: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        f"REQUEST: {req.question}",
        "",
        "CAMPAIGN BRIEF SUMMARY:",
        evidence.campaign_brief[:1500],
        "",
        f"ELIGIBLE SCOPES ({len(evidence.eligible_scopes)}):",
    ]
    for sid, sc in sorted(evidence.eligible_scopes.items()):
        lines.append(
            f"  - {sid}: {sc['country']}/{sc['region']} | {sc['platform']}/{sc['channel']} | "
            f"device={sc['device']} os={sc['os']} age={sc['age_band']} | "
            f"{sc['audience']} | lang={sc['language']} | cap={sc['max_spend_usd']}"
        )
    lines.append(f"INELIGIBLE SCOPES ({len(evidence.ineligible_scopes)}):")
    for sid, sc in sorted(evidence.ineligible_scopes.items()):
        lines.append(
            f"  - {sid}: {sc['country']}/{sc['region']} | {sc['platform']}/{sc['channel']} | "
            f"device={sc['device']} os={sc['os']} age={sc['age_band']} | {sc['audience']}"
        )

    lines.append("\nELIGIBLE AD-SCOPE METRICS AT CUTOFF:")
    for dm in evidence.eligible_metrics:
        cap = evidence.effective_caps.get((dm.ad_variant_id, dm.scope.scope_id))
        ad = evidence.ads.get(dm.ad_variant_id, {})
        lines.append(
            f"  - {dm.ad_variant_id} @ {dm.scope.scope_id}: spend={dm.spend_usd}, outcomes={dm.qualifying_outcomes}, "
            f"primary={dm.primary.value} ({dm.primary.status}), "
            f"secondary={dm.secondary.value}% ({dm.secondary.status}, meets={dm.secondary.meets_limit}), "
            f"eff_cap={cap}, media={ad.get('media_path') or 'text-only'}"
        )

    if evidence.active_limits or evidence.upcoming_limits:
        lines.append("\nAD LIMITS:")
        for lim in list(evidence.active_limits.values()) + evidence.upcoming_limits:
            tag = "ACTIVE" if lim.is_active else "UPCOMING"
            lines.append(
                f"  - [{tag}] {lim.limit_id} ({lim.ad_id} @ {lim.scope_id}) max=${lim.max_spend_usd} cap={lim.remaining_capacity} eff={lim.effective_on}: {lim.reason}"
            )

    if evidence.ab_tests:
        lines.append("\nCOMPLETED A/B TESTS:")
        for ab in evidence.ab_tests:
            lines.append(f"  - {ab['comparison_id']} (reported {ab['reported_on']}):")
            for arm in ab["arms"]:
                lines.append(
                    f"    * {arm['arm_id']} ads={arm['ad_ids']} spend={arm['spend_usd']} outcomes={arm['qualifying_outcomes']} "
                    f"primary={arm['primary']['value']} sec={arm['secondary']['value']}% | changed={arm['changed_element']} | fixed={arm['held_fixed']}"
                )

    if evidence.video_segments:
        lines.append(f"\nVIDEO SEGMENTS ({len(evidence.video_segments)}):")
        for seg in evidence.video_segments[:15]:
            lines.append(
                f"  - {seg['segment_report_id']} ({seg['ad_id']} @ {seg['scope_id']}) {seg['timestamp_range']}: "
                f"starts={seg['playbacks_at_start']}, ends={seg['playbacks_at_end']}, cta_clicks={seg['cta_clicks']} ({seg['cta_per_100_starts']}/100)"
            )

    if evidence.peer_evidence:
        lines.append(f"\nPEER ADS ({len(evidence.peer_evidence)}):")
        for p in evidence.peer_evidence:
            ad = p["ad"]
            sc = p["scope"]
            d = p["delivery"]
            lines.append(
                f"  - {ad['ad_id']} ({ad['brand']}) @ {sc['region']} ({sc['audience']}): copy={ad['ad_copy']} | media={ad['media_path']} | spend={d['spend_usd']}"
            )

    return "\n".join(lines)[:MAX_STATE_CHARS]


def _build_questions(evidence: CaseEvidence) -> dict[str, dict[str, Any]]:
    """Build strictly compliant Prism questions (only type, instructions, and criteria for choice)."""
    questions: dict[str, dict[str, Any]] = {
        "creative_audit_skill": {
            "type": "noul",
            "instructions": (
                "Should the creative_audit skill activate because inspecting image visuals, video scenes/timestamps, "
                "audio voiceover, or ad copy/CTA is needed to answer the request or recommend a creative edit/test?"
            ),
        },
        "experiment_design_skill": {
            "type": "noul",
            "instructions": (
                "Should the experiment_design skill activate because completed A/B comparisons, peer benchmarks, "
                "or proposing/costing a future A/B test is needed to answer the request?"
            ),
        },
        "holdback_needed": {
            "type": "noul",
            "instructions": (
                "Should part or all of the budget remain unallocated due to scope/ad caps, failing secondary limits, "
                "pending reports, or zero rollout budget?"
            ),
        },
        "action_mode": {
            "type": "choice",
            "instructions": "Which overall decision posture best fits the client request and evidence at cutoff?",
            "criteria": {
                "fund": "Fund one or more eligible passing placements now with no A/B test needed or requested.",
                "fund_and_test": "Fund eligible passing placement(s) now AND propose/analyze an A/B test or creative recommendation.",
                "test_only": "Zero rollout allocation today (e.g. $0 budget or spend already assigned) and propose a future creative/A/B test.",
                "hold_unallocated": "Leave the full budget unallocated because no eligible candidate passes limits or clears positive net value.",
            },
        },
    }
    if evidence.ab_tests:
        questions["ab_isolated"] = {
            "type": "noul",
            "instructions": (
                "Does the completed A/B comparison isolate a single creative/delivery change with other major variables held fixed "
                "(as opposed to being confounded by multiple simultaneous changes)?"
            ),
        }
    if evidence.peer_evidence:
        questions["peer_comparable"] = {
            "type": "noul",
            "instructions": (
                "Is the supplied peer ad benchmark directly comparable in goal, audience, offer, and measurement window "
                "for decision-making (rather than inspiration-only or non-comparable)?"
            ),
        }
    return questions


def build_sarvam_payload(req: MarketingRequest, evidence: CaseEvidence) -> dict[str, Any]:
    """Build exact POST /v2/systemone payload with zero unsupported keys."""
    return {
        "model": "sarvam-prism",
        "state": build_gate_state_text(req, evidence),
        "questions": _build_questions(evidence),
    }


def _select_active_skills(
    evidence: CaseEvidence,
    creative_p: float,
    experiment_p: float,
) -> list[str]:
    skills = ["budget_allocation"]
    if creative_p >= 0.35 or bool(evidence.video_segments):
        skills.append("creative_audit")
    if experiment_p >= 0.35 or bool(evidence.ab_tests) or bool(evidence.peer_evidence):
        skills.append("experiment_design")
    return skills


def _parse_answers(
    provider: str,
    answers: dict[str, Any],
    input_tokens: int,
    evidence: CaseEvidence,
) -> DecisionGateResult:
    """Parse raw calibrated probabilities (answer.noul / answer.probabilities[choice]), ignoring rescaled confidence."""
    creative_ans = answers.get("creative_audit_skill") or answers.get("creative_relevant") or {}
    creative_p = float(creative_ans.get("noul", 0.5))
    exp_ans = answers.get("experiment_design_skill") or {}
    experiment_p = float(exp_ans.get("noul", 0.5 if (evidence.ab_tests or evidence.peer_evidence) else 0.2))
    hold_ans = answers.get("holdback_needed") or {}
    holdback_p = float(hold_ans.get("noul", 0.5))

    ab_p = (
        float(answers["ab_isolated"]["noul"])
        if "ab_isolated" in answers and "noul" in answers["ab_isolated"]
        else None
    )
    peer_p = (
        float(answers["peer_comparable"]["noul"])
        if "peer_comparable" in answers and "noul" in answers["peer_comparable"]
        else None
    )

    act = answers.get("action_mode", {})
    probs = {str(k): float(v) for k, v in act.get("probabilities", {}).items()}
    choice = str(act.get("choice") or (max(probs, key=probs.get) if probs else "fund"))
    # Strictly use raw probability probabilities[choice] rather than rescaled `confidence`.
    raw_choice_p = float(probs[choice]) if choice in probs else 0.5
    borderline = 0.35 < raw_choice_p < 0.85
    active_skills = _select_active_skills(evidence, creative_p, experiment_p)

    return DecisionGateResult(
        provider=provider,  # type: ignore[arg-type]
        creative_relevant_p=creative_p,
        experiment_relevant_p=experiment_p,
        holdback_p=holdback_p,
        ab_isolated_p=ab_p,
        peer_comparable_p=peer_p,
        action_choice=choice,  # type: ignore[arg-type]
        action_probabilities=probs,
        action_confidence=raw_choice_p,
        active_skills=active_skills,
        borderline=borderline,
        raw_answers=answers,
        input_tokens=input_tokens,
    )


def _heuristic_fallback(
    req: MarketingRequest,
    evidence: CaseEvidence,
    fallback_reason: str | None = None,
) -> DecisionGateResult:
    q = req.question.lower()
    creative_kw = any(
        k in q
        for k in (
            "creative", "video", "image", "still", "shot", "opening", "timestamp",
            "copy", "cta", "cup", "peer", "brief", "headline", "audio", "voiceover",
        )
    )
    wants_test = any(
        k in q for k in ("test", "a/b", "ab ", "experiment", "propose", "sketch", "draft", "compare")
    )
    has_alloc = len(evidence.baseline_allocations) > 0
    if req.budget_usd <= 0 and wants_test:
        choice = "test_only"
    elif has_alloc and wants_test:
        choice = "fund_and_test"
    elif has_alloc:
        choice = "fund"
    else:
        choice = "hold_unallocated"

    creative_p = 0.90 if creative_kw else 0.15
    experiment_p = 0.90 if (wants_test or evidence.ab_tests or evidence.peer_evidence) else 0.15
    holdback_p = 0.90 if (float(evidence.baseline_unallocated_usd) > 0 or req.budget_usd <= 0) else 0.10
    raw_p = 0.60  # borderline so ambiguous fallback cases escalate if needed
    return DecisionGateResult(
        provider="heuristic-fallback",
        creative_relevant_p=creative_p,
        experiment_relevant_p=experiment_p,
        holdback_p=holdback_p,
        ab_isolated_p=0.50 if evidence.ab_tests else None,
        peer_comparable_p=0.50 if evidence.peer_evidence else None,
        action_choice=choice,  # type: ignore[arg-type]
        action_probabilities={choice: raw_p},
        action_confidence=raw_p,
        active_skills=_select_active_skills(evidence, creative_p, experiment_p),
        fallback_reason=fallback_reason,
        borderline=True,
        raw_answers={},
        input_tokens=0,
    )


async def run_decision_gate(
    req: MarketingRequest,
    evidence: CaseEvidence,
    usage_tracker: UsageTracker,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[DecisionGateResult, ModelCallUsage | None]:
    sarvam_payload = build_sarvam_payload(req, evidence)
    state = sarvam_payload["state"]
    questions = sarvam_payload["questions"]

    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=30.0)
    errors: list[str] = []
    try:
        if sarvam_key:
            t0 = time.perf_counter()
            try:
                resp = await post_with_retries(
                    client,
                    SARVAM_SYSTEMONE_URL,
                    headers={
                        "api-subscription-key": sarvam_key,
                        "Content-Type": "application/json",
                    },
                    json_payload=sarvam_payload,
                    max_retries=MAX_HTTP_RETRIES,
                    base_delay=BACKOFF_BASE_DELAY,
                )
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code == 200:
                    data = resp.json()
                    in_tok = int(data.get("usage", {}).get("input_tokens", 0))
                    gate = _parse_answers("sarvam-prism", data.get("answers", {}), in_tok, evidence)
                    call = usage_tracker.record(
                        ModelCallUsage(
                            provider="Sarvam AI (Decisions)",
                            model="sarvam-prism",
                            purpose=f"decision_gate:{req.case_id}",
                            input_tokens=in_tok,
                            output_tokens=0,
                            latency_ms=lat_ms,
                        )
                    )
                    return gate, call
                errors.append(f"sarvam-prism HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:
                errors.append(f"sarvam-prism {type(exc).__name__}: {exc}")
        else:
            errors.append("SARVAM_API_KEY missing")

        if gemini_key:
            t0 = time.perf_counter()
            try:
                resp = await post_with_retries(
                    client,
                    GEMINI_DECISIONS_URL,
                    headers={
                        "x-goog-api-key": gemini_key,
                        "Content-Type": "application/json",
                    },
                    json_payload={"model": "gemini-decision-1", "input": state, "questions": questions},
                    max_retries=MAX_HTTP_RETRIES,
                    base_delay=BACKOFF_BASE_DELAY,
                )
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code == 200:
                    data = resp.json()
                    in_tok = int(data.get("usageMetadata", {}).get("promptTokenCount", 0))
                    gate = _parse_answers("gemini-decision-1", data.get("answers", {}), in_tok, evidence)
                    gate.fallback_reason = "; ".join(errors) if errors else None
                    call = usage_tracker.record(
                        ModelCallUsage(
                            provider="Google GenAI (Decisions)",
                            model="gemini-decision-1",
                            purpose=f"decision_gate:{req.case_id}",
                            input_tokens=in_tok,
                            output_tokens=0,
                            latency_ms=lat_ms,
                        )
                    )
                    return gate, call
                errors.append(f"gemini-decision-1 HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:
                errors.append(f"gemini-decision-1 {type(exc).__name__}: {exc}")
    finally:
        if own_client:
            await client.aclose()

    reason = "; ".join(errors) if errors else "no_decision_provider"
    print(f"[decision_gate] {req.case_id} fallback: {reason}", file=sys.stderr)
    return _heuristic_fallback(req, evidence, fallback_reason=reason), None
