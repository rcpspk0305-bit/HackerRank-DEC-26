"""Shared deterministic verifier used by both agent.py (closed-loop retry) and evaluation/main.py."""

from __future__ import annotations

from collections import defaultdict
import re

from data_tools import CaseEvidence, is_indivisible_limit
from schemas import CampaignPlanOutput, MarketingRequest, VerifierIssue, VerifierResult


def verify_plan(
    plan: CampaignPlanOutput,
    req: MarketingRequest,
    evidence: CaseEvidence,
) -> VerifierResult:
    issues: list[VerifierIssue] = []

    def err(code: str, msg: str) -> None:
        issues.append(VerifierIssue(code=code, severity="error", message=msg))

    if plan.case_id != req.case_id:
        err("CASE_ID_MISMATCH", f"plan.case_id={plan.case_id} != req.case_id={req.case_id}")

    # 1. Exact budget conservation (proposed test costs do NOT subtract from unallocated_budget_usd)
    alloc_sum = sum(float(a.allocation_usd) for a in plan.allocations)
    unalloc = float(plan.unallocated_budget_usd)
    if unalloc < -1e-9:
        err("NEGATIVE_UNALLOCATED", f"unallocated_budget_usd={unalloc} < 0")
    if abs(alloc_sum + unalloc - float(req.budget_usd)) > 0.01:
        err(
            "BUDGET_CONSERVATION",
            f"sum(allocations)={alloc_sum} + unallocated={unalloc} != budget_usd={req.budget_usd}",
        )

    for comp in plan.comparisons:
        if comp.status == "proposed" and comp.estimated_cost_usd is not None:
            if comp.available_for_test_usd is not None:
                if abs(float(comp.available_for_test_usd) - unalloc) > 0.01:
                    err(
                        "TEST_AVAILABLE_BUDGET_MISMATCH",
                        f"available_for_test_usd={comp.available_for_test_usd} != unallocated_budget_usd={unalloc}",
                    )
                if comp.fits_budget is not None:
                    expected_fits = (float(comp.available_for_test_usd) + 1e-9) >= float(
                        comp.estimated_cost_usd
                    )
                    if comp.fits_budget != expected_fits:
                        err(
                            "TEST_FITS_BUDGET_MISMATCH",
                            f"fits_budget={comp.fits_budget} inconsistent with available={comp.available_for_test_usd} vs est={comp.estimated_cost_usd}",
                        )

    # 2. Eligibility, uniqueness, scope caps, ad_limits (reported_on <= as_of AND effective_on <= as_of)
    seen_alloc_pairs: set[tuple[str, str]] = set()
    scope_alloc_totals: dict[str, float] = defaultdict(float)
    det_metrics_map = {(dm.ad_variant_id, dm.scope.scope_id): dm for dm in evidence.eligible_metrics}
    q_low = req.question.lower()

    for alloc in plan.allocations:
        aid = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = float(alloc.allocation_usd)

        if amt <= 0:
            err("NON_POSITIVE_ALLOCATION", f"allocation_usd={amt} for ({aid}, {sid}) must be > 0")

        pair = (aid, sid)
        if pair in seen_alloc_pairs:
            err("DUPLICATE_ALLOCATION", f"Duplicate allocation for ({aid}, {sid})")
        seen_alloc_pairs.add(pair)

        if sid not in evidence.eligible_scopes:
            err("INELIGIBLE_SCOPE", f"Scope {sid} is not eligible for {req.case_id}")
        else:
            scope_alloc_totals[sid] += amt

        ad_row = evidence.ads.get(aid)
        if ad_row is None or ad_row.get("ad_source") != "campaign" or ad_row.get("campaign_id") != req.campaign_id:
            err("INVALID_AD_VARIANT", f"Ad {aid} is not a campaign ad for {req.campaign_id}")

        lim = evidence.active_limits.get((sid, aid))
        if lim is not None:
            if lim.remaining_capacity == 0:
                err("AD_CAPACITY_EXHAUSTED", f"{lim.limit_id} has remaining_capacity=0 for ({aid}, {sid})")
            if lim.max_spend_usd is not None and amt > lim.max_spend_usd + 1e-6:
                err(
                    "AD_LIMIT_EXCEEDED",
                    f"Allocation ${amt} for ({aid}, {sid}) exceeds {lim.limit_id} max_spend_usd=${lim.max_spend_usd}",
                )
            if is_indivisible_limit(lim) and lim.max_spend_usd is not None and 0 < amt < float(lim.max_spend_usd) - 0.01:
                err(
                    "INDIVISIBLE_PARTIAL_ALLOCATION",
                    f"Allocation ${amt} for ({aid}, {sid}) is a partial placement; {lim.limit_id} requires full indivisible block ${lim.max_spend_usd}",
                )

        if "full-budget alternatives" in q_low and 0 < amt < float(req.budget_usd) - 0.01:
            err(
                "INDIVISIBLE_PARTIAL_ALLOCATION",
                f"Full-budget reservation for ({aid}, {sid}) must allocate full ${req.budget_usd}, got ${amt}",
            )

        # 3. Secondary limit & primary status check for allocated pairs
        det_dm = det_metrics_map.get(pair)
        if det_dm is None:
            err("UNOBSERVED_ALLOCATION_PAIR", f"No delivery metrics for ({aid}, {sid}) in eligible scopes")
        else:
            if det_dm.secondary.status != "confirmed" or det_dm.secondary.meets_limit is not True:
                err(
                    "SECONDARY_LIMIT_VIOLATION",
                    f"Allocated ({aid}, {sid}) has secondary status={det_dm.secondary.status}, meets_limit={det_dm.secondary.meets_limit}",
                )
            allow_projected = req.objective == "net_value" and evidence.needs_prompt_unit_values
            if det_dm.primary.status in ("pending", "unavailable") and not allow_projected:
                err(
                    "PRIMARY_STATUS_NOT_CONFIRMED",
                    f"Allocated ({aid}, {sid}) has primary status={det_dm.primary.status}",
                )
            if req.objective == "net_value" and det_dm.primary.value is not None and float(det_dm.primary.value) <= 0:
                err(
                    "NEGATIVE_NET_VALUE_ALLOCATION",
                    f"Allocated ({aid}, {sid}) has non-positive net_value={det_dm.primary.value}",
                )

    has_indivisible_case = any(is_indivisible_limit(l) for l in evidence.active_limits.values()) or (
        "full-budget alternatives" in q_low
    )
    if (
        has_indivisible_case
        and any(k in q_low for k in ("book at most one", "use at most one", "at most one complete block", "full-budget alternatives"))
        and len(plan.allocations) > 1
    ):
        err(
            "INDIVISIBLE_MULTIPLE_BLOCKS",
            f"Request permits at most one indivisible block, got {len(plan.allocations)} allocations",
        )

    for sid, total in scope_alloc_totals.items():
        cap = evidence.eligible_scopes[sid].get("max_spend_usd")
        if cap is not None and total > float(cap) + 1e-6:
            err("SCOPE_CAP_EXCEEDED", f"Total allocated ${total} in {sid} exceeds scope max_spend_usd=${cap}")

    # 4. decision_metrics_json coverage and math verification
    plan_dm_map: dict[tuple[str, str], object] = {}
    for dm in plan.decision_metrics:
        pair = (dm.ad_variant_id, dm.scope.scope_id)
        if dm.scope.scope_id not in evidence.eligible_scopes:
            err("INELIGIBLE_DECISION_METRIC", f"decision_metrics includes non-eligible scope {dm.scope.scope_id}")
        if pair in plan_dm_map:
            err("DUPLICATE_DECISION_METRIC", f"Duplicate decision_metric for {pair}")
        plan_dm_map[pair] = dm

    missing_pairs = set(det_metrics_map) - set(plan_dm_map)
    if missing_pairs:
        err("MISSING_DECISION_METRICS", f"Missing eligible (ad, scope) pairs in decision_metrics: {sorted(missing_pairs)}")

    for pair, det_dm in det_metrics_map.items():
        p_dm = plan_dm_map.get(pair)
        if p_dm is None:
            continue
        # Historical spend_usd & qualifying_outcomes checks (only when field is populated; sample GT omits spend_usd on case_01)
        if p_dm.spend_usd is not None and det_dm.spend_usd is not None:
            if abs(float(p_dm.spend_usd) - float(det_dm.spend_usd)) > 0.02:
                err(
                    "SPEND_USD_MISMATCH",
                    f"{pair}: decision_metrics.spend_usd={p_dm.spend_usd} != historical delivery spend_usd={det_dm.spend_usd}",
                )
        if p_dm.qualifying_outcomes is not None and p_dm.qualifying_outcomes != det_dm.qualifying_outcomes:
            err(
                "QUALIFYING_OUTCOMES_MISMATCH",
                f"{pair}: decision_metrics.qualifying_outcomes={p_dm.qualifying_outcomes} != historical {det_dm.qualifying_outcomes}",
            )

        # Secondary checks
        if p_dm.secondary.name != det_dm.secondary.name:
            err("SECONDARY_NAME_MISMATCH", f"{pair}: expected {det_dm.secondary.name}, got {p_dm.secondary.name}")
        if p_dm.secondary.operator != det_dm.secondary.operator or abs(p_dm.secondary.limit - det_dm.secondary.limit) > 1e-6:
            err("SECONDARY_RULE_MISMATCH", f"{pair}: secondary operator/limit mismatch")
        if p_dm.secondary.status != det_dm.secondary.status:
            err("SECONDARY_STATUS_MISMATCH", f"{pair}: expected secondary status={det_dm.secondary.status}, got {p_dm.secondary.status}")
        if p_dm.secondary.meets_limit != det_dm.secondary.meets_limit:
            err("SECONDARY_MEETS_MISMATCH", f"{pair}: expected meets_limit={det_dm.secondary.meets_limit}, got {p_dm.secondary.meets_limit}")
        if det_dm.secondary.value is not None and p_dm.secondary.value is not None:
            if abs(float(p_dm.secondary.value) - float(det_dm.secondary.value)) > 0.03:
                err("SECONDARY_VALUE_MISMATCH", f"{pair}: expected secondary {det_dm.secondary.value}, got {p_dm.secondary.value}")

        # Primary checks
        if p_dm.primary.name != det_dm.primary.name:
            err("PRIMARY_NAME_MISMATCH", f"{pair}: expected {det_dm.primary.name}, got {p_dm.primary.name}")
        if req.objective == "net_value" and evidence.needs_prompt_unit_values:
            if det_dm.qualifying_outcomes is not None and det_dm.qualifying_outcomes > 0:
                if p_dm.primary.value is None or p_dm.primary.status in ("unavailable", "pending"):
                    err(
                        "NET_VALUE_MISSING",
                        f"{pair}: net_value must be calculated from prompt/finance terms, not {p_dm.primary.status}/null",
                    )
                elif det_dm.primary.value is not None:
                    if abs(float(p_dm.primary.value)) < 1e-6 and abs(float(det_dm.primary.value)) > 0.01:
                        err(
                            "NET_VALUE_ZERO_OMISSION",
                            f"{pair}: net_value cannot be 0 by omission; expected {det_dm.primary.value}",
                        )
                    elif abs(float(p_dm.primary.value) - float(det_dm.primary.value)) > 0.05:
                        err(
                            "PRIMARY_VALUE_MISMATCH",
                            f"{pair}: expected calculated net_value {det_dm.primary.value}, got {p_dm.primary.value}",
                        )
        else:
            if p_dm.primary.status != det_dm.primary.status:
                err("PRIMARY_STATUS_MISMATCH", f"{pair}: expected primary status={det_dm.primary.status}, got {p_dm.primary.status}")
            if det_dm.primary.value is not None and p_dm.primary.value is not None:
                if abs(float(p_dm.primary.value) - float(det_dm.primary.value)) > 0.03:
                    err("PRIMARY_VALUE_MISMATCH", f"{pair}: expected primary {det_dm.primary.value}, got {p_dm.primary.value}")

    # 4b. Pending vs settled zero & unsupported scope-attribute checks
    pending_ad_ids = {dm.ad_variant_id for dm in evidence.eligible_metrics if dm.primary.status == "pending"}
    has_settled_zero = any(
        dm.qualifying_outcomes == 0 and dm.primary.status != "pending" for dm in evidence.eligible_metrics
    )
    if pending_ad_ids and not has_settled_zero:
        texts_to_check = [plan.rationale] + [c.finding or "" for c in plan.comparisons] + [r.reason or "" for r in plan.creative_recommendations]
        for txt in texts_to_check:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
                if re.search(r"\bsettled\s+(?:count\s+of\s+zero|zero|0)\b", sent, re.I):
                    is_negated = bool(
                        re.search(
                            r"\b(?:not|no|never|neither|without|unsettled|instead of|rather than|only if|not met|does not|doesn't|cannot|can't|do not|don't|isn't|aren't|would not)\b",
                            sent,
                            re.I,
                        )
                    )
                    if not is_negated:
                        err(
                            "PENDING_CLAIMED_SETTLED_ZERO",
                            f"Pending outcome claimed as settled zero: '{sent.strip()}'",
                        )
        if re.search(r"only if the current cohort has a settled count of zero", req.question, re.I):
            cond_ads = re.findall(r"for\s+(ad_\d+)\s+only if", req.question, re.I)
            for target_ad in cond_ads:
                if target_ad in pending_ad_ids:
                    bad_crec = any(c.ad_variant_id == target_ad for c in plan.creative_recommendations)
                    bad_comp = any(
                        comp.status == "proposed" and target_ad in " ".join(comp.arms + [comp.decision_rule or ""])
                        for comp in plan.comparisons
                    )
                    if bad_crec or bad_comp:
                        err(
                            "PENDING_TEST_CONDITION_NOT_MET",
                            f"{target_ad} has primary.status='pending' (unsettled), not a settled count of zero; do not recommend a follow-up creative test.",
                        )

    all_case_scopes = list(evidence.eligible_scopes.values()) + list(evidence.ineligible_scopes.values())
    scope_os_lower = {str(sc.get("os") or "").lower() for sc in all_case_scopes}
    scope_device_lower = {str(sc.get("device") or "").lower() for sc in all_case_scopes}
    allowed_context_text = " ".join(
        [req.question, evidence.campaign_brief]
        + [str(ad.get("ad_copy") or "") for ad in evidence.ads.values()]
    )
    os_patterns = [
        ("iOS", re.compile(r"\biOS\b")),
        ("iPadOS", re.compile(r"\biPadOS\b")),
        ("macOS", re.compile(r"\bmacOS\b")),
        ("ChromeOS", re.compile(r"\bChromeOS\b")),
        ("Windows", re.compile(r"\bWindows\b(?!\s+(?:of|for|in|are|were|that)\b)")),
        ("Android", re.compile(r"\bAndroid\b", re.I)),
        ("Linux", re.compile(r"\bLinux\b", re.I)),
    ]
    for tok, pat in os_patterns:
        if pat.search(plan.rationale):
            if tok.lower() not in scope_os_lower and not re.search(rf"\b{re.escape(tok)}\b", allowed_context_text, re.I):
                err(
                    "UNSUPPORTED_SCOPE_ATTRIBUTE",
                    f"Rationale claims OS '{tok}' which is absent from case_scopes and case evidence.",
                )
    if re.search(r"\btablet\b", plan.rationale, re.I):
        if "tablet" not in scope_device_lower and not re.search(r"\btablet\b", allowed_context_text, re.I):
            err(
                "UNSUPPORTED_SCOPE_ATTRIBUTE",
                "Rationale claims device 'tablet' which is absent from case_scopes and case evidence.",
            )

    # 5. Evidence citation integrity & cutoff enforcement
    if not plan.evidence_refs:
        err("EMPTY_EVIDENCE_REFS", "evidence_refs_json must not be empty")
    if not plan.rationale or not plan.rationale.strip():
        err("EMPTY_RATIONALE", "rationale must not be empty")

    cited_ids: set[str] = set()
    for ref in plan.evidence_refs:
        cited_ids.add(ref.source_id)
        if ref.source_id in evidence.future_source_ids:
            err("FUTURE_CITATION", f"Cited source_id {ref.source_id} is reported after as_of={req.as_of}")
        elif ref.source_id not in evidence.valid_source_ids:
            err("UNKNOWN_CITATION", f"Cited source_id {ref.source_id} not in retrieved evidence for {req.case_id}")

    for rec in plan.creative_recommendations:
        if rec.source_id is not None:
            if rec.source_id in evidence.future_source_ids:
                err("FUTURE_CREATIVE_SOURCE", f"creative_recommendations source_id {rec.source_id} is after as_of")
            elif rec.source_id not in evidence.valid_source_ids:
                err("UNKNOWN_CREATIVE_SOURCE", f"creative_recommendations source_id {rec.source_id} not retrieved")

    for comp in plan.comparisons:
        if comp.comparison_id is not None:
            if comp.comparison_id in evidence.future_source_ids:
                err("FUTURE_COMPARISON_ID", f"comparison_id {comp.comparison_id} is after as_of")
            elif comp.comparison_id not in evidence.valid_source_ids:
                err("UNKNOWN_COMPARISON_ID", f"comparison_id {comp.comparison_id} not retrieved")

    if req.case_id not in cited_ids:
        err("MISSING_CASE_CITATION", f"evidence_refs must cite {req.case_id}")

    # Every allocated scope must be cited directly or via a binding active ad_limit in that scope
    for alloc in plan.allocations:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        lim = evidence.active_limits.get((sid, aid))
        if sid not in cited_ids and not (lim and lim.limit_id in cited_ids):
            err("MISSING_ALLOCATED_SCOPE_CITATION", f"Allocated scope {sid} is not cited in evidence_refs")
        if lim is not None and lim.limit_id not in cited_ids:
            err("MISSING_LIMIT_CITATION", f"Active binding limit {lim.limit_id} for ({aid}, {sid}) not cited")

    passed = not any(i.severity == "error" for i in issues)
    return VerifierResult(passed=passed, issues=issues)
