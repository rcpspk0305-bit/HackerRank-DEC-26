"""Budget allocation skill: concise domain rules + brief, metrics, and verifier tools."""

from __future__ import annotations

import json
import re
from typing import Any

from google.genai import types

from data_tools import CaseEvidence
from schemas import CampaignPlanOutput, MarketingRequest, VerifierIssue, VerifierResult
from verifier import verify_plan

SKILL_NAME = "budget_allocation"

SKILL_INSTRUCTIONS = """[SKILL: budget_allocation]
- Cutoff integrity: use ONLY records with `reported_on <= as_of`; only `active_limits` (`effective_on <= as_of`) bind today's spend (ignore `upcoming_limits` for today's allocation).
- Eligibility: fund ONLY `eligible_scopes` and `campaign` ads (never `peer` ads or `ineligible_scopes`). Only cite OS/device targeting (`iOS`, `Android`, `desktop`, `mobile`, `tablet`) actually present in `case_scopes`.
- Qualification: allocate ONLY to `(ad_variant_id, scope_id)` pairs where `secondary.status == "confirmed"`, `secondary.meets_limit == true`, and `primary.status == "confirmed"` (or `primary.status == "projected"` with `net_value > 0` when prompt/finance terms override `net_value`).
- `pending` vs settled zero: `primary.status == "pending"` means the cohort is UNSETTLED — NEVER call it a "settled count of zero" and do NOT trigger a conditional "settled count of zero" follow-up test.
- Indivisible blocks & full-budget alternatives: when `ad_limits.reason` says "indivisible booking" / "No partial placement" or the request states "full-budget alternatives", fund exact full block price (never partial) and at most one block when specified.
- Ranking & cap-aware greedy allocation:
  * `cost_per_outcome`: lowest `primary.value` first.
  * `max_confirmed_outcomes`: highest `primary.value` first (or highest projected whole outcomes at block price for indivisible blocks).
  * `net_value`: highest `net_value / spend_usd` first (or highest positive `net_value` for mutually exclusive full-budget blocks).
  * For each passing candidate in rank order, allocate `min(remaining_budget, remaining_scope_cap, effective_ad_cap)`, decrementing BOTH `remaining_budget` and `remaining_scope_cap`. If an ad-specific cap binds before the scope cap is full, the next passing ad in that scope may take the remaining scope room.
- Conservation: `sum(allocations[].allocation_usd) + unallocated_budget_usd == budget_usd`. Leave unsupported or cap-constrained funds in `unallocated_budget_usd` (proposed test costs NEVER subtract from `unallocated_budget_usd`).
- `decision_metrics`: include EVERY `(ad_variant_id, scope_id)` pair in `eligible_metrics` (including `$0`-cap scopes and pending/failing pairs), always using historical `spend_usd` and calculated `net_value` for every evaluated ad (never `0` by omission).
- `evidence_refs`: cite `case_id`, all allocated `scope_id`s, any binding active `ad-limit_*`, and supporting `outcome-report_*`, `secondary-report_*`, and `delivery_*` IDs from `valid_source_ids`."""


def get_brief_tool(req: MarketingRequest, evidence: CaseEvidence) -> dict[str, Any]:
    """Return the client request metadata and full campaign brief."""
    return {
        "request": req.model_dump(mode="json"),
        "campaign_brief": evidence.campaign_brief,
    }


def query_case_metrics_tool(req: MarketingRequest, evidence: CaseEvidence) -> dict[str, Any]:
    """Return cutoff-filtered scopes, ads, deliveries, reports, limits, caps, and eligible metrics (no pre-computed allocations)."""
    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of.isoformat(),
        "budget_usd": req.budget_usd,
        "objective": req.objective,
        "success_event": req.success_event,
        "outcome_value_usd": req.outcome_value_usd,
        "incentive_cost_usd": req.incentive_cost_usd,
        "secondary_rule": {
            "metric": req.secondary_metric,
            "operator": req.secondary_operator,
            "limit_pct": req.secondary_limit_pct,
        },
        "eligible_scopes": list(evidence.eligible_scopes.values()),
        "ineligible_scopes": list(evidence.ineligible_scopes.values()),
        "ads": [
            ad for ad in sorted(evidence.ads.values(), key=lambda x: x["ad_id"])
            if ad.get("ad_source") == "campaign"
        ],
        "deliveries": evidence.deliveries,
        "outcomes_by_delivery": evidence.outcomes_by_delivery,
        "secondary_by_delivery": evidence.secondary_by_delivery,
        "active_limits": [vars(v) for v in evidence.active_limits.values()],
        "upcoming_limits": [vars(v) for v in evidence.upcoming_limits],
        "eligible_metrics": [dm.model_dump(mode="json") for dm in evidence.eligible_metrics],
        "effective_caps": {f"{aid}@{sid}": cap for (aid, sid), cap in evidence.effective_caps.items()},
        "needs_prompt_unit_values": evidence.needs_prompt_unit_values,
        "valid_source_ids": sorted(evidence.valid_source_ids),
    }


def strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


def verify_candidate_plan_tool(
    plan_json: str | dict[str, Any],
    req: MarketingRequest,
    evidence: CaseEvidence,
) -> tuple[dict[str, Any], CampaignPlanOutput | None, VerifierResult]:
    """Parse and run deterministic closed-loop verification on a candidate CampaignPlanOutput."""
    try:
        parsed = json.loads(strip_json_fences(plan_json)) if isinstance(plan_json, str) else plan_json
        plan = CampaignPlanOutput.model_validate(parsed)
    except Exception as exc:
        issue = VerifierIssue(code="SCHEMA_VALIDATION", severity="error", message=str(exc))
        vres = VerifierResult(passed=False, issues=[issue])
        return (
            {
                "passed": False,
                "issues": [issue.model_dump(mode="json")],
            },
            None,
            vres,
        )

    vres = verify_plan(plan, req, evidence)
    return (
        {
            "passed": vres.passed,
            "issues": [i.model_dump(mode="json") for i in vres.issues],
        },
        plan if vres.passed else None,
        vres,
    )


TOOL_DECLARATIONS: list[types.FunctionDeclaration] = [
    types.FunctionDeclaration(
        name="get_brief",
        description="Retrieve the client marketing request parameters and full campaign brief markdown.",
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="query_case_metrics",
        description=(
            "Query cutoff-filtered eligible and ineligible scopes, campaign ads, deliveries, "
            "outcome and secondary reports, active and upcoming ad limits, effective caps, and eligible metrics."
        ),
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="verify_candidate_plan",
        description=(
            "Validate a complete candidate CampaignPlanOutput JSON against budget conservation, "
            "scope/ad caps, secondary limits, metric math, and cutoff citation integrity."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "plan_json": {
                    "type": "string",
                    "description": "Complete JSON string matching CampaignPlanOutput.",
                }
            },
            "required": ["plan_json"],
        },
    ),
]
