"""Experiment design skill: A/B comparison analysis, future test design, and peer benchmarking."""

from __future__ import annotations

from typing import Any

from google.genai import types

from data_tools import CaseEvidence

SKILL_NAME = "experiment_design"

SKILL_INSTRUCTIONS = """[SKILL: experiment_design]
- Call `get_ab_and_peer_context` to inspect completed `ab_tests`, `peer_evidence`, `video_segments`, and test pricing/timing notes inside `ad_limits.reason`.
- Completed A/B tests (`status: "analyzed"`): include when relevant to the request. Use exact `comparison_id`, recorded `arms`, `varied`, `held_fixed`, and a `finding` reporting primary & secondary metrics per arm, limit pass/fail, pending status, and whether the comparison isolated one variable or was confounded by multiple changes.
- Proposed tests (`status: "proposed"`): include ONLY when the request asks to propose, sketch, or draft a future test. Set `comparison_id: null`, short `arms`, `varied`, `held_fixed`, and a `decision_rule` specifying both primary and secondary criteria.
- Test feasibility: when test prices appear in the request or `ad_limits.reason`, compute `estimated_cost_usd` (sum of arms + one-time fees), set `available_for_test_usd = unallocated_budget_usd` (do NOT subtract test cost from `unallocated_budget_usd`), and set `fits_budget = (available_for_test_usd >= estimated_cost_usd)`. Include `fits_deadline` only when a result deadline is specified.
- Peer ads: use peer creatives for test ideas; use peer performance as a benchmark ONLY when goal, audience, offer, and measurement window are directly comparable (otherwise explain why it is not comparable)."""


def get_ab_and_peer_context_tool(evidence: CaseEvidence) -> dict[str, Any]:
    """Return cutoff-filtered completed A/B comparisons, peer ad evidence, video segments, and limit test notes."""
    limit_notes = [
        {
            "limit_id": lim.limit_id,
            "scope_id": lim.scope_id,
            "ad_id": lim.ad_id,
            "is_active": lim.is_active,
            "effective_on": lim.effective_on,
            "reason": lim.reason,
        }
        for lim in list(evidence.active_limits.values()) + evidence.upcoming_limits
        if lim.reason
    ]
    return {
        "ab_tests": evidence.ab_tests,
        "peer_evidence": evidence.peer_evidence,
        "video_segments": evidence.video_segments,
        "limit_notes": limit_notes,
    }


TOOL_DECLARATIONS: list[types.FunctionDeclaration] = [
    types.FunctionDeclaration(
        name="get_ab_and_peer_context",
        description=(
            "Retrieve cutoff-filtered completed A/B comparisons, peer competitor ad evidence, "
            "video segment engagement metrics, and ad-limit test pricing/timing notes."
        ),
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    )
]
