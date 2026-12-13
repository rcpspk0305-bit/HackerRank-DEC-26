"""Pydantic v2 schemas for inputs, outputs, traces, and compact CSV serialization."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _clean_number(v: float | int) -> float | int:
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return round(v, 4) if isinstance(v, float) else v


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float = Field(ge=0)
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return float(v)


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int = Field(gt=0)


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: Literal["percent"] = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendation(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _check_status_fields(self) -> "ComparisonItem":
        if self.status == "analyzed" and (not self.comparison_id or not self.finding):
            raise ValueError("analyzed comparisons require non-empty comparison_id and finding")
        if self.status == "proposed" and (self.comparison_id is not None or not self.decision_rule):
            raise ValueError("proposed comparisons require comparison_id=None and non-empty decision_rule")
        return self


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


def _serialize_decision_metric(dm: DecisionMetricItem) -> dict[str, Any]:
    primary_d = {
        "name": dm.primary.name,
        "value": _clean_number(dm.primary.value) if dm.primary.value is not None else None,
        "unit": dm.primary.unit,
        "status": dm.primary.status,
    }
    sec_d: dict[str, Any] = {
        "name": dm.secondary.name,
        "value": _clean_number(dm.secondary.value) if dm.secondary.value is not None else None,
        "unit": dm.secondary.unit,
        "status": dm.secondary.status,
        "operator": dm.secondary.operator,
        "limit": _clean_number(dm.secondary.limit),
        "meets_limit": dm.secondary.meets_limit,
    }
    if dm.secondary.numerator is not None:
        sec_d["numerator"] = dm.secondary.numerator
    if dm.secondary.denominator is not None:
        sec_d["denominator"] = dm.secondary.denominator

    out: dict[str, Any] = {
        "ad_variant_id": dm.ad_variant_id,
        "scope": {"scope_id": dm.scope.scope_id},
    }
    if dm.spend_usd is not None:
        out["spend_usd"] = _clean_number(dm.spend_usd)
    if dm.qualifying_outcomes is not None:
        out["qualifying_outcomes"] = dm.qualifying_outcomes
    out["primary"] = primary_d
    out["secondary"] = sec_d
    return out


def _serialize_creative_rec(rec: CreativeRecommendation) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ad_variant_id": rec.ad_variant_id,
        "element": rec.element,
        "proposed_change": rec.proposed_change,
    }
    if rec.reference is not None:
        out["reference"] = rec.reference
    if rec.reason is not None:
        out["reason"] = rec.reason
    if rec.source_id is not None:
        out["source_id"] = rec.source_id
    return out


def _serialize_comparison(comp: ComparisonItem) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": comp.status,
        "comparison_id": comp.comparison_id,
        "arms": comp.arms,
        "varied": comp.varied,
        "held_fixed": comp.held_fixed,
    }
    if comp.finding is not None:
        out["finding"] = comp.finding
    if comp.decision_rule is not None:
        out["decision_rule"] = comp.decision_rule
    for opt_key in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
        val = getattr(comp, opt_key)
        if val is not None:
            out[opt_key] = _clean_number(val) if isinstance(val, (int, float)) else val
    if comp.model_extra:
        for k, v in comp.model_extra.items():
            if v is not None:
                out[k] = v
    return out


class CampaignPlanOutput(BaseModel):
    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        allocs = [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope": {"scope_id": a.scope.scope_id},
                "allocation_usd": _clean_number(a.allocation_usd),
            }
            for a in self.allocations
        ]
        dms = [_serialize_decision_metric(dm) for dm in self.decision_metrics]
        crecs = [_serialize_creative_rec(c) for c in self.creative_recommendations]
        comps = [_serialize_comparison(c) for c in self.comparisons]
        refs = [{"source_id": r.source_id, "detail": r.detail} for r in self.evidence_refs]
        unalloc = _clean_number(self.unallocated_budget_usd)
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json(allocs),
            "unallocated_budget_usd": str(unalloc),
            "decision_metrics_json": _compact_json(dms),
            "creative_recommendations_json": _compact_json(crecs),
            "comparisons_json": _compact_json(comps),
            "evidence_refs_json": _compact_json(refs),
            "rationale": self.rationale.strip(),
        }


class MediaExtraction(BaseModel):
    ad_id: str
    media_path: str
    media_type: Literal["image", "video", "text_only"]
    visual_summary: str
    audio_transcript: str | None = None
    on_screen_text: list[str] = Field(default_factory=list)
    offers_and_claims: list[str] = Field(default_factory=list)
    cta_details: str | None = None
    timestamped_events: list[dict[str, Any]] = Field(default_factory=list)
    model: str


class DecisionGateResult(BaseModel):
    provider: Literal["sarvam-prism", "gemini-decision-1", "heuristic-fallback"]
    creative_relevant_p: float
    ab_isolated_p: float | None = None
    peer_comparable_p: float | None = None
    action_choice: Literal["fund", "fund_and_test", "test_only", "hold_unallocated"]
    action_probabilities: dict[str, float] = Field(default_factory=dict)
    # Raw probability P(action_choice) from probabilities[choice] / noul, NOT rescaled confidence.
    action_confidence: float
    experiment_relevant_p: float = 0.0
    holdback_p: float = 0.0
    active_skills: list[str] = Field(default_factory=list)
    fallback_reason: str | None = None
    borderline: bool
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    input_tokens: int = 0


class VerifierIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str


class VerifierResult(BaseModel):
    passed: bool
    issues: list[VerifierIssue] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    summary: str = ""
    latency_ms: float = 0.0


class ModelCallUsage(BaseModel):
    provider: str
    model: str
    purpose: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    thinking_level: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class CaseTrace(BaseModel):
    case_id: str
    campaign_id: str
    as_of: str
    retrieved_source_ids: list[str] = Field(default_factory=list)
    gate_result: DecisionGateResult | None = None
    active_skills: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    media_observations: list[MediaExtraction] = Field(default_factory=list)
    verifier_history: list[VerifierResult] = Field(default_factory=list)
    retries: int = 0
    thinking_level: str | None = None
    escalated_to_neon: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    model_calls: list[ModelCallUsage] = Field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    used_deterministic_fallback: bool = False
    final_plan: dict[str, Any] | None = None
