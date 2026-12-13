"""Read-only SQLite and campaign-brief loader with strict as_of cutoff enforcement."""

from __future__ import annotations

import csv
import glob
import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from schemas import (
    AllocationItem,
    DecisionMetricItem,
    EvidenceRef,
    MarketingRequest,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        secs = ms / 1000.0
        mins = int(secs // 60)
        rem = secs - mins * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def is_indivisible_limit(lim: AdLimitRecord | None) -> bool:
    """Return True if an ad_limit specifies an indivisible full-block placement."""
    if lim is None or not lim.reason:
        return False
    low = lim.reason.lower()
    return "indivisible" in low or "no partial" in low


def _parse_prompt_unit_values(question: str) -> dict[str, float]:
    """Extract per-ad signed contribution values stated in the request text."""
    return {
        aid: float(val)
        for val, aid in re.findall(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", question)
    }


def _parse_finance_limit_contribution(reason: str | None) -> float | None:
    """Extract per-order contribution from signed finance terms in ad_limits.reason."""
    if not reason:
        return None
    m = re.search(r"Contribution is \$(\d+(?:\.\d+)?)\s+per qualifying order", reason)
    return float(m.group(1)) if m else None


@dataclass
class AdLimitRecord:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str
    is_active: bool


@dataclass
class CaseEvidence:
    request: MarketingRequest
    campaign_brief: str
    eligible_scopes: dict[str, dict[str, Any]]
    ineligible_scopes: dict[str, dict[str, Any]]
    ads: dict[str, dict[str, Any]]
    deliveries: list[dict[str, Any]]
    outcome_reports: dict[str, dict[str, Any]]  # latest per (delivery_id, event) -> keyed by report_id or grouped
    outcomes_by_delivery: dict[str, list[dict[str, Any]]]
    secondary_by_delivery: dict[str, dict[str, Any]]
    active_limits: dict[tuple[str, str], AdLimitRecord]
    upcoming_limits: list[AdLimitRecord]
    ab_tests: list[dict[str, Any]]
    video_segments: list[dict[str, Any]]
    peer_evidence: list[dict[str, Any]]
    eligible_metrics: list[DecisionMetricItem]
    effective_caps: dict[tuple[str, str], float | None]
    needs_prompt_unit_values: bool
    baseline_allocations: list[AllocationItem]
    baseline_unallocated_usd: float
    baseline_evidence_refs: list[EvidenceRef]
    valid_source_ids: set[str] = field(default_factory=set)
    future_source_ids: set[str] = field(default_factory=set)


class DatasetStore:
    """In-memory index over the 8 read-only SQLite databases and 30 campaign briefs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs: dict[str, str] = self._load_briefs()
        self.ads_by_id: dict[str, dict[str, Any]] = {}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.scopes_by_id: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.peer_scopes_by_id: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_id: dict[str, dict[str, Any]] = {}
        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_rows_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_rows_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.video_segs_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._load_all_dbs()

    def _load_briefs(self) -> dict[str, str]:
        briefs: dict[str, str] = {}
        for path_str in sorted(glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md"))):
            text = Path(path_str).read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                briefs[m.group(1)] = text.strip()
        return briefs

    def _query_all(self, db_name: str, table: str) -> list[dict[str, Any]]:
        conn = _ro_connect(self.dataset_dir / db_name)
        try:
            rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _load_all_dbs(self) -> None:
        for row in self._query_all("ads.sqlite", "ads"):
            self.ads_by_id[row["ad_id"]] = row
            self.ads_by_campaign[row["campaign_id"]].append(row)

        for row in self._query_all("case_scopes.sqlite", "case_scopes"):
            self.scopes_by_id[row["scope_id"]] = row
            if row["case_id"] is None:
                self.peer_scopes_by_id[row["scope_id"]] = row
            else:
                self.scopes_by_case[row["case_id"]].append(row)

        for row in self._query_all("delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_id[row["delivery_id"]] = row
            self.deliveries_by_scope[row["scope_id"]].append(row)

        for row in self._query_all("outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        for row in self._query_all("secondary_reports.sqlite", "secondary_reports"):
            self.secondary_by_delivery[row["delivery_id"]].append(row)

        for row in self._query_all("ad_limits.sqlite", "ad_limits"):
            self.limits_by_scope[row["scope_id"]].append(row)

        for row in self._query_all("ab_tests.sqlite", "ab_tests"):
            self.ab_rows_by_delivery[row["delivery_id"]].append(row)
            self.ab_rows_by_comp[row["comparison_id"]].append(row)

        for row in self._query_all("video_segment_metrics.sqlite", "video_segment_metrics"):
            self.video_segs_by_delivery[row["delivery_id"]].append(row)

    @staticmethod
    def load_requests(csv_path: Path) -> list[MarketingRequest]:
        with open(csv_path, encoding="utf-8", newline="") as f:
            return [MarketingRequest.model_validate(r) for r in csv.DictReader(f)]

    def _latest_outcomes(
        self, delivery_id: str, as_of: str, future_ids: set[str]
    ) -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for row in self.outcomes_by_delivery.get(delivery_id, []):
            if row["reported_on"] > as_of:
                future_ids.add(row["report_id"])
                continue
            prev = latest.get(row["event"])
            if prev is None or (row["reported_on"], row["report_id"]) > (
                prev["reported_on"],
                prev["report_id"],
            ):
                latest[row["event"]] = row
        return list(latest.values())

    def _latest_secondary(
        self, delivery_id: str, metric: str, as_of: str, future_ids: set[str]
    ) -> dict[str, Any] | None:
        best: dict[str, Any] | None = None
        for row in self.secondary_by_delivery.get(delivery_id, []):
            if row["reported_on"] > as_of:
                future_ids.add(row["report_id"])
                continue
            if row["metric"] != metric:
                continue
            if best is None or (row["reported_on"], row["report_id"]) > (
                best["reported_on"],
                best["report_id"],
            ):
                best = row
        return best

    @staticmethod
    def _compute_primary_and_secondary(
        req: MarketingRequest,
        spend_usd: float,
        outcome_rows: list[dict[str, Any]],
        sec_rows: list[dict[str, Any]],
        has_missing_outcome: bool,
    ) -> tuple[int | None, PrimaryMetric, SecondaryMetric, bool]:
        needs_prompt_unit_values = False
        # Primary outcome
        if has_missing_outcome or not outcome_rows or any(r["count"] is None for r in outcome_rows):
            qual_outcomes: int | None = None
            p_status = "pending" if outcome_rows else "unavailable"
        else:
            qual_outcomes = sum(int(r["count"]) for r in outcome_rows)
            p_status = "confirmed"

        if req.objective == "cost_per_outcome":
            if qual_outcomes is None:
                p_val: float | int | None = None
            elif qual_outcomes == 0:
                p_val = None
                p_status = "unavailable"
            else:
                p_val = round(spend_usd / qual_outcomes, 2)
            primary = PrimaryMetric(name="cost_per_outcome", value=p_val, unit="USD", status=p_status)
        elif req.objective == "max_confirmed_outcomes":
            primary = PrimaryMetric(
                name="max_confirmed_outcomes", value=qual_outcomes, unit="count", status=p_status
            )
        else:  # net_value
            if req.outcome_value_usd is None:
                needs_prompt_unit_values = True
                primary = PrimaryMetric(name="net_value", value=None, unit="USD", status="unavailable")
            elif qual_outcomes is None:
                primary = PrimaryMetric(name="net_value", value=None, unit="USD", status=p_status)
            else:
                unit_net = req.outcome_value_usd - (req.incentive_cost_usd or 0.0)
                primary = PrimaryMetric(
                    name="net_value",
                    value=round(qual_outcomes * unit_net - spend_usd, 2),
                    unit="USD",
                    status="confirmed",
                )

        # Secondary metric (pooled across deliveries)
        if not sec_rows:
            secondary = SecondaryMetric(
                name=req.secondary_metric,
                value=None,
                status="unavailable",
                operator=req.secondary_operator,
                limit=req.secondary_limit_pct,
                meets_limit=None,
            )
        elif any(r["numerator"] is None for r in sec_rows):
            secondary = SecondaryMetric(
                name=req.secondary_metric,
                value=None,
                status="pending",
                operator=req.secondary_operator,
                limit=req.secondary_limit_pct,
                meets_limit=None,
            )
        else:
            num = sum(int(r["numerator"]) for r in sec_rows)
            den = sum(int(r["denominator"]) for r in sec_rows)
            if den <= 0:
                secondary = SecondaryMetric(
                    name=req.secondary_metric,
                    value=None,
                    status="unavailable",
                    operator=req.secondary_operator,
                    limit=req.secondary_limit_pct,
                    meets_limit=None,
                )
            else:
                rate = 100.0 * num / den
                if req.secondary_operator == "<=":
                    meets = rate <= req.secondary_limit_pct + 1e-9
                else:
                    meets = rate >= req.secondary_limit_pct - 1e-9
                secondary = SecondaryMetric(
                    name=req.secondary_metric,
                    value=round(rate, 2),
                    status="confirmed",
                    operator=req.secondary_operator,
                    limit=req.secondary_limit_pct,
                    meets_limit=meets,
                    numerator=num,
                    denominator=den,
                )

        return qual_outcomes, primary, secondary, needs_prompt_unit_values

    def build_case_evidence(self, req: MarketingRequest) -> CaseEvidence:
        as_of = req.as_of.isoformat()
        valid_ids: set[str] = {req.case_id}
        future_ids: set[str] = set()

        eligible_scopes: dict[str, dict[str, Any]] = {}
        ineligible_scopes: dict[str, dict[str, Any]] = {}
        for sc in self.scopes_by_case.get(req.case_id, []):
            valid_ids.add(sc["scope_id"])
            if sc["eligible"] == 1:
                eligible_scopes[sc["scope_id"]] = sc
            else:
                ineligible_scopes[sc["scope_id"]] = sc

        # Ads for this campaign (campaign + peer)
        campaign_ads = {a["ad_id"]: a for a in self.ads_by_campaign.get(req.campaign_id, [])}
        for aid in campaign_ads:
            valid_ids.add(aid)

        # Case deliveries strictly <= as_of
        deliveries: list[dict[str, Any]] = []
        deliv_by_id_case: dict[str, dict[str, Any]] = {}
        for sid in list(eligible_scopes) + list(ineligible_scopes):
            for d in self.deliveries_by_scope.get(sid, []):
                if d["delivery_date"] > as_of:
                    future_ids.add(d["delivery_id"])
                    continue
                deliveries.append(d)
                deliv_by_id_case[d["delivery_id"]] = d
                valid_ids.add(d["delivery_id"])
                if d["ad_id"] in self.ads_by_id:
                    campaign_ads.setdefault(d["ad_id"], self.ads_by_id[d["ad_id"]])
                    valid_ids.add(d["ad_id"])

        outcomes_by_del: dict[str, list[dict[str, Any]]] = {}
        outcome_reports_map: dict[str, dict[str, Any]] = {}
        secondary_by_del: dict[str, dict[str, Any]] = {}
        for d in deliveries:
            did = d["delivery_id"]
            outs = self._latest_outcomes(did, as_of, future_ids)
            outcomes_by_del[did] = outs
            for o in outs:
                valid_ids.add(o["report_id"])
                outcome_reports_map[o["report_id"]] = o
            sec = self._latest_secondary(did, req.secondary_metric, as_of, future_ids)
            if sec is not None:
                secondary_by_del[did] = sec
                valid_ids.add(sec["report_id"])
            # Also record any non-matching secondary reports with reported_on > as_of as future
            for s_all in self.secondary_by_delivery.get(did, []):
                if s_all["reported_on"] > as_of:
                    future_ids.add(s_all["report_id"])

        # Ad limits: reported_on <= as_of, separated by effective_on <= as_of vs > as_of
        active_limits: dict[tuple[str, str], AdLimitRecord] = {}
        upcoming_limits: list[AdLimitRecord] = []
        for sid in list(eligible_scopes) + list(ineligible_scopes):
            for row in self.limits_by_scope.get(sid, []):
                if row["reported_on"] > as_of:
                    future_ids.add(row["limit_id"])
                    continue
                valid_ids.add(row["limit_id"])
                rec = AdLimitRecord(
                    limit_id=row["limit_id"],
                    scope_id=row["scope_id"],
                    ad_id=row["ad_id"],
                    max_spend_usd=row["max_spend_usd"],
                    remaining_capacity=row["remaining_capacity"],
                    effective_on=row["effective_on"],
                    reported_on=row["reported_on"],
                    reason=row["reason"],
                    is_active=(row["effective_on"] <= as_of),
                )
                if rec.is_active:
                    key = (rec.scope_id, rec.ad_id)
                    prev = active_limits.get(key)
                    if prev is None or (rec.effective_on, rec.reported_on, rec.limit_id) > (
                        prev.effective_on,
                        prev.reported_on,
                        prev.limit_id,
                    ):
                        active_limits[key] = rec
                else:
                    upcoming_limits.append(rec)

        # Video segments <= as_of
        video_segments: list[dict[str, Any]] = []
        for d in deliveries:
            did = d["delivery_id"]
            for seg in self.video_segs_by_delivery.get(did, []):
                if seg["reported_on"] > as_of:
                    future_ids.add(seg["segment_report_id"])
                    continue
                valid_ids.add(seg["segment_report_id"])
                starts = seg["playbacks_at_start"]
                clicks = seg["cta_clicks"]
                enriched = dict(seg)
                enriched["ad_id"] = d["ad_id"]
                enriched["scope_id"] = d["scope_id"]
                enriched["timestamp_range"] = format_ms_range(
                    seg["segment_start_ms"], seg["segment_end_ms"]
                )
                enriched["cta_per_100_starts"] = (
                    round(100.0 * clicks / starts, 2) if (clicks is not None and starts > 0) else None
                )
                video_segments.append(enriched)

        # Completed A/B tests <= as_of
        comp_ids = {
            row["comparison_id"]
            for d in deliveries
            for row in self.ab_rows_by_delivery.get(d["delivery_id"], [])
            if row["reported_on"] <= as_of
        }
        for d in deliveries:
            for row in self.ab_rows_by_delivery.get(d["delivery_id"], []):
                if row["reported_on"] > as_of:
                    future_ids.add(row["comparison_id"])

        ab_tests: list[dict[str, Any]] = []
        for cid in sorted(comp_ids):
            rows = [r for r in self.ab_rows_by_comp[cid] if r["reported_on"] <= as_of]
            if not rows:
                continue
            valid_ids.add(cid)
            arms_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                arms_map[r["arm_id"]].append(r)

            arms_summary: list[dict[str, Any]] = []
            for arm_id in sorted(arms_map):
                arm_rows = arms_map[arm_id]
                arm_dids = [r["delivery_id"] for r in arm_rows]
                arm_dels = [self.deliveries_by_id[did] for did in arm_dids if did in self.deliveries_by_id]
                arm_spend = sum(float(d["spend_usd"]) for d in arm_dels)
                arm_ad_ids = sorted({d["ad_id"] for d in arm_dels})
                arm_out_rows = []
                missing_out = False
                arm_sec_rows = []
                for did in arm_dids:
                    outs = [
                        o
                        for o in self._latest_outcomes(did, as_of, future_ids)
                        if o["stage"] == "outcome" and o["event"] == req.success_event
                    ]
                    if not outs:
                        missing_out = True
                    else:
                        arm_out_rows.extend(outs)
                    sec = self._latest_secondary(did, req.secondary_metric, as_of, future_ids)
                    if sec is not None:
                        arm_sec_rows.append(sec)
                qual, prim, sec_m, _ = self._compute_primary_and_secondary(
                    req, arm_spend, arm_out_rows, arm_sec_rows, missing_out
                )
                arms_summary.append(
                    {
                        "arm_id": arm_id,
                        "ad_ids": arm_ad_ids,
                        "delivery_ids": arm_dids,
                        "spend_usd": round(arm_spend, 2),
                        "qualifying_outcomes": qual,
                        "primary": prim.model_dump(),
                        "secondary": sec_m.model_dump(),
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                    }
                )
            ab_tests.append(
                {
                    "comparison_id": cid,
                    "reported_on": max(r["reported_on"] for r in rows),
                    "arms": arms_summary,
                }
            )

        # Peer evidence (case_id IS NULL scopes linked to campaign's peer ads)
        peer_evidence: list[dict[str, Any]] = []
        for aid, ad in sorted(campaign_ads.items()):
            if ad["ad_source"] != "peer":
                continue
            for p_sid, p_scope in self.peer_scopes_by_id.items():
                for d in self.deliveries_by_scope.get(p_sid, []):
                    if d["ad_id"] != aid or d["delivery_date"] > as_of:
                        continue
                    valid_ids.add(p_sid)
                    valid_ids.add(d["delivery_id"])
                    p_outs = self._latest_outcomes(d["delivery_id"], as_of, future_ids)
                    for o in p_outs:
                        valid_ids.add(o["report_id"])
                    p_secs = [
                        s
                        for s in self.secondary_by_delivery.get(d["delivery_id"], [])
                        if s["reported_on"] <= as_of
                    ]
                    for s in p_secs:
                        valid_ids.add(s["report_id"])
                    p_segs = [
                        seg
                        for seg in self.video_segs_by_delivery.get(d["delivery_id"], [])
                        if seg["reported_on"] <= as_of
                    ]
                    for seg in p_segs:
                        valid_ids.add(seg["segment_report_id"])
                    peer_evidence.append(
                        {
                            "ad": ad,
                            "scope": p_scope,
                            "delivery": d,
                            "outcomes": p_outs,
                            "secondary_reports": p_secs,
                            "video_segments": p_segs,
                        }
                    )

        # Aggregate eligible (ad_id, scope_id) metrics (pooling if >1 delivery per pair)
        eligible_pairs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            if d["scope_id"] in eligible_scopes:
                eligible_pairs[(d["ad_id"], d["scope_id"])].append(d)

        eligible_metrics: list[DecisionMetricItem] = []
        effective_caps: dict[tuple[str, str], float | None] = {}
        needs_prompt_unit_values = False
        prompt_unit_terms = _parse_prompt_unit_values(req.question)
        for (aid, sid), pair_dels in sorted(eligible_pairs.items()):
            total_spend = sum(float(d["spend_usd"]) for d in pair_dels)
            out_rows = []
            missing_out = False
            sec_rows = []
            for d in pair_dels:
                did = d["delivery_id"]
                outs = [
                    o
                    for o in outcomes_by_del.get(did, [])
                    if o["stage"] == "outcome" and o["event"] == req.success_event
                ]
                if not outs:
                    missing_out = True
                else:
                    out_rows.extend(outs)
                sec = secondary_by_del.get(did)
                if sec is not None:
                    sec_rows.append(sec)

            qual, prim, sec_m, needs_uv = self._compute_primary_and_secondary(
                req, total_spend, out_rows, sec_rows, missing_out
            )
            if needs_uv:
                needs_prompt_unit_values = True

            lim = active_limits.get((sid, aid))
            if req.objective == "net_value" and req.outcome_value_usd is None and qual is not None:
                contrib = _parse_finance_limit_contribution(lim.reason if lim else None)
                if contrib is not None and total_spend > 0:
                    res_price = float(lim.max_spend_usd) if (lim and lim.max_spend_usd is not None) else float(req.budget_usd)
                    proj_q = math.floor(res_price * (qual / total_spend))
                    nv = round(proj_q * (contrib - (req.incentive_cost_usd or 0.0)) - res_price, 2)
                    prim = PrimaryMetric(name="net_value", value=nv, unit="USD", status="projected")
                elif aid in prompt_unit_terms:
                    nv = round(qual * prompt_unit_terms[aid] - total_spend, 2)
                    prim = PrimaryMetric(name="net_value", value=nv, unit="USD", status="confirmed")

            eligible_metrics.append(
                DecisionMetricItem(
                    ad_variant_id=aid,
                    scope=ScopeRef(scope_id=sid),
                    spend_usd=round(total_spend, 2),
                    qualifying_outcomes=qual,
                    primary=prim,
                    secondary=sec_m,
                )
            )
            scope_cap = eligible_scopes[sid]["max_spend_usd"]
            eff_cap = scope_cap
            if lim is not None:
                if lim.remaining_capacity == 0:
                    eff_cap = 0.0
                elif lim.max_spend_usd is not None:
                    eff_cap = lim.max_spend_usd if eff_cap is None else min(eff_cap, lim.max_spend_usd)
            effective_caps[(aid, sid)] = eff_cap

        # Compute deterministic greedy baseline allocation
        baseline_allocs, baseline_unalloc = self._greedy_allocate(
            req, eligible_metrics, eligible_scopes, effective_caps, active_limits
        )

        # Build baseline evidence_refs covering case, eligible scopes, active limits, reports, and funded deliveries
        refs: list[EvidenceRef] = [
            EvidenceRef(
                source_id=req.case_id,
                detail=f"Budget ${req.budget_usd:g}, objective={req.objective}, secondary {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%, cutoff {as_of}.",
            )
        ]
        seen_ref_ids = {req.case_id}
        for sid, sc in sorted(eligible_scopes.items()):
            if sid not in seen_ref_ids:
                cap_str = f"${sc['max_spend_usd']:g}" if sc["max_spend_usd"] is not None else "uncapped"
                refs.append(EvidenceRef(source_id=sid, detail=f"Eligible scope in {sc['region']}, cap {cap_str}."))
                seen_ref_ids.add(sid)
        for (_, _), lim in sorted(active_limits.items()):
            if lim.limit_id not in seen_ref_ids:
                refs.append(EvidenceRef(source_id=lim.limit_id, detail=lim.reason))
                seen_ref_ids.add(lim.limit_id)
        for d in deliveries:
            if d["scope_id"] in eligible_scopes:
                for o in outcomes_by_del.get(d["delivery_id"], []):
                    if o["stage"] == "outcome" and o["report_id"] not in seen_ref_ids:
                        refs.append(
                            EvidenceRef(
                                source_id=o["report_id"],
                                detail=f"{d['ad_id']} outcome {o['event']}={o['count']} (reported {o['reported_on']}).",
                            )
                        )
                        seen_ref_ids.add(o["report_id"])
                sec = secondary_by_del.get(d["delivery_id"])
                if sec and sec["report_id"] not in seen_ref_ids:
                    refs.append(
                        EvidenceRef(
                            source_id=sec["report_id"],
                            detail=f"{d['ad_id']} {sec['metric']}={sec['numerator']}/{sec['denominator']} (reported {sec['reported_on']}).",
                        )
                    )
                    seen_ref_ids.add(sec["report_id"])

        return CaseEvidence(
            request=req,
            campaign_brief=self.briefs.get(req.campaign_id, ""),
            eligible_scopes=eligible_scopes,
            ineligible_scopes=ineligible_scopes,
            ads=campaign_ads,
            deliveries=deliveries,
            outcome_reports=outcome_reports_map,
            outcomes_by_delivery=outcomes_by_del,
            secondary_by_delivery=secondary_by_del,
            active_limits=active_limits,
            upcoming_limits=upcoming_limits,
            ab_tests=ab_tests,
            video_segments=video_segments,
            peer_evidence=peer_evidence,
            eligible_metrics=eligible_metrics,
            effective_caps=effective_caps,
            needs_prompt_unit_values=needs_prompt_unit_values,
            baseline_allocations=baseline_allocs,
            baseline_unallocated_usd=baseline_unalloc,
            baseline_evidence_refs=refs,
            valid_source_ids=valid_ids,
            future_source_ids=future_ids,
        )

    @staticmethod
    def _greedy_allocate(
        req: MarketingRequest,
        metrics: list[DecisionMetricItem],
        eligible_scopes: dict[str, dict[str, Any]],
        effective_caps: dict[tuple[str, str], float | None],
        active_limits: dict[tuple[str, str], AdLimitRecord] | None = None,
    ) -> tuple[list[AllocationItem], float]:
        if req.budget_usd <= 0:
            return [], float(req.budget_usd)

        q_low = req.question.lower()
        has_indivisible = any(is_indivisible_limit(l) for l in (active_limits or {}).values())
        at_most_one = any(
            k in q_low for k in ("book at most one", "use at most one", "full-budget alternatives")
        )

        if has_indivisible:
            indiv_candidates: list[tuple[float, float, DecisionMetricItem]] = []
            for dm in metrics:
                if dm.secondary.status != "confirmed" or dm.secondary.meets_limit is not True:
                    continue
                if dm.primary.status not in ("confirmed", "projected") or dm.primary.value is None:
                    continue
                sid = dm.scope.scope_id
                aid = dm.ad_variant_id
                lim = (active_limits or {}).get((sid, aid))
                if not is_indivisible_limit(lim) or lim is None or lim.max_spend_usd is None:
                    continue
                if lim.remaining_capacity == 0:
                    continue
                block_price = float(lim.max_spend_usd)
                scope_cap = eligible_scopes[sid]["max_spend_usd"]
                if block_price > float(req.budget_usd) + 1e-6:
                    continue
                if scope_cap is not None and block_price > float(scope_cap) + 1e-6:
                    continue
                if req.objective == "cost_per_outcome":
                    score = float(dm.primary.value)
                elif req.objective == "max_confirmed_outcomes":
                    if dm.qualifying_outcomes is not None and dm.spend_usd and dm.spend_usd > 0:
                        proj_q = math.floor(block_price * (dm.qualifying_outcomes / dm.spend_usd))
                        score = -float(proj_q)
                    else:
                        score = -float(dm.primary.value)
                else:
                    if float(dm.primary.value) <= 0:
                        continue
                    score = -float(dm.primary.value)
                indiv_candidates.append((score, block_price, dm))

            indiv_candidates.sort(key=lambda x: x[0])
            remaining_budget = float(req.budget_usd)
            scope_remaining: dict[str, float | None] = {
                sid: (float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else None)
                for sid, sc in eligible_scopes.items()
            }
            allocs: list[AllocationItem] = []
            for _, block_price, dm in indiv_candidates:
                sid = dm.scope.scope_id
                aid = dm.ad_variant_id
                s_rem = scope_remaining.get(sid)
                if block_price > remaining_budget + 1e-6:
                    continue
                if s_rem is not None and block_price > s_rem + 1e-6:
                    continue
                amt = int(round(block_price)) if abs(block_price - round(block_price)) < 1e-9 else round(block_price, 2)
                allocs.append(AllocationItem(ad_variant_id=aid, scope=ScopeRef(scope_id=sid), allocation_usd=amt))
                remaining_budget = round(remaining_budget - block_price, 4)
                if s_rem is not None:
                    scope_remaining[sid] = round(s_rem - block_price, 4)
                if at_most_one:
                    break
            unalloc = round(max(0.0, remaining_budget), 4)
            if abs(unalloc - round(unalloc)) < 1e-9:
                unalloc = int(round(unalloc))
            return allocs, unalloc

        if req.objective == "net_value" and at_most_one:
            best_dm: DecisionMetricItem | None = None
            best_val = 0.0
            for dm in metrics:
                if dm.secondary.status != "confirmed" or dm.secondary.meets_limit is not True:
                    continue
                if dm.primary.status not in ("confirmed", "projected") or dm.primary.value is None:
                    continue
                val = float(dm.primary.value)
                cap = effective_caps.get((dm.ad_variant_id, dm.scope.scope_id))
                if cap is not None and float(req.budget_usd) > float(cap) + 1e-6:
                    continue
                if val > best_val:
                    best_val = val
                    best_dm = dm
            if best_dm is None:
                unalloc_full = int(round(req.budget_usd)) if float(req.budget_usd).is_integer() else req.budget_usd
                return [], unalloc_full
            amt = int(round(req.budget_usd)) if float(req.budget_usd).is_integer() else req.budget_usd
            return [AllocationItem(ad_variant_id=best_dm.ad_variant_id, scope=ScopeRef(scope_id=best_dm.scope.scope_id), allocation_usd=amt)], 0

        candidates: list[tuple[float, DecisionMetricItem]] = []
        for dm in metrics:
            if dm.secondary.status != "confirmed" or dm.secondary.meets_limit is not True:
                continue
            if dm.primary.status not in ("confirmed", "projected") or dm.primary.value is None:
                continue
            cap = effective_caps.get((dm.ad_variant_id, dm.scope.scope_id))
            if cap is not None and cap <= 0:
                continue
            if req.objective == "cost_per_outcome":
                score = float(dm.primary.value)  # lower is better
            elif req.objective == "max_confirmed_outcomes":
                score = -float(dm.primary.value)  # higher is better
            else:  # net_value: rank by net contribution per ad dollar
                if float(dm.primary.value) <= 0 or not dm.spend_usd:
                    continue
                score = -(float(dm.primary.value) / float(dm.spend_usd))
            candidates.append((score, dm))

        candidates.sort(key=lambda x: x[0])

        remaining_budget = float(req.budget_usd)
        scope_remaining: dict[str, float | None] = {
            sid: (float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else None)
            for sid, sc in eligible_scopes.items()
        }
        allocs: list[AllocationItem] = []

        for _, dm in candidates:
            if remaining_budget <= 1e-9:
                break
            sid = dm.scope.scope_id
            aid = dm.ad_variant_id
            s_rem = scope_remaining.get(sid)
            ad_cap = effective_caps.get((aid, sid))

            room = remaining_budget
            if s_rem is not None:
                room = min(room, s_rem)
            if ad_cap is not None:
                room = min(room, ad_cap)
            if room <= 1e-9:
                continue

            amt = int(round(room)) if abs(room - round(room)) < 1e-9 else round(room, 2)
            allocs.append(AllocationItem(ad_variant_id=aid, scope=ScopeRef(scope_id=sid), allocation_usd=amt))
            remaining_budget = round(remaining_budget - room, 4)
            if s_rem is not None:
                scope_remaining[sid] = round(s_rem - room, 4)

        unalloc = round(max(0.0, remaining_budget), 4)
        if abs(unalloc - round(unalloc)) < 1e-9:
            unalloc = int(round(unalloc))
        return allocs, unalloc
