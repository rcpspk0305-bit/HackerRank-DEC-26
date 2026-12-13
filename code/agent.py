"""Native tool-calling marketing planning agent across Gemini Free Tier + OpenRouter (:free) pools with closed-loop verifier."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types

from data_tools import CaseEvidence, DatasetStore
from decision_gate import run_decision_gate
from media_tools import MediaCache
from openrouter_tools import (
    GEMINI_FREE_ESCALATION_MODELS,
    GEMINI_FREE_PRIMARY_MODELS,
    OPENROUTER_FREE_ESCALATION_MODELS,
    OPENROUTER_FREE_PRIMARY_MODELS,
    declarations_to_openai_tools,
    gemini_supports_thinking,
    openrouter_chat_completion,
)
from prompts import PLANNER_SYSTEM_PROMPT, RETRY_FEEDBACK_PROMPT
from retry_utils import (
    MAX_HTTP_RETRIES,
    MODEL_COOLDOWN,
    MODEL_RATE_LIMITER,
    is_non_retryable_quota_error,
    with_backoff_retries,
)
from schemas import (
    CampaignPlanOutput,
    CaseTrace,
    DecisionGateResult,
    DecisionMetricItem,
    MarketingRequest,
    MediaExtraction,
    ModelCallUsage,
    PrimaryMetric,
    ToolCallRecord,
    VerifierIssue,
    VerifierResult,
)
from skills import build_skill_instructions, build_tool_declarations, normalize_active_skills
from skills.budget_allocation import (
    get_brief_tool,
    query_case_metrics_tool,
    strip_json_fences,
    verify_candidate_plan_tool,
)
from skills.creative_audit import inspect_creative_media_tool
from skills.experiment_design import get_ab_and_peer_context_tool
from usage import UsageTracker
from verifier import verify_plan

PRIMARY_MODEL = "gemini-3.5-flash-lite"
ESCALATION_MODEL = "gemini-3.8-flash"
MAX_AGENT_TURNS = 8
MAX_VERIFY_RETRIES = 2


_THINKING_LEVELS = {
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}


def _build_agent_config(
    system_instruction: str,
    tool_declarations: list[types.FunctionDeclaration],
    thinking_level: str = "medium",
    model: str = PRIMARY_MODEL,
) -> types.GenerateContentConfig:
    """Build compliant tool-calling config (omitting unsupported sampling overrides and skipping thinking on Gemma)."""
    kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "tools": [types.Tool(function_declarations=tool_declarations)],
    }
    if gemini_supports_thinking(model):
        level = _THINKING_LEVELS.get(thinking_level, types.ThinkingLevel.MEDIUM)
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    return types.GenerateContentConfig(**kwargs)


def _build_task_prompt(
    req: MarketingRequest,
    gate: DecisionGateResult,
    prior_issues: list[VerifierIssue] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of.isoformat(),
        "decision_deadline": req.decision_deadline.isoformat(),
        "budget_usd": req.budget_usd,
        "objective": req.objective,
        "success_event": req.success_event,
        "outcome_value_usd": req.outcome_value_usd,
        "incentive_cost_usd": req.incentive_cost_usd,
        "secondary_metric": req.secondary_metric,
        "secondary_operator": req.secondary_operator,
        "secondary_limit_pct": req.secondary_limit_pct,
        "question": req.question,
        "system1_routing": {
            "provider": gate.provider,
            "active_skills": gate.active_skills,
            "action_choice": gate.action_choice,
            "action_p": gate.action_confidence,
            "holdback_p": gate.holdback_p,
            "creative_relevant_p": gate.creative_relevant_p,
            "experiment_relevant_p": gate.experiment_relevant_p,
            "ab_isolated_p": gate.ab_isolated_p,
            "peer_comparable_p": gate.peer_comparable_p,
        },
    }
    text = (
        "Solve this client marketing request by calling your tools to retrieve the brief, "
        "cutoff metrics, creative assets, and A/B/peer context as needed, then verify your "
        "candidate JSON with `verify_candidate_plan` before answering.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    if prior_issues:
        err_lines = "\n".join(f"- [{i.code}] {i.message}" for i in prior_issues)
        text += "\n\n" + RETRY_FEEDBACK_PROMPT.format(issues=err_lines)
    return text


def _call_model_sync(
    client: genai.Client,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> tuple[Any, int, int, int, int, float]:
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    usage = resp.usage_metadata
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    return resp, in_tok, cached_tok, out_tok, think_tok, lat_ms


async def _dispatch_tool_call(
    name: str,
    args: dict[str, Any],
    req: MarketingRequest,
    evidence: CaseEvidence,
    dataset_dir: Path,
    gemini_client: genai.Client | None,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
    media_obs: list[MediaExtraction],
    model_calls: list[ModelCallUsage],
    verifier_history: list[VerifierResult],
) -> tuple[dict[str, Any], ToolCallRecord, CampaignPlanOutput | None, VerifierResult | None]:
    t0 = time.perf_counter()
    verified_plan: CampaignPlanOutput | None = None
    vres: VerifierResult | None = None
    ok = True
    summary = ""

    if name == "get_brief":
        result = get_brief_tool(req, evidence)
        summary = f"brief={len(evidence.campaign_brief)} chars"
    elif name == "query_case_metrics":
        result = query_case_metrics_tool(req, evidence)
        summary = (
            f"scopes={len(evidence.eligible_scopes)}/{len(evidence.ineligible_scopes)}, "
            f"metrics={len(evidence.eligible_metrics)}, limits={len(evidence.active_limits)}"
        )
    elif name == "inspect_creative_media":
        raw_ids = args.get("ad_ids")
        ad_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        result, exts, mcalls = await inspect_creative_media_tool(
            ad_ids, evidence, dataset_dir, gemini_client, media_cache, usage_tracker
        )
        seen_ids = {m.ad_id for m in media_obs}
        for ext in exts:
            if ext.ad_id not in seen_ids:
                media_obs.append(ext)
                seen_ids.add(ext.ad_id)
        model_calls.extend(mcalls)
        summary = f"assets={len(result.get('assets', []))}, media_calls={len(mcalls)}"
    elif name == "get_ab_and_peer_context":
        result = get_ab_and_peer_context_tool(evidence)
        summary = (
            f"ab={len(evidence.ab_tests)}, peer={len(evidence.peer_evidence)}, "
            f"segs={len(evidence.video_segments)}"
        )
    elif name == "verify_candidate_plan":
        raw_plan = args.get("plan_json", "")
        result, verified_plan, vres = verify_candidate_plan_tool(raw_plan, req, evidence)
        verifier_history.append(vres)
        ok = vres.passed
        summary = "passed" if vres.passed else f"failed ({len(result.get('issues', []))} issues)"
    else:
        ok = False
        result = {"error": f"Unknown tool: {name}"}
        summary = f"unknown tool {name}"

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    safe_args = {
        k: (f"<{len(str(v))} chars>" if k == "plan_json" else v)
        for k, v in (args or {}).items()
    }
    rec = ToolCallRecord(name=name, args=safe_args, ok=ok, summary=summary, latency_ms=lat_ms)
    return result, rec, verified_plan, vres


async def _run_tool_agent(
    client: genai.Client,
    model: str,
    system_instruction: str,
    tool_declarations: list[types.FunctionDeclaration],
    req: MarketingRequest,
    evidence: CaseEvidence,
    gate: DecisionGateResult,
    dataset_dir: Path,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
    purpose_prefix: str,
    thinking_level: str = "medium",
    prior_issues: list[VerifierIssue] | None = None,
) -> tuple[
    CampaignPlanOutput | None,
    list[ToolCallRecord],
    list[MediaExtraction],
    list[ModelCallUsage],
    list[VerifierResult],
    int,
    bool,
]:
    config = _build_agent_config(system_instruction, tool_declarations, thinking_level=thinking_level, model=model)
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=_build_task_prompt(req, gate, prior_issues=prior_issues))],
        )
    ]

    tool_records: list[ToolCallRecord] = []
    media_obs: list[MediaExtraction] = []
    model_calls: list[ModelCallUsage] = []
    verifier_history: list[VerifierResult] = []
    verified_plan: CampaignPlanOutput | None = None
    retries = 0

    for turn in range(MAX_AGENT_TURNS + MAX_VERIFY_RETRIES):
        resp = None
        last_err: Exception | None = None
        try:
            async def _paced_gemini_call():
                await MODEL_RATE_LIMITER.acquire(model)
                return await asyncio.to_thread(_call_model_sync, client, model, contents, config)

            resp, in_tok, cached_tok, out_tok, think_tok, lat_ms = await with_backoff_retries(
                _paced_gemini_call,
                max_retries=MAX_HTTP_RETRIES,
            )
            model_calls.append(
                usage_tracker.record(
                    ModelCallUsage(
                        provider="Google GenAI (Free Tier)",
                        model=model,
                        purpose=f"{purpose_prefix}:t{turn}",
                        input_tokens=in_tok,
                        cached_input_tokens=cached_tok,
                        output_tokens=out_tok,
                        thinking_tokens=think_tok,
                        thinking_level=thinking_level if gemini_supports_thinking(model) else None,
                        latency_ms=lat_ms,
                    )
                )
            )
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            if is_non_retryable_quota_error(msg) or "404" in msg:
                MODEL_COOLDOWN.mark_exhausted(model)
            else:
                MODEL_COOLDOWN.mark_cooldown(model, 90.0)

        if resp is None:
            model_calls.append(
                ModelCallUsage(provider="Google GenAI (Free Tier)", model=model, purpose=f"{purpose_prefix}:error")
            )
            verifier_history.append(
                VerifierResult(
                    passed=False,
                    issues=[VerifierIssue(code="API_ERROR", severity="error", message=str(last_err))],
                )
            )
            return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries, True

        candidates = getattr(resp, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            contents.append(candidates[0].content)

        fcalls = getattr(resp, "function_calls", None) or []
        if fcalls:
            response_parts: list[types.Part] = []
            turn_verified_plan: CampaignPlanOutput | None = None
            only_verify_calls = all((fc.name == "verify_candidate_plan") for fc in fcalls)
            verify_failed = False

            for fc in fcalls:
                fc_name = str(fc.name or "")
                fc_args = dict(fc.args) if fc.args else {}
                tool_res, rec, cand_plan, vres = await _dispatch_tool_call(
                    name=fc_name,
                    args=fc_args,
                    req=req,
                    evidence=evidence,
                    dataset_dir=dataset_dir,
                    gemini_client=client,
                    media_cache=media_cache,
                    usage_tracker=usage_tracker,
                    media_obs=media_obs,
                    model_calls=model_calls,
                    verifier_history=verifier_history,
                )
                tool_records.append(rec)
                if cand_plan is not None:
                    verified_plan = cand_plan
                    turn_verified_plan = cand_plan
                if vres is not None and not vres.passed:
                    verify_failed = True
                response_parts.append(
                    types.Part.from_function_response(name=fc_name, response=tool_res)
                )

            if only_verify_calls and turn_verified_plan is not None and not verify_failed:
                return turn_verified_plan, tool_records, media_obs, model_calls, verifier_history, retries, False

            if verify_failed:
                retries += 1
                if retries > MAX_VERIFY_RETRIES:
                    return verified_plan, tool_records, media_obs, model_calls, verifier_history, MAX_VERIFY_RETRIES, False

            contents.append(types.Content(role="user", parts=response_parts))
            continue

        raw_text = strip_json_fences(getattr(resp, "text", None) or "{}")
        try:
            parsed = json.loads(raw_text)
            plan = CampaignPlanOutput.model_validate(parsed)
        except Exception as exc:
            vres = VerifierResult(
                passed=False,
                issues=[VerifierIssue(code="SCHEMA_VALIDATION", severity="error", message=str(exc))],
            )
            verifier_history.append(vres)
            if verified_plan is not None:
                return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries, False
            if retries < MAX_VERIFY_RETRIES:
                retries += 1
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=RETRY_FEEDBACK_PROMPT.format(issues=f"- [SCHEMA_VALIDATION] {exc}")
                            )
                        ],
                    )
                )
                continue
            return None, tool_records, media_obs, model_calls, verifier_history, retries, False

        vres = verify_plan(plan, req, evidence)
        verifier_history.append(vres)
        if vres.passed:
            return plan, tool_records, media_obs, model_calls, verifier_history, retries, False
        if verified_plan is not None:
            return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries, False
        if retries < MAX_VERIFY_RETRIES:
            retries += 1
            err_lines = "\n".join(f"- [{i.code}] {i.message}" for i in vres.issues)
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=RETRY_FEEDBACK_PROMPT.format(issues=err_lines))],
                )
            )
            continue
        return None, tool_records, media_obs, model_calls, verifier_history, retries, False

    return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries, False


async def _run_gemini_pool_agent(
    client: genai.Client,
    candidate_models: list[str],
    system_instruction: str,
    tool_declarations: list[types.FunctionDeclaration],
    req: MarketingRequest,
    evidence: CaseEvidence,
    gate: DecisionGateResult,
    dataset_dir: Path,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
    purpose_prefix: str,
    thinking_level: str = "medium",
    prior_issues: list[VerifierIssue] | None = None,
) -> tuple[
    CampaignPlanOutput | None,
    list[ToolCallRecord],
    list[MediaExtraction],
    list[ModelCallUsage],
    list[VerifierResult],
    int,
]:
    all_tools: list[ToolCallRecord] = []
    all_media: list[MediaExtraction] = []
    all_calls: list[ModelCallUsage] = []
    all_vhist: list[VerifierResult] = []
    total_retries = 0

    for cand in MODEL_COOLDOWN.filter_available(candidate_models):
        plan, t_rec, m_obs, m_calls, v_hist, n_ret, api_failed = await _run_tool_agent(
            client=client,
            model=cand,
            system_instruction=system_instruction,
            tool_declarations=tool_declarations,
            req=req,
            evidence=evidence,
            gate=gate,
            dataset_dir=dataset_dir,
            media_cache=media_cache,
            usage_tracker=usage_tracker,
            purpose_prefix=f"{purpose_prefix}:{cand}",
            thinking_level=thinking_level,
            prior_issues=prior_issues,
        )
        all_tools.extend(t_rec)
        seen_m = {m.ad_id for m in all_media}
        for m in m_obs:
            if m.ad_id not in seen_m:
                all_media.append(m)
                seen_m.add(m.ad_id)
        all_calls.extend(m_calls)
        all_vhist.extend(v_hist)
        total_retries += n_ret
        if plan is not None or not api_failed:
            return plan, all_tools, all_media, all_calls, all_vhist, total_retries

    return None, all_tools, all_media, all_calls, all_vhist, total_retries


async def _run_openrouter_tool_agent(
    http_client: httpx.AsyncClient,
    openrouter_key: str,
    candidate_models: list[str],
    system_instruction: str,
    tool_declarations: list[types.FunctionDeclaration],
    req: MarketingRequest,
    evidence: CaseEvidence,
    gate: DecisionGateResult,
    dataset_dir: Path,
    gemini_client: genai.Client | None,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
    purpose_prefix: str,
    thinking_level: str = "medium",
    prior_issues: list[VerifierIssue] | None = None,
) -> tuple[
    CampaignPlanOutput | None,
    list[ToolCallRecord],
    list[MediaExtraction],
    list[ModelCallUsage],
    list[VerifierResult],
    int,
]:
    or_tools = declarations_to_openai_tools(tool_declarations)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": _build_task_prompt(req, gate, prior_issues=prior_issues)},
    ]

    tool_records: list[ToolCallRecord] = []
    media_obs: list[MediaExtraction] = []
    model_calls: list[ModelCallUsage] = []
    verifier_history: list[VerifierResult] = []
    verified_plan: CampaignPlanOutput | None = None
    retries = 0

    for turn in range(MAX_AGENT_TURNS + MAX_VERIFY_RETRIES):
        try:
            msg, served_model, in_tok, cached_tok, out_tok, think_tok, lat_ms = await openrouter_chat_completion(
                http_client=http_client,
                api_key=openrouter_key,
                messages=messages,
                candidate_models=candidate_models,
                tools=or_tools,
                reasoning_effort=thinking_level,
            )
            model_calls.append(
                usage_tracker.record(
                    ModelCallUsage(
                        provider="OpenRouter (Free)",
                        model=served_model,
                        purpose=f"{purpose_prefix}:t{turn}",
                        input_tokens=in_tok,
                        cached_input_tokens=cached_tok,
                        output_tokens=out_tok,
                        thinking_tokens=think_tok,
                        thinking_level=thinking_level,
                        latency_ms=lat_ms,
                    )
                )
            )
        except Exception as exc:
            model_calls.append(
                ModelCallUsage(
                    provider="OpenRouter (Free)",
                    model=candidate_models[0] if candidate_models else "openrouter/free",
                    purpose=f"{purpose_prefix}:error",
                )
            )
            verifier_history.append(
                VerifierResult(
                    passed=False,
                    issues=[VerifierIssue(code="API_ERROR", severity="error", message=str(exc))],
                )
            )
            return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries

        tcalls = msg.get("tool_calls") or []
        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
        }
        if tcalls:
            assistant_entry["tool_calls"] = tcalls
        for extra_k in ("reasoning", "reasoning_details"):
            if msg.get(extra_k) is not None:
                assistant_entry[extra_k] = msg[extra_k]
        messages.append(assistant_entry)

        if tcalls:
            turn_verified_plan: CampaignPlanOutput | None = None
            only_verify_calls = all(
                ((tc.get("function") or {}).get("name") == "verify_candidate_plan") for tc in tcalls
            )
            verify_failed = False

            for idx, tc in enumerate(tcalls):
                fn = tc.get("function") or {}
                fc_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        fc_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        fc_args = {"plan_json": raw_args} if fc_name == "verify_candidate_plan" else {}
                elif isinstance(raw_args, dict):
                    fc_args = raw_args
                else:
                    fc_args = {}

                tool_res, rec, cand_plan, vres = await _dispatch_tool_call(
                    name=fc_name,
                    args=fc_args,
                    req=req,
                    evidence=evidence,
                    dataset_dir=dataset_dir,
                    gemini_client=gemini_client,
                    media_cache=media_cache,
                    usage_tracker=usage_tracker,
                    media_obs=media_obs,
                    model_calls=model_calls,
                    verifier_history=verifier_history,
                )
                tool_records.append(rec)
                if cand_plan is not None:
                    verified_plan = cand_plan
                    turn_verified_plan = cand_plan
                if vres is not None and not vres.passed:
                    verify_failed = True

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn}_{idx}"),
                        "name": fc_name,
                        "content": json.dumps(tool_res, ensure_ascii=False),
                    }
                )

            if only_verify_calls and turn_verified_plan is not None and not verify_failed:
                return turn_verified_plan, tool_records, media_obs, model_calls, verifier_history, retries

            if verify_failed:
                retries += 1
                if retries > MAX_VERIFY_RETRIES:
                    return verified_plan, tool_records, media_obs, model_calls, verifier_history, MAX_VERIFY_RETRIES
            continue

        raw_text = strip_json_fences(str(msg.get("content") or "{}"))
        try:
            parsed = json.loads(raw_text)
            plan = CampaignPlanOutput.model_validate(parsed)
        except Exception as exc:
            vres = VerifierResult(
                passed=False,
                issues=[VerifierIssue(code="SCHEMA_VALIDATION", severity="error", message=str(exc))],
            )
            verifier_history.append(vres)
            if verified_plan is not None:
                return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries
            if retries < MAX_VERIFY_RETRIES:
                retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": RETRY_FEEDBACK_PROMPT.format(issues=f"- [SCHEMA_VALIDATION] {exc}"),
                    }
                )
                continue
            return None, tool_records, media_obs, model_calls, verifier_history, retries

        vres = verify_plan(plan, req, evidence)
        verifier_history.append(vres)
        if vres.passed:
            return plan, tool_records, media_obs, model_calls, verifier_history, retries
        if verified_plan is not None:
            return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries
        if retries < MAX_VERIFY_RETRIES:
            retries += 1
            err_lines = "\n".join(f"- [{i.code}] {i.message}" for i in vres.issues)
            messages.append({"role": "user", "content": RETRY_FEEDBACK_PROMPT.format(issues=err_lines)})
            continue
        return None, tool_records, media_obs, model_calls, verifier_history, retries

    return verified_plan, tool_records, media_obs, model_calls, verifier_history, retries


def hydrate_decision_metrics(
    plan: CampaignPlanOutput,
    req: MarketingRequest,
    evidence: CaseEvidence,
) -> CampaignPlanOutput:
    """Deterministically hydrate historical spend_usd, qualifying_outcomes, secondary, and computed primary metrics."""
    llm_by_pair = {(dm.ad_variant_id, dm.scope.scope_id): dm for dm in plan.decision_metrics}
    hydrated: list[DecisionMetricItem] = []
    for det_dm in evidence.eligible_metrics:
        pair = (det_dm.ad_variant_id, det_dm.scope.scope_id)
        llm_dm = llm_by_pair.get(pair)
        if det_dm.primary.value is not None or not (req.objective == "net_value" and evidence.needs_prompt_unit_values):
            primary = det_dm.primary
        elif llm_dm is not None:
            primary = PrimaryMetric(
                name="net_value",
                value=llm_dm.primary.value,
                unit=llm_dm.primary.unit or "USD",
                status=llm_dm.primary.status,
            )
        else:
            primary = det_dm.primary

        hydrated.append(
            DecisionMetricItem(
                ad_variant_id=det_dm.ad_variant_id,
                scope=det_dm.scope,
                spend_usd=det_dm.spend_usd,
                qualifying_outcomes=det_dm.qualifying_outcomes,
                primary=primary,
                secondary=det_dm.secondary,
            )
        )
    return plan.model_copy(update={"decision_metrics": hydrated})


def _build_deterministic_fallback_plan(
    req: MarketingRequest,
    evidence: CaseEvidence,
) -> CampaignPlanOutput:
    missing_override = evidence.needs_prompt_unit_values and any(
        dm.qualifying_outcomes is not None and dm.primary.value is None for dm in evidence.eligible_metrics
    )
    if missing_override:
        allocs = []
        unalloc: float | int = (
            int(req.budget_usd) if float(req.budget_usd).is_integer() else req.budget_usd
        )
        rationale = "Holding budget unallocated because unit value terms could not be verified."
    else:
        allocs = evidence.baseline_allocations
        unalloc = evidence.baseline_unallocated_usd
        if allocs:
            rationale = (
                f"Allocated ${sum(float(a.allocation_usd) for a in allocs):g} across eligible passing "
                f"placements under {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%, "
                f"leaving ${unalloc:g} unallocated."
            )
        else:
            rationale = (
                f"Left the full ${unalloc:g} budget unallocated because no eligible placement met "
                f"confirmed {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% with available cap."
            )
    return CampaignPlanOutput(
        case_id=req.case_id,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=evidence.eligible_metrics,
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=evidence.baseline_evidence_refs,
        rationale=rationale,
    )


async def solve_case(
    req: MarketingRequest,
    store: DatasetStore,
    gemini_client: genai.Client | None,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
    traces_dir: Path,
    http_client: httpx.AsyncClient | None = None,
    openrouter_api_key: str | None = None,
) -> tuple[CampaignPlanOutput, CaseTrace]:
    case_t0 = time.perf_counter()
    evidence = store.build_case_evidence(req)
    own_http = http_client is None
    shared_http = http_client or httpx.AsyncClient(timeout=60.0)

    try:
        gate_result, gate_call = await run_decision_gate(req, evidence, usage_tracker, http_client=shared_http)

        active_skills = normalize_active_skills(gate_result.active_skills)
        system_instruction = f"{PLANNER_SYSTEM_PROMPT}\n\n{build_skill_instructions(active_skills)}"
        tool_declarations = build_tool_declarations(active_skills)

        model_calls: list[ModelCallUsage] = []
        if gate_call is not None:
            model_calls.append(gate_call)

        tool_records: list[ToolCallRecord] = []
        media_obs: list[MediaExtraction] = []
        verifier_history: list[VerifierResult] = []
        retries = 0
        escalated_to_neon = False
        escalation_reasons: list[str] = []
        case_thinking_level: str | None = None
        best_plan: CampaignPlanOutput | None = None

        or_key = (
            openrouter_api_key if openrouter_api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        ).strip()

        def _merge_attempt(p_tools, p_media, p_calls, p_vhist, p_retries) -> None:
            nonlocal retries
            tool_records.extend(p_tools)
            seen_m = {m.ad_id for m in media_obs}
            for m in p_media:
                if m.ad_id not in seen_m:
                    media_obs.append(m)
                    seen_m.add(m.ad_id)
            model_calls.extend(p_calls)
            verifier_history.extend(p_vhist)
            retries += p_retries

        async def _run_across_free_pools(is_escalation: bool, label: str, prior: list[VerifierIssue] | None = None) -> CampaignPlanOutput | None:
            t_level = "high" if is_escalation else "medium"
            or_pool = OPENROUTER_FREE_ESCALATION_MODELS if is_escalation else OPENROUTER_FREE_PRIMARY_MODELS
            gem_pool = GEMINI_FREE_ESCALATION_MODELS if is_escalation else GEMINI_FREE_PRIMARY_MODELS

            # Interleave OpenRouter (:free) and Gemini Free Tier across case_ids to balance RPM & RPD quotas
            or_has_avail = bool(or_key) and any(MODEL_COOLDOWN.is_available(m) for m in or_pool)
            gem_has_avail = (gemini_client is not None) and any(MODEL_COOLDOWN.is_available(m) for m in gem_pool)
            prefer_or = or_has_avail and (not gem_has_avail or (sum(ord(ch) for ch in req.case_id) % 2 == 0))

            backends = ["openrouter", "gemini"] if prefer_or else ["gemini", "openrouter"]
            for backend in backends:
                if backend == "openrouter" and or_key:
                    p, t_rec, m_obs, m_calls, v_hist, n_ret = await _run_openrouter_tool_agent(
                        http_client=shared_http,
                        openrouter_key=or_key,
                        candidate_models=or_pool,
                        system_instruction=system_instruction,
                        tool_declarations=tool_declarations,
                        req=req,
                        evidence=evidence,
                        gate=gate_result,
                        dataset_dir=store.dataset_dir,
                        gemini_client=gemini_client,
                        media_cache=media_cache,
                        usage_tracker=usage_tracker,
                        purpose_prefix=f"agent:{req.case_id}:or_{label}",
                        thinking_level=t_level,
                        prior_issues=prior,
                    )
                    _merge_attempt(t_rec, m_obs, m_calls, v_hist, n_ret)
                    if p is not None:
                        return p
                    prior = verifier_history[-1].issues if verifier_history else prior
                elif backend == "gemini" and gemini_client is not None:
                    p, t_rec, m_obs, m_calls, v_hist, n_ret = await _run_gemini_pool_agent(
                        client=gemini_client,
                        candidate_models=gem_pool,
                        system_instruction=system_instruction,
                        tool_declarations=tool_declarations,
                        req=req,
                        evidence=evidence,
                        gate=gate_result,
                        dataset_dir=store.dataset_dir,
                        media_cache=media_cache,
                        usage_tracker=usage_tracker,
                        purpose_prefix=f"agent:{req.case_id}:gem_{label}",
                        thinking_level=t_level,
                        prior_issues=prior,
                    )
                    _merge_attempt(t_rec, m_obs, m_calls, v_hist, n_ret)
                    if p is not None:
                        return p
                    prior = verifier_history[-1].issues if verifier_history else prior
            return None

        if gemini_client is not None:
            use_high_think = (
                gate_result.borderline
                or ("creative_audit" in active_skills)
                or gate_result.creative_relevant_p >= 0.35
                or bool(evidence.video_segments)
                or evidence.needs_prompt_unit_values
            )
            t_level = "high" if use_high_think else "medium"
            case_thinking_level = t_level
            if gate_result.borderline:
                escalated_to_neon = True
                escalation_reasons.append(f"borderline_prism_p_{gate_result.action_confidence:.2f}")

            if sum(ord(ch) for ch in req.case_id) % 2 == 0:
                primary_pool = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it", "gemini-3.8-flash"]
            else:
                primary_pool = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-26b-a4b-it", "gemini-3.8-flash"]
            escalation_pool = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it"]

            best_plan, t_rec, m_obs, m_calls, v_hist, n_ret = await _run_gemini_pool_agent(
                client=gemini_client,
                candidate_models=primary_pool,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                req=req,
                evidence=evidence,
                gate=gate_result,
                dataset_dir=store.dataset_dir,
                media_cache=media_cache,
                usage_tracker=usage_tracker,
                purpose_prefix=f"agent:{req.case_id}:free_{t_level}",
                thinking_level=t_level,
            )
            _merge_attempt(t_rec, m_obs, m_calls, v_hist, n_ret)
            if best_plan is None:
                escalated_to_neon = True
                case_thinking_level = "high"
                escalation_reasons.append("verifier_failed_after_primary_retries")
                prior = verifier_history[-1].issues if verifier_history else None
                best_plan, t_rec, m_obs, m_calls, v_hist, n_ret = await _run_gemini_pool_agent(
                    client=gemini_client,
                    candidate_models=escalation_pool,
                    system_instruction=system_instruction,
                    tool_declarations=tool_declarations,
                    req=req,
                    evidence=evidence,
                    gate=gate_result,
                    dataset_dir=store.dataset_dir,
                    media_cache=media_cache,
                    usage_tracker=usage_tracker,
                    purpose_prefix=f"agent:{req.case_id}:free_esc",
                    thinking_level="high",
                    prior_issues=prior,
                )
                _merge_attempt(t_rec, m_obs, m_calls, v_hist, n_ret)

        if best_plan is None and or_key:
            prior = verifier_history[-1].issues if verifier_history else None
            best_plan = await _run_across_free_pools(is_escalation=True, label="or_fallback", prior=prior)

        if best_plan is not None:
            best_plan = hydrate_decision_metrics(best_plan, req, evidence)
            post_vres = verify_plan(best_plan, req, evidence)
            verifier_history.append(post_vres)
            if not post_vres.passed:
                best_plan = None

        used_deterministic_fallback = False
        if best_plan is None:
            used_deterministic_fallback = True
            best_plan = _build_deterministic_fallback_plan(req, evidence)
            verifier_history.append(verify_plan(best_plan, req, evidence))

        total_in = sum(c.input_tokens for c in model_calls)
        total_out = sum(c.output_tokens + c.thinking_tokens for c in model_calls)
        total_cost = sum(c.cost_usd for c in model_calls)
        total_lat_ms = round((time.perf_counter() - case_t0) * 1000.0, 2)

        trace = CaseTrace(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of.isoformat(),
            retrieved_source_ids=sorted(evidence.valid_source_ids),
            gate_result=gate_result,
            active_skills=active_skills,
            tool_calls=tool_records,
            media_observations=media_obs,
            verifier_history=verifier_history,
            retries=retries,
            thinking_level=case_thinking_level,
            escalated_to_neon=escalated_to_neon,
            escalation_reasons=escalation_reasons,
            model_calls=model_calls,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_latency_ms=total_lat_ms,
            total_cost_usd=total_cost,
            used_deterministic_fallback=used_deterministic_fallback,
            final_plan=best_plan.model_dump(mode="json"),
        )
        traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = traces_dir / f"{req.case_id}.json"
        trace_path.write_text(
            json.dumps(trace.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        return best_plan, trace
    finally:
        if own_http:
            await shared_http.aclose()
