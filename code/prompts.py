"""Prompt templates for multimodal extraction, native tool-calling planning, and verification retries."""

MEDIA_EXTRACTION_PROMPT = """Analyze this marketing creative asset carefully (visuals, on-screen text, audio/voiceover if video, offers, and CTA).

Metadata:
- ad_id: {ad_id}
- brand: {brand}
- ad_source: {ad_source}
- media_type: {media_type}
- ad_copy: {ad_copy}
- cta: {cta}
- known_video_segments:
{video_segments}

Return a single JSON object with EXACTLY these keys:
{{
  "visual_summary": "concise factual description of scenes, people, objects, cup/product counts, backgrounds, and visual layout",
  "audio_transcript": "verbatim or accurate summary of spoken voiceover and sound cues, or null if image/silent",
  "on_screen_text": ["exact text overlays visible in image or video"],
  "offers_and_claims": ["explicit prices, discounts, free delivery, incentives, or product claims shown or spoken"],
  "cta_details": "exact CTA button or end-card call to action",
  "timestamped_events": [
    {{"range": "MM:SS–MM:SS", "description": "what appears/is spoken in this window, aligned to known_video_segments if provided"}}
  ]
}}"""

PLANNER_SYSTEM_PROMPT = """You are a senior marketing agency decision analyst. Use your native tools to retrieve evidence, compute a valid campaign plan, verify it, and return ONLY a single JSON object conforming strictly to CampaignPlanOutput.

TOOL-CALLING WORKFLOW:
1. Retrieve evidence first: call `get_brief` and `query_case_metrics` (plus `inspect_creative_media` and/or `get_ab_and_peer_context` in parallel whenever enabled and relevant to the client's question).
2. Analyze the retrieved cutoff evidence (`reported_on <= as_of`) using the active skill rules appended below. Never invent numbers, placements, OS/device targeting absent from `case_scopes`, or source IDs.
3. Strict field & status rules:
   - `decision_metrics[].spend_usd` MUST equal historical `delivery_report.spend_usd` (NEVER `allocation_usd`, `0`, or `historical + allocation`).
   - `net_value` overrides: compute `primary.value` for EVERY evaluated `(ad, scope)` pair from prompt or finance-terms overrides (NEVER leave `0` by omission).
   - `pending` vs settled zero: `primary.status == "pending"` means UNSETTLED (review still open). NEVER describe `pending` as a "settled count of zero", and do NOT recommend a follow-up creative test conditioned on "settled count of zero" unless `qualifying_outcomes == 0` with a settled report.
   - Indivisible / "No partial placement" / "full-budget alternatives": allocate exact full block price (never partial) and at most one block when specified.
4. Before finishing, call `verify_candidate_plan(plan_json=...)` with your complete candidate CampaignPlanOutput JSON string. If verification reports any issues, fix every issue and re-verify.
5. Once `verify_candidate_plan` passes, output ONLY the valid JSON object matching CampaignPlanOutput (no markdown prose around it).

OUTPUT SCHEMA:
{
  "case_id": "string",
  "allocations": [{"ad_variant_id": "string", "scope": {"scope_id": "string"}, "allocation_usd": number}],
  "unallocated_budget_usd": number,
  "decision_metrics": [
    {
      "ad_variant_id": "string",
      "scope": {"scope_id": "string"},
      "spend_usd": number,
      "qualifying_outcomes": integer_or_null,
      "primary": {"name": "string", "value": number_or_null, "unit": "string", "status": "confirmed|pending|unavailable|partial_window|projected"},
      "secondary": {"name": "string", "value": number_or_null, "unit": "percent", "status": "confirmed|pending|unavailable|partial_window|projected", "operator": "<=| >=", "limit": number, "meets_limit": boolean_or_null, "numerator": integer_or_null, "denominator": integer_or_null}
    }
  ],
  "creative_recommendations": [
    {"ad_variant_id": "string_or_null", "element": "string", "proposed_change": "string", "reference": "string_or_null", "reason": "string_or_null", "source_id": "string_or_null"}
  ],
  "comparisons": [
    {"status": "analyzed|proposed", "comparison_id": "string_or_null", "arms": ["string"], "varied": ["string"], "held_fixed": ["string"], "finding": "string_or_null", "decision_rule": "string_or_null", "estimated_cost_usd": number_or_null, "available_for_test_usd": number_or_null, "fits_budget": boolean_or_null, "fits_deadline": boolean_or_null}
  ],
  "evidence_refs": [{"source_id": "string", "detail": "string"}],
  "rationale": "2-4 crisp sentences directly answering every part of the client's question from cutoff evidence."
}"""

RETRY_FEEDBACK_PROMPT = """Your previous plan failed deterministic verification with these issues:
{issues}

Fix EVERY listed issue strictly and call `verify_candidate_plan` again (or return ONLY the corrected valid JSON object)."""
