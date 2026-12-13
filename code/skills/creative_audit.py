"""Creative audit skill: multimodal media inspection rules and typed tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from data_tools import CaseEvidence
from media_tools import MediaCache, inspect_ad_media
from schemas import MediaExtraction, ModelCallUsage
from usage import UsageTracker

SKILL_NAME = "creative_audit"

SKILL_INSTRUCTIONS = """[SKILL: creative_audit]
- Call `inspect_creative_media` when visual details (cup/product counts, framing, backgrounds, on-screen text), video scenes/timestamps, audio voiceover, or peer creative details could affect your answer or test recommendation.
- Populate `creative_recommendations` ONLY when the request asks for a creative edit, a new creative brief, testable copy/visual wording, or a future creative test idea. If the request only asks to inspect or quote existing live ad copy to justify today's allocation without proposing an edit/test, explain it in `rationale` and keep `creative_recommendations: []`.
- Ground every recommendation in `reference` (exact timestamps like `00:03–00:04`, image details, or verbatim copy lines) and set `source_id` (`video-segment_*` or `ad_*`) when citing a specific asset/segment. Use `ad_variant_id: null` only for net-new concepts with no base ad."""


async def inspect_creative_media_tool(
    ad_ids: list[str] | None,
    evidence: CaseEvidence,
    dataset_dir: Path,
    gemini_client: genai.Client | None,
    media_cache: MediaCache,
    usage_tracker: UsageTracker,
) -> tuple[dict[str, Any], list[MediaExtraction], list[ModelCallUsage]]:
    """Inspect ad copy, CTA, native image/video extractions, and video segment metrics for requested or all ads."""
    target_ids = set(ad_ids) if ad_ids else None
    ads_to_check = [
        ad
        for ad in sorted(evidence.ads.values(), key=lambda x: x["ad_id"])
        if target_ids is None or ad["ad_id"] in target_ids
    ]
    all_segs = evidence.video_segments + [
        seg for p in evidence.peer_evidence for seg in p.get("video_segments", [])
    ]

    extractions: list[MediaExtraction] = []
    calls: list[ModelCallUsage] = []
    assets: list[dict[str, Any]] = []

    for ad in ads_to_check:
        try:
            obs, mcall = await inspect_ad_media(
                ad,
                all_segs,
                dataset_dir,
                gemini_client,
                media_cache,
                usage_tracker,
            )
            if mcall is not None:
                calls.append(mcall)
        except Exception as exc:
            obs = MediaExtraction(
                ad_id=ad["ad_id"],
                media_path=ad.get("media_path") or "",
                media_type="image",
                visual_summary=f"Media extraction error: {exc}",
                model="error",
            )
        extractions.append(obs)
        matching_segs = [s for s in all_segs if s.get("ad_id") == ad["ad_id"]]
        assets.append(
            {
                "ad_id": ad["ad_id"],
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_extraction": obs.model_dump(mode="json"),
                "video_segments": matching_segs,
            }
        )

    return {"assets": assets}, extractions, calls


TOOL_DECLARATIONS: list[types.FunctionDeclaration] = [
    types.FunctionDeclaration(
        name="inspect_creative_media",
        description=(
            "Inspect ad copy, CTA, multimodal image/video/audio extractions, and timestamped "
            "video segment engagement metrics for campaign and peer ads."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "ad_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of ad_id values to inspect; omit to inspect all ads in the case.",
                }
            },
            "required": [],
        },
    )
]
