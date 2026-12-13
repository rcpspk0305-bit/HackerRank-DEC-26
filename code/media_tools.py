"""Native multimodal creative inspection (raw .jpg/.mp4 + audio) with 88-file disk cache and carousel support."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from google import genai
from google.genai import types

from data_tools import format_ms_range
from openrouter_tools import (
    GEMINI_FREE_MEDIA_MODELS,
    extract_media_via_openrouter,
)
from prompts import MEDIA_EXTRACTION_PROMPT
from retry_utils import (
    MAX_HTTP_RETRIES,
    MODEL_COOLDOWN,
    MODEL_RATE_LIMITER,
    atomic_write_json,
    is_non_retryable_quota_error,
    with_backoff_retries,
)
from schemas import MediaExtraction, ModelCallUsage
from usage import UsageTracker

if TYPE_CHECKING:
    from data_tools import DatasetStore

MEDIA_MODEL = "gemini-3.8-flash"
_PREWARM_USAGE_KEY = "_prewarm_usage"


def discover_all_media_files(dataset_dir: Path) -> list[str]:
    """Return sorted relative POSIX paths ('media/<brand>/<file>') for all 88 files in dataset/media/."""
    media_root = Path(dataset_dir) / "media"
    if not media_root.exists():
        return []
    return sorted(f.relative_to(dataset_dir).as_posix() for f in media_root.rglob("*") if f.is_file())


class MediaCache:
    """Thread-safe JSON disk cache indexed by relative media file path (with backward-compatible ad_id lookup)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        self._by_path: dict[str, dict[str, Any]] = {}
        self._inflight: dict[str, asyncio.Lock] = {}
        self._inflight_guard = threading.Lock()
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except Exception:
                self._data = {}
        self._rebuild_path_index()

    def _rebuild_path_index(self) -> None:
        self._by_path = {}
        for k, v in self._data.items():
            if k == _PREWARM_USAGE_KEY or not isinstance(v, dict):
                continue
            mp = str(v.get("media_path") or "").strip()
            model = str(v.get("model") or "")
            if mp and "\n" not in mp and model not in ("unavailable", "error", "none"):
                self._by_path[mp] = v
            if k.startswith("media/") and "\n" not in k and model not in ("unavailable", "error", "none"):
                self._by_path[k] = v

    def _flush_locked(self) -> None:
        atomic_write_json(self.cache_path, self._data)

    def has_prewarm_usage(self, media_rel: str) -> bool:
        with self._lock:
            usage_map = self._data.get(_PREWARM_USAGE_KEY, {})
            return isinstance(usage_map, dict) and isinstance(usage_map.get(media_rel), dict)

    def get_by_path(self, media_rel: str) -> MediaExtraction | None:
        with self._lock:
            raw = self._by_path.get(media_rel)
        return MediaExtraction.model_validate(raw) if raw is not None else None

    def get(self, key: str) -> MediaExtraction | None:
        if key == _PREWARM_USAGE_KEY:
            return None
        with self._lock:
            raw = self._by_path.get(key) or self._data.get(key)
        return MediaExtraction.model_validate(raw) if isinstance(raw, dict) else None

    def put_file(
        self,
        media_rel: str,
        extraction: MediaExtraction,
        usage: ModelCallUsage | None = None,
    ) -> None:
        dumped = extraction.model_dump(mode="json")
        with self._lock:
            self._data[media_rel] = dumped
            self._by_path[media_rel] = dumped
            if extraction.ad_id and "\n" not in (extraction.media_path or ""):
                self._data.setdefault(extraction.ad_id, dumped)
            if usage is not None:
                usage_map = self._data.setdefault(_PREWARM_USAGE_KEY, {})
                if isinstance(usage_map, dict):
                    usage_map[media_rel] = usage.model_dump(mode="json")
            self._flush_locked()

    def put(self, extraction: MediaExtraction) -> None:
        mp = (extraction.media_path or "").strip()
        if mp and "\n" not in mp:
            self.put_file(mp, extraction)
            return
        with self._lock:
            self._data[extraction.ad_id] = extraction.model_dump(mode="json")
            self._flush_locked()

    def prewarm_usages(self) -> list[ModelCallUsage]:
        with self._lock:
            usage_map = self._data.get(_PREWARM_USAGE_KEY, {})
            if not isinstance(usage_map, dict):
                return []
            items = sorted(usage_map.items())
        return [ModelCallUsage.model_validate(v) for _, v in items if isinstance(v, dict)]

    def lock_for(self, key: str) -> asyncio.Lock:
        with self._inflight_guard:
            if key not in self._inflight:
                self._inflight[key] = asyncio.Lock()
            return self._inflight[key]


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "application/octet-stream"


def _build_media_config() -> types.GenerateContentConfig:
    """Build Gemini 4 compliant config (no temperature/top_p/top_k/cached_content)."""
    return types.GenerateContentConfig(response_mime_type="application/json")


def _extract_model_sync(
    client: genai.Client,
    model: str,
    media_bytes: bytes,
    mime_type: str,
    prompt_text: str,
) -> tuple[dict[str, Any], int, int, int, int, float]:
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=media_bytes, mime_type=mime_type),
            prompt_text,
        ],
        config=_build_media_config(),
    )
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    text = (resp.text or "{}").strip()
    parsed = json.loads(text)
    usage = resp.usage_metadata
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    return parsed, in_tok, cached_tok, out_tok, think_tok, lat_ms


def _extract_sync(
    client: genai.Client,
    media_bytes: bytes,
    mime_type: str,
    prompt_text: str,
) -> tuple[dict[str, Any], int, int, int, int, float]:
    return _extract_model_sync(client, MEDIA_MODEL, media_bytes, mime_type, prompt_text)


async def _extract_single_file(
    media_rel: str,
    ad: dict[str, Any],
    seg_lines: list[str],
    dataset_dir: Path,
    gemini_client: genai.Client | None,
    cache: MediaCache,
    usage_tracker: UsageTracker,
    openrouter_key: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> tuple[MediaExtraction, ModelCallUsage | None]:
    cached = cache.get_by_path(media_rel)
    if cached is not None:
        return cached, None

    async with cache.lock_for(media_rel):
        cached = cache.get_by_path(media_rel)
        if cached is not None:
            return cached, None

        openrouter_key = (openrouter_key or os.environ.get("OPENROUTER_API_KEY", "")).strip()
        media_file = dataset_dir / media_rel
        media_type = "video" if media_file.suffix.lower() == ".mp4" else "image"
        ad_id = str(ad.get("ad_id") or Path(media_rel).stem)
        if (gemini_client is None and not openrouter_key) or not media_file.exists():
            return (
                MediaExtraction(
                    ad_id=ad_id,
                    media_path=media_rel,
                    media_type=media_type,  # type: ignore[arg-type]
                    visual_summary="Media file unavailable or no multimodal client configured.",
                    cta_details=ad.get("cta"),
                    model="unavailable",
                ),
                None,
            )

        prompt = MEDIA_EXTRACTION_PROMPT.format(
            ad_id=ad_id,
            brand=ad.get("brand", ""),
            ad_source=ad.get("ad_source", ""),
            ad_copy=ad.get("ad_copy") or "",
            cta=ad.get("cta") or "",
            media_type=media_type,
            video_segments="\n".join(seg_lines) if seg_lines else "None",
        )
        media_bytes = media_file.read_bytes()
        mime_type = _mime_for_path(media_file)

        parsed: dict[str, Any] | None = None
        served_model = MEDIA_MODEL
        served_provider = "Google GenAI (Free Tier)"
        in_tok = cached_tok = out_tok = think_tok = 0
        lat_ms = 0.0
        last_err: Exception | None = None

        if gemini_client is not None:
            if not isinstance(gemini_client, genai.Client):
                # Unit-test stub client: route directly through _extract_sync
                parsed, in_tok, cached_tok, out_tok, think_tok, lat_ms = await with_backoff_retries(
                    lambda: asyncio.to_thread(_extract_sync, gemini_client, media_bytes, mime_type, prompt),
                    max_retries=MAX_HTTP_RETRIES,
                )
            else:
                paid_media_models = [MEDIA_MODEL, "gemini-3.5-flash-lite"] + [
                    m for m in GEMINI_FREE_MEDIA_MODELS if m not in (MEDIA_MODEL, "gemini-3.5-flash-lite")
                ]
                for cand_model in MODEL_COOLDOWN.filter_available(paid_media_models):
                    try:
                        async def _paced_media_call(m: str = cand_model):
                            await MODEL_RATE_LIMITER.acquire(m)
                            return await asyncio.to_thread(
                                _extract_model_sync, gemini_client, m, media_bytes, mime_type, prompt
                            )

                        parsed, in_tok, cached_tok, out_tok, think_tok, lat_ms = await with_backoff_retries(
                            _paced_media_call,
                            max_retries=MAX_HTTP_RETRIES,
                        )
                        served_model = cand_model
                        break
                    except Exception as exc:
                        last_err = exc
                        msg = str(exc)
                        if is_non_retryable_quota_error(msg) or "404" in msg:
                            MODEL_COOLDOWN.mark_exhausted(cand_model)
                        else:
                            MODEL_COOLDOWN.mark_cooldown(cand_model, 90.0)

        if parsed is None and openrouter_key:
            own_http = http_client is None
            or_http = http_client or httpx.AsyncClient(timeout=60.0)
            try:
                parsed, served_model, in_tok, cached_tok, out_tok, think_tok, lat_ms = await extract_media_via_openrouter(
                    http_client=or_http,
                    api_key=openrouter_key,
                    media_bytes=media_bytes,
                    mime_type=mime_type,
                    prompt_text=prompt,
                )
                served_provider = "OpenRouter (Free)"
            except Exception as exc:
                last_err = exc
            finally:
                if own_http:
                    await or_http.aclose()

        if parsed is None:
            raise RuntimeError(f"Failed to extract media for {media_rel}: {last_err}")

        extraction = MediaExtraction(
            ad_id=ad_id,
            media_path=media_rel,
            media_type=media_type,  # type: ignore[arg-type]
            visual_summary=str(parsed.get("visual_summary", "")),
            audio_transcript=parsed.get("audio_transcript"),
            on_screen_text=[str(x) for x in parsed.get("on_screen_text", [])],
            offers_and_claims=[str(x) for x in parsed.get("offers_and_claims", [])],
            cta_details=parsed.get("cta_details") or ad.get("cta"),
            timestamped_events=parsed.get("timestamped_events", []),
            model=served_model,
        )
        call = usage_tracker.record(
            ModelCallUsage(
                provider=served_provider,
                model=served_model,
                purpose=f"media_extract:{media_rel}",
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                thinking_tokens=think_tok,
                latency_ms=lat_ms,
            )
        )
        cache.put_file(media_rel, extraction, usage=call)
        return extraction, call


async def prewarm_media_cache(
    store: DatasetStore,
    gemini_client: genai.Client | None,
    cache: MediaCache,
    usage_tracker: UsageTracker,
    concurrency: int = 3,
    openrouter_key: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> list[ModelCallUsage]:
    """Pre-warm code/.media_cache.json across all 88 unique files in dataset/media/ once upfront."""
    if gemini_client is None and not openrouter_key:
        return []

    all_files = discover_all_media_files(store.dataset_dir)
    uncached = [rel for rel in all_files if cache.get_by_path(rel) is None]
    if not uncached:
        return []

    # Map each relative file path to representative ad metadata and timestamp windows only (no cross-case report IDs/counts)
    ad_for_path: dict[str, dict[str, Any]] = {}
    ad_ids_for_path: dict[str, set[str]] = defaultdict(set)
    for ad_id, ad in sorted(store.ads_by_id.items()):
        raw_mp = (ad.get("media_path") or "").strip()
        for part in (p.strip() for p in raw_mp.splitlines() if p.strip()):
            ad_for_path.setdefault(part, ad)
            ad_ids_for_path[part].add(ad_id)

    segs_by_ad: dict[str, list[str]] = defaultdict(list)
    seen_seg_windows: set[tuple[str, str]] = set()
    for deliv_id, seg_rows in store.video_segs_by_delivery.items():
        deliv = store.deliveries_by_id.get(deliv_id)
        if not deliv:
            continue
        aid = deliv["ad_id"]
        for s in seg_rows:
            ts = format_ms_range(s["segment_start_ms"], s["segment_end_ms"])
            key = (aid, ts)
            if key not in seen_seg_windows:
                seen_seg_windows.add(key)
                segs_by_ad[aid].append(f"- {ts}")

    sem = asyncio.Semaphore(max(1, concurrency))
    new_calls: list[ModelCallUsage] = []

    async def _warm_one(rel_path: str) -> None:
        async with sem:
            rep_ad = ad_for_path.get(
                rel_path,
                {
                    "ad_id": Path(rel_path).stem,
                    "brand": Path(rel_path).parent.name,
                    "ad_source": "campaign",
                    "ad_copy": "",
                    "cta": "",
                    "media_path": rel_path,
                },
            )
            seg_lines = sorted({line for aid in ad_ids_for_path.get(rel_path, set()) for line in segs_by_ad.get(aid, [])})
            try:
                _, call = await _extract_single_file(
                    media_rel=rel_path,
                    ad=rep_ad,
                    seg_lines=seg_lines,
                    dataset_dir=store.dataset_dir,
                    gemini_client=gemini_client,
                    cache=cache,
                    usage_tracker=usage_tracker,
                    openrouter_key=openrouter_key,
                    http_client=http_client,
                )
                if call is not None:
                    new_calls.append(call)
            except Exception as exc:
                print(f"[prewarm] Warning: failed to extract {rel_path}: {exc}", file=sys.stderr)

    await asyncio.gather(*(_warm_one(rel) for rel in uncached))
    return new_calls


async def inspect_ad_media(
    ad: dict[str, Any],
    video_segments: list[dict[str, Any]],
    dataset_dir: Path,
    gemini_client: genai.Client | None,
    cache: MediaCache,
    usage_tracker: UsageTracker,
) -> tuple[MediaExtraction, ModelCallUsage | None]:
    ad_id = ad["ad_id"]
    media_rel = (ad.get("media_path") or "").strip()
    paths = [p.strip() for p in media_rel.splitlines() if p.strip()]
    if not paths:
        return (
            MediaExtraction(
                ad_id=ad_id,
                media_path="",
                media_type="text_only",
                visual_summary="Text-only ad (no attached image or video).",
                cta_details=ad.get("cta"),
                model="none",
            ),
            None,
        )

    seg_lines = [
        f"- {s['segment_report_id']}: {s['timestamp_range']} (starts={s['playbacks_at_start']}, ends={s['playbacks_at_end']}, cta_clicks={s['cta_clicks']})"
        for s in video_segments
        if s.get("ad_id") == ad_id
    ]

    if len(paths) == 1:
        ext, call = await _extract_single_file(
            media_rel=paths[0],
            ad=ad,
            seg_lines=seg_lines,
            dataset_dir=dataset_dir,
            gemini_client=gemini_client,
            cache=cache,
            usage_tracker=usage_tracker,
        )
        return ext.model_copy(update={"ad_id": ad_id, "media_path": paths[0]}), call

    # Multi-image carousel ad (newline-separated paths in ads.sqlite)
    slide_exts: list[tuple[str, MediaExtraction]] = []
    slide_calls: list[ModelCallUsage] = []
    for p in paths:
        ext, call = await _extract_single_file(
            media_rel=p,
            ad=ad,
            seg_lines=seg_lines,
            dataset_dir=dataset_dir,
            gemini_client=gemini_client,
            cache=cache,
            usage_tracker=usage_tracker,
        )
        slide_exts.append((p, ext))
        if call is not None:
            slide_calls.append(call)

    seen_text: list[str] = []
    seen_offers: list[str] = []
    all_events: list[dict[str, Any]] = []
    for _, ext in slide_exts:
        for t in ext.on_screen_text:
            if t not in seen_text:
                seen_text.append(t)
        for o in ext.offers_and_claims:
            if o not in seen_offers:
                seen_offers.append(o)
        all_events.extend(ext.timestamped_events)

    combined = MediaExtraction(
        ad_id=ad_id,
        media_path=media_rel,
        media_type="image",
        visual_summary=" | ".join(
            f"Slide {idx + 1} ({Path(p).name}): {ext.visual_summary}"
            for idx, (p, ext) in enumerate(slide_exts)
        ),
        audio_transcript=next((ext.audio_transcript for _, ext in slide_exts if ext.audio_transcript), None),
        on_screen_text=seen_text,
        offers_and_claims=seen_offers,
        cta_details=next((ext.cta_details for _, ext in slide_exts if ext.cta_details), ad.get("cta")),
        timestamped_events=all_events,
        model=slide_exts[0][1].model if slide_exts else MEDIA_MODEL,
    )
    agg_call = slide_calls[0] if len(slide_calls) == 1 else (
        ModelCallUsage(
            provider="Google GenAI",
            model=MEDIA_MODEL,
            purpose=f"media_extract:{ad_id}",
            input_tokens=sum(c.input_tokens for c in slide_calls),
            cached_input_tokens=sum(c.cached_input_tokens for c in slide_calls),
            output_tokens=sum(c.output_tokens for c in slide_calls),
            thinking_tokens=sum(c.thinking_tokens for c in slide_calls),
            latency_ms=round(sum(c.latency_ms for c in slide_calls), 2),
            cost_usd=sum(c.cost_usd for c in slide_calls),
        )
        if slide_calls
        else None
    )
    return combined, agg_call
