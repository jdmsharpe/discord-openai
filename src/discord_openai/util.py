import base64
import hashlib
import hmac
from collections.abc import Sequence
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, TypedDict

import aiohttp
from openai import APIError

from discord_openai.config.auth import BOT_TOKEN, SAFETY_IDENTIFIER_SECRET
from discord_openai.config.pricing import (
    CACHE_WRITE_PRICING,
    CACHED_INPUT_PRICING,
    FAST_TIER_PRICING,
    IMAGE_PRICING,
    IMAGE_PRICING_DEFAULTS,
    IMAGE_TOKEN_PRICING,
    LONG_CONTEXT_PRICING,
    MODEL_PRICING,
    STT_PRICING_PER_MINUTE,
    TOOL_CALL_PRICING,
    TTS_PRICING_PER_CHAR,
    UNKNOWN_CHAT_MODEL_PRICING,
    UNKNOWN_IMAGE_MODEL_PRICING,
    UNKNOWN_STT_MODEL_PRICING,
    UNKNOWN_TTS_MODEL_PRICING,
)

CHUNK_TEXT_SIZE = 3500  # Maximum number of characters in each text chunk.


class UsageInfo(TypedDict):
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    # The processing tier that actually served the response (a Fast-mode request
    # reports "fast" on the GPT-6 models and "priority" on GPT-5.6 and earlier,
    # whichever was asked for); None when the API omits it.
    service_tier: str | None


class PendingMcpApproval(TypedDict):
    approval_request_id: str
    request_response_id: str
    server_label: str
    tool_name: str
    arguments: str
    intro_title: str | None
    intro_description: str | None
    attachment_url: str | None
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    tool_call_counts: dict[str, int]


def extract_usage(response: Any) -> UsageInfo:
    """Extract token usage info from an OpenAI Responses API object.

    ``cache_write_tokens`` (GPT-5.6+, billed at a surcharge) is read defensively so
    older usage shapes without the field still normalise to 0.
    """
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    cached_tokens = getattr(input_details, "cached_tokens", 0) or 0
    cache_write_tokens = getattr(input_details, "cache_write_tokens", 0) or 0
    reasoning_tokens = getattr(output_details, "reasoning_tokens", 0) or 0
    service_tier = getattr(response, "service_tier", None)
    if not isinstance(service_tier, str):
        service_tier = None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "reasoning_tokens": reasoning_tokens,
        "service_tier": service_tier,
    }


# Fast mode (formerly "Priority processing", renamed 2026-07-30): request it
# with `service_tier: "fast"` (or the legacy "priority"); the response reports
# "fast" on the GPT-6 models and "priority" on GPT-5.6 and earlier. Billed at
# FAST_TIER_PRICING. "ultrafast" is not offered, and pricing.yaml has no ultrafast
# block, so a response reporting "ultrafast" is billed at standard rates. OpenAI
# publishes it for gpt-6-astra and gpt-6.1-sol (6x standard) and for gpt-6.2-astra
# and gpt-6.2-sol (3x standard through 2027-02-28, 6x from 2027-03-01); gpt-6-sol
# and gpt-6.3-astra reject it.
SERVICE_TIER_STANDARD = "standard"
SERVICE_TIER_FAST = "fast"
FAST_SERVICE_TIERS = frozenset({"fast", "priority"})


def service_tier_error(
    model: str, service_tier: str | None, *, offered_models: Sequence[str]
) -> str | None:
    """Return a user-facing error when ``model`` has no Fast-mode rate, else None.

    Fast mode is only offered for models the pricing page lists under its
    "Fast mode" tab (``FAST_TIER_PRICING``); anything else would be billed at
    the wrong rate, so it is rejected before the request, like an unsupported
    reasoning effort. The refusal lists only ``offered_models`` (the chat menu, in
    menu order) that have a fast rate: ``FAST_TIER_PRICING`` also holds rows kept
    for historical costing of models that no longer exist.
    """
    if not service_tier or service_tier == SERVICE_TIER_STANDARD:
        return None
    if service_tier != SERVICE_TIER_FAST:
        return f"Service tier `{service_tier}` is not supported. Choose `fast` or leave it unset."
    if model in FAST_TIER_PRICING:
        return None
    supported = ", ".join(
        f"`{model_id}`" for model_id in offered_models if model_id in FAST_TIER_PRICING
    )
    return (
        f"Fast mode is not offered for `{model}`. Leave service tier unset for this model. "
        f"Fast-mode models: {supported}."
    )


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    service_tier: str | None = None,
) -> float:
    """Calculate the cost in dollars for a given model and token usage.

    ``service_tier`` is the tier the RESPONSE reports (``extract_usage``): "fast" or
    "priority" bills every bucket at the model's Fast-mode rates (``FAST_TIER_PRICING``),
    falling back to the standard rates for a model without a fast row; anything else
    (None, "default", "flex", "ultrafast", ...) bills standard. A fast row with its own
    ``long_context`` tier (GPT-5.6 trio, GPT-6 models) bills that tier once the prompt
    reaches its threshold; other fast rows are flat at any prompt size.

    Cached input tokens are billed at the model's cached_input_per_million rate
    when pricing.yaml declares one, else at 50% of the regular input price.
    Cache-write tokens (GPT-5.6+) are billed at cache_write_per_million when
    declared, else as ordinary input; per the prompt-caching guide, ordinary
    input = input_tokens - cached_tokens - cache_write_tokens (never negative).
    Reasoning tokens are already included in output_tokens at the standard output price.

    Models with a ``long_context`` block in pricing.yaml (GPT-5.4 / 5.5 / 5.6 / 6 families)
    bill EVERY bucket at the tier rates once the request's prompt (``input_tokens``,
    cached and cache-write tokens included) reaches ``threshold_tokens`` — the page
    prices the tier "for the full request", not just the overflow. A tier without a
    cached or cache-write rate falls back the same way the base tier does (50% of
    the tier input rate, and the tier input rate respectively).
    """
    input_price, output_price = MODEL_PRICING.get(model, UNKNOWN_CHAT_MODEL_PRICING)
    cached_price = CACHED_INPUT_PRICING.get(model, input_price * 0.5)
    cache_write_price = CACHE_WRITE_PRICING.get(model, input_price)
    fast = FAST_TIER_PRICING.get(model) if service_tier in FAST_SERVICE_TIERS else None
    tier = LONG_CONTEXT_PRICING.get(model)
    if fast is not None:
        fast_tier = fast.get("long_context")
        rates = (
            fast_tier
            if fast_tier is not None and input_tokens >= fast_tier["threshold_tokens"]
            else fast
        )
        input_price = rates["input_per_million"]
        output_price = rates["output_per_million"]
        fast_cached = rates["cached_input_per_million"]
        cached_price = fast_cached if fast_cached is not None else input_price * 0.5
        fast_write = rates["cache_write_per_million"]
        cache_write_price = fast_write if fast_write is not None else input_price
    elif tier is not None and input_tokens >= tier["threshold_tokens"]:
        input_price = tier["input_per_million"]
        output_price = tier["output_per_million"]
        tier_cached = tier["cached_input_per_million"]
        cached_price = tier_cached if tier_cached is not None else input_price * 0.5
        tier_write = tier["cache_write_per_million"]
        cache_write_price = tier_write if tier_write is not None else input_price
    non_cached = max(input_tokens - cached_tokens - cache_write_tokens, 0)
    return (
        (non_cached / 1_000_000) * input_price
        + (cached_tokens / 1_000_000) * cached_price
        + (cache_write_tokens / 1_000_000) * cache_write_price
        + (output_tokens / 1_000_000) * output_price
    )


def calculate_tool_cost(tool_call_counts: dict[str, int]) -> float:
    """Calculate the cost in dollars for tool calls made in a response."""
    return sum(count * TOOL_CALL_PRICING.get(tool, 0.0) for tool, count in tool_call_counts.items())


def calculate_image_cost(model: str, quality: str, size: str, n: int = 1) -> float:
    """Calculate cost for image generation from the per-image table (quality x size).

    OpenAI's per-image figures are its approximation for the standard sizes; when
    the response carries token usage, ``calculate_image_cost_from_usage`` is exact.
    """
    if quality == "auto" or size == "auto":
        per_image = IMAGE_PRICING_DEFAULTS.get(model, UNKNOWN_IMAGE_MODEL_PRICING)
    else:
        per_image = IMAGE_PRICING.get(
            (model, quality, size),
            IMAGE_PRICING_DEFAULTS.get(model, UNKNOWN_IMAGE_MODEL_PRICING),
        )
    return per_image * n


def _usage_int(details: Any, name: str) -> int:
    value = getattr(details, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def calculate_image_cost_from_usage(model: str, usage: Any) -> float | None:
    """Cost of an image generation from the token usage the Images API reports.

    OpenAI bills GPT Image models per token (``IMAGE_TOKEN_PRICING``: text input,
    image input, image output); the response's ``usage`` carries those counts, so
    this is the exact charge, including for ``auto`` quality/size (which the API
    resolves server-side, often to ``low`` at a non-standard size) and for
    non-standard sizes. Returns None when the model publishes no token rates or
    the response reports no tokens, so callers fall back to
    ``calculate_image_cost``. The Images API reports no cached-token split, so
    every input token bills at the full input rate.
    """
    rates = IMAGE_TOKEN_PRICING.get(model)
    if rates is None or usage is None:
        return None
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    text_in = _usage_int(input_details, "text_tokens")
    image_in = _usage_int(input_details, "image_tokens")
    image_out = _usage_int(output_details, "image_tokens")
    if text_in + image_in + image_out == 0:
        return None
    return (
        text_in * rates["text_input"]
        + image_in * rates["image_input"]
        + image_out * rates["image_output"]
    ) / 1_000_000


# Image qualities beyond `high`: GPT Image 2.5 and 2.6 only (Images API reference); older
# GPT Image models return 400 "does not support quality 'xhigh'", so the menu
# combination is refused before any request.
EXTENDED_IMAGE_QUALITIES = frozenset({"xhigh", "max"})
EXTENDED_IMAGE_QUALITY_MODELS = frozenset(
    {
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
    }
)


def image_quality_error(model: str, quality: str | None) -> str | None:
    """Return a user-facing error when ``model`` rejects ``quality``, else None."""
    if quality not in EXTENDED_IMAGE_QUALITIES or model in EXTENDED_IMAGE_QUALITY_MODELS:
        return None
    supported = ", ".join(f"`{name}`" for name in sorted(EXTENDED_IMAGE_QUALITY_MODELS))
    return (
        f"Image quality `{quality}` is not supported by `{model}`. Supported models: {supported}."
    )


def calculate_tts_cost(model: str, num_characters: int) -> float:
    """Calculate estimated cost for TTS based on input character count."""
    per_char = TTS_PRICING_PER_CHAR.get(model, UNKNOWN_TTS_MODEL_PRICING)
    return per_char * num_characters


# Rough bytes-per-second used to estimate audio duration from file size
_AUDIO_BPS_WAV = 88_000  # mono 16-bit 44.1 kHz
_AUDIO_BPS_COMPRESSED = 16_000  # ~128 kbps


def estimate_audio_duration_seconds(file_size_bytes: int, filename: str) -> float:
    """Estimate audio duration in seconds from file size and format."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    bps = _AUDIO_BPS_WAV if ext == "wav" else _AUDIO_BPS_COMPRESSED
    return file_size_bytes / bps


def calculate_stt_cost(model: str, duration_seconds: float) -> float:
    """Calculate cost for STT based on estimated audio duration."""
    per_minute = STT_PRICING_PER_MINUTE.get(model, UNKNOWN_STT_MODEL_PRICING)
    return per_minute * (duration_seconds / 60.0)


DEEP_RESEARCH_MODELS = [
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6-sol",
    "gpt-5.6-sol",
    "gpt-5.5",
    "gpt-5.5-pro",
]

# Server-side compaction: automatically compress context when it exceeds this
# token threshold, preventing context-window overflow in long conversations.
CONTEXT_MANAGEMENT = [{"type": "compaction", "compact_threshold": 200_000}]

# Extended prompt caching: retain cached prefixes up to 24 hours instead of
# the default 5-10 minute in-memory window, improving cache hits across conversations.
# openai 3.6.0 marks `prompt_cache_retention` deprecated in favour of
# `prompt_cache_options.ttl` (GPT-5.6+ only; "30m" or "12h"). The bot sends no ttl,
# so the 30-minute default applies and cache writes bill at the 30-minute write rate. The
# API still accepts "24h" on the GPT-5.6, GPT-6, GPT-6.1, GPT-6.2 and GPT-6.3 models and it
# remains the correct setting for the older models, so no behaviour change yet —
# revisit when the SDK or API rejects it.
PROMPT_CACHE_RETENTION = "24h"

# Input content types for Responses API
# For multimodal input, use content blocks within a message item. The API rejects
# the Chat Completions names (`image_url` as a block type) with a 400.
INPUT_TEXT_TYPE = "input_text"
INPUT_IMAGE_TYPE = "input_image"
INPUT_FILE_TYPE = "input_file"

# Image MIME type prefixes — everything else routes to input_file
IMAGE_CONTENT_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


SAFETY_IDENTIFIER_KEY_LABEL = b"safety-identifier-v1"


def derive_safety_identifier_key(secret: str | None, bot_token: str | None) -> bytes | None:
    """Return the HMAC key for safety identifiers, or None when no key source is set.

    ``SAFETY_IDENTIFIER_SECRET`` is the key when set; otherwise the key is derived
    from ``BOT_TOKEN``, which OpenAI never receives. The OpenAI API key is never
    used: OpenAI holds it and could rebuild the mapping by hashing known Discord
    user IDs.
    """
    if secret:
        return secret.encode("utf-8")
    if bot_token:
        return hmac.new(
            bot_token.encode("utf-8"), SAFETY_IDENTIFIER_KEY_LABEL, hashlib.sha256
        ).digest()
    return None


SAFETY_IDENTIFIER_KEY: bytes | None = derive_safety_identifier_key(
    SAFETY_IDENTIFIER_SECRET, BOT_TOKEN
)


def build_safety_identifier(user_id: int) -> str | None:
    """Return a keyed pseudonym of a Discord user ID for OpenAI's abuse monitoring.

    The value is HMAC-SHA256 over ``str(user_id)``: 64 lowercase hex characters,
    stable per user and key. Without the key, OpenAI cannot map it back to a
    Discord ID. Returns None when no key is available, so no identifier is sent.
    """
    key = SAFETY_IDENTIFIER_KEY
    if key is None:
        return None
    return hmac.new(key, str(user_id).encode("utf-8"), hashlib.sha256).hexdigest()


def build_attachment_content_block(content_type: str | None, url: str) -> dict:
    """Return the appropriate Responses API content block for an attachment.

    Images are sent as ``input_image`` blocks; all other supported file types
    (PDFs, documents, spreadsheets, code, etc.) are sent as ``input_file``
    blocks using the ``file_url`` field. Audio is handled by ``build_input_content``.
    """
    if content_type and content_type.split(";")[0].strip() in IMAGE_CONTENT_TYPES:
        return {"type": INPUT_IMAGE_TYPE, "image_url": url}
    return {"type": INPUT_FILE_TYPE, "file_url": url}


# Audio input (Responses API `input_audio`). Only these models accept it; others return
# 400 "Audio input is not supported by this model.", and an audio file sent as
# `input_file` returns 400 `unsupported_file`, so audio attachments on any other model
# are refused before the request.
AUDIO_INPUT_MODELS = frozenset({"gpt-6.3-astra"})
AUDIO_INPUT_MODEL_LABEL = "GPT-6.3 Astra (`gpt-6.3-astra`)"
INPUT_AUDIO_TYPE = "input_audio"
# `/openai-tools stt` translation runs on this model through `input_audio`.
STT_TRANSLATION_MODEL = "gpt-6.3-astra"
# Inline audio is sent as a base64 data URL, which the API caps at 50 MiB including the
# `data:<type>;base64,` prefix. Remote URLs are not accepted for audio.
INLINE_AUDIO_DATA_URL_MAX_BYTES = 50 * 1024 * 1024
# Placeholder block for a Discord audio attachment. It holds the attachment URL, not
# the audio, so stored conversation input never keeps the base64 payload;
# `resolve_audio_attachments` downloads the audio and swaps in the `input_audio` block
# for the request only.
AUDIO_ATTACHMENT_REF_TYPE = "discord_audio_attachment"

# Media types the audio guide lists for inline audio, plus the aliases browsers and
# Discord use for the same formats. A video container is sent as its audio type.
_AUDIO_MEDIA_TYPE_ALIASES = {
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/mpeg": "audio/mpeg",
    "audio/mp3": "audio/mpeg",
    "audio/mpeg3": "audio/mpeg",
    "audio/x-mpeg": "audio/mpeg",
    "audio/mp4": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/m4a": "audio/mp4",
    "audio/webm": "audio/webm",
    "audio/ogg": "audio/ogg",
    "audio/opus": "audio/ogg",
    "application/ogg": "audio/ogg",
    "video/mp4": "audio/mp4",
    "video/webm": "audio/webm",
    "video/mpeg": "audio/mpeg",
}
_AUDIO_MEDIA_TYPE_BY_EXTENSION = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpga": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "mpg": "audio/mpeg",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "oga": "audio/ogg",
    "opus": "audio/ogg",
}


def _bare_media_type(content_type: str | None) -> str:
    return (content_type or "").split(";")[0].strip().lower()


def is_audio_content_type(content_type: str | None) -> bool:
    """True when a Discord attachment's content type is ``audio/*``."""
    return _bare_media_type(content_type).startswith("audio/")


def audio_media_type(content_type: str | None, filename: str | None = None) -> str | None:
    """Return the media type to put in an inline audio data URL, or None when unknown.

    A known alias maps to the type the audio guide lists; any other ``audio/*`` type
    is passed through; otherwise the file extension decides.
    """
    bare = _bare_media_type(content_type)
    if bare in _AUDIO_MEDIA_TYPE_ALIASES:
        return _AUDIO_MEDIA_TYPE_ALIASES[bare]
    if bare.startswith("audio/"):
        return bare
    if filename and "." in filename:
        return _AUDIO_MEDIA_TYPE_BY_EXTENSION.get(filename.rsplit(".", 1)[-1].lower())
    return None


def _data_url_prefix(media_type: str) -> str:
    return f"data:{media_type};base64,"


def inline_audio_size_error(size: int, media_type: str, filename: str | None = None) -> str | None:
    """Return a user-facing error when ``size`` bytes of audio exceed the inline limit."""
    data_url_length = len(_data_url_prefix(media_type)) + 4 * ((size + 2) // 3)
    if data_url_length <= INLINE_AUDIO_DATA_URL_MAX_BYTES:
        return None
    max_bytes = (INLINE_AUDIO_DATA_URL_MAX_BYTES - len(_data_url_prefix(media_type))) // 4 * 3
    name = f"`{filename}` " if filename else ""
    return (
        f"The audio file {name}is {size / 1_048_576:.1f} MiB. "
        f"Audio sent to the model can be at most {max_bytes / 1_048_576:.1f} MiB."
    )


def build_input_audio_block(audio: bytes, media_type: str) -> dict[str, str]:
    """Return an ``input_audio`` content block carrying ``audio`` as a base64 data URL."""
    encoded = base64.b64encode(audio).decode("ascii")
    return {"type": INPUT_AUDIO_TYPE, "audio_url": _data_url_prefix(media_type) + encoded}


def audio_attachment_error(model: str, attachments: Sequence[Any]) -> str | None:
    """Return a user-facing error for an audio attachment ``model`` cannot take, else None.

    Checked before any download or request: audio needs a model in AUDIO_INPUT_MODELS
    and must fit the inline data-URL limit.
    """
    for attachment in attachments:
        content_type = getattr(attachment, "content_type", None)
        if not is_audio_content_type(content_type):
            continue
        if model not in AUDIO_INPUT_MODELS:
            return (
                f"`{model}` does not accept audio attachments. "
                f"Audio needs {AUDIO_INPUT_MODEL_LABEL}."
            )
        media_type = audio_media_type(content_type) or _bare_media_type(content_type)
        size = getattr(attachment, "size", None)
        if isinstance(size, int):
            error = inline_audio_size_error(size, media_type, getattr(attachment, "filename", None))
            if error:
                return error
    return None


async def resolve_audio_attachments(input_content: Any) -> Any:
    """Return ``input_content`` with each audio placeholder replaced by an ``input_audio`` block.

    Downloads each referenced attachment. The result is meant for one request only;
    ``input_content`` itself is not modified, so stored input keeps only the URL.
    Input without a placeholder is returned unchanged.
    """
    if not isinstance(input_content, list):
        return input_content
    resolved: list[Any] = []
    changed = False
    for item in input_content:
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            content = await resolve_audio_attachments(item["content"])
            if content is not item["content"]:
                item = {**item, "content": content}
                changed = True
        elif isinstance(item, dict) and item.get("type") == AUDIO_ATTACHMENT_REF_TYPE:
            audio = await fetch_attachment_bytes(item["url"])
            item = build_input_audio_block(audio, item["media_type"])
            changed = True
        resolved.append(item)
    return resolved if changed else input_content


# Reasoning effort levels
REASONING_EFFORT_NONE = "none"
REASONING_EFFORT_LOW = "low"
REASONING_EFFORT_MEDIUM = "medium"
REASONING_EFFORT_HIGH = "high"
REASONING_EFFORT_XHIGH = "xhigh"
REASONING_EFFORT_MAX = "max"

# Menu order; used to render the "supported values" list in validation errors.
REASONING_EFFORT_ORDER = (
    REASONING_EFFORT_NONE,
    REASONING_EFFORT_LOW,
    REASONING_EFFORT_MEDIUM,
    REASONING_EFFORT_HIGH,
    REASONING_EFFORT_XHIGH,
    REASONING_EFFORT_MAX,
)

# Per-model reasoning-effort support. Every entry is live-probed with the bot's own
# Responses payload (ResponseParameters.to_dict() + max_output_tokens=16): a 400
# `unsupported_value` on reasoning.effort = rejected; any other outcome, including
# status=incomplete, = accepted. Probed 2026-07-13 (5.6 minimal), 2026-08-28 and
# 2026-09-15 (gpt-6-astra); see provider-history.md for later probes:
#   gpt-6.3-astra, gpt-6.2-astra,
#   gpt-6.2-sol, gpt-6-astra,
#   gpt-6.1-sol                      low/medium/high/xhigh/max       (reject none, minimal)
#   gpt-6-sol/-luna                  none/low/medium/high/xhigh/max  (reject minimal)
#   gpt-5.6-sol/-terra/-luna         none/low/medium/high/xhigh/max  (reject minimal)
#   gpt-5.5, gpt-5.4, gpt-5.4-mini,
#   gpt-5.4-nano, gpt-5.2            none/low/medium/high/xhigh      (reject minimal, max)
#   gpt-5.1                          none/low/medium/high            (reject minimal)
#   gpt-5.5-pro, gpt-5.4-pro,
#   gpt-5.2-pro                      medium/high/xhigh               (reject minimal)
# No menu model accepts `minimal`, so it is not offered.
# Non-reasoning menu models (gpt-4.1*, gpt-4o-mini) and un-probed ids are absent;
# an explicit effort is rejected locally for those models rather than sent to the API.
_EFFORTS_GPT_6_ASTRA = frozenset({"low", "medium", "high", "xhigh", "max"})
_EFFORTS_NONE_TO_MAX = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_EFFORTS_GPT_5_2_TO_5_5 = frozenset({"none", "low", "medium", "high", "xhigh"})
_EFFORTS_PRO = frozenset({"medium", "high", "xhigh"})
SUPPORTED_REASONING_EFFORTS: dict[str, frozenset[str]] = {
    "gpt-6.3-astra": _EFFORTS_GPT_6_ASTRA,
    "gpt-6.2-astra": _EFFORTS_GPT_6_ASTRA,
    "gpt-6.2-sol": _EFFORTS_GPT_6_ASTRA,
    "gpt-6-astra": _EFFORTS_GPT_6_ASTRA,
    "gpt-6.1-sol": _EFFORTS_GPT_6_ASTRA,
    "gpt-6.1-terra": _EFFORTS_NONE_TO_MAX,
    "gpt-6-sol": _EFFORTS_NONE_TO_MAX,
    "gpt-6-luna": _EFFORTS_NONE_TO_MAX,
    "gpt-5.6-sol": _EFFORTS_NONE_TO_MAX,
    "gpt-5.6-terra": _EFFORTS_NONE_TO_MAX,
    "gpt-5.6-luna": _EFFORTS_NONE_TO_MAX,
    "gpt-5.5-pro": _EFFORTS_PRO,
    "gpt-5.5": _EFFORTS_GPT_5_2_TO_5_5,
    "gpt-5.4-pro": _EFFORTS_PRO,
    "gpt-5.4": _EFFORTS_GPT_5_2_TO_5_5,
    "gpt-5.4-mini": _EFFORTS_GPT_5_2_TO_5_5,
    "gpt-5.4-nano": _EFFORTS_GPT_5_2_TO_5_5,
    "gpt-5.2-pro": _EFFORTS_PRO,
    "gpt-5.2": _EFFORTS_GPT_5_2_TO_5_5,
    "gpt-5.1": frozenset({"none", "low", "medium", "high"}),
}


def reasoning_effort_error(model: str, reasoning_effort: str | None) -> str | None:
    """Return a user-facing error when ``model`` rejects ``reasoning_effort``, else None.

    Mirrors the tool ``availability_error`` pattern so the chat path can refuse a
    menu combination before the request instead of surfacing a raw 400.
    """
    if not reasoning_effort:
        return None
    supported = SUPPORTED_REASONING_EFFORTS.get(model)
    if supported is None:
        return (
            f"Reasoning effort `{reasoning_effort}` is not supported by `{model}`. "
            "Leave reasoning effort unset for this model."
        )
    if reasoning_effort in supported:
        return None
    allowed = ", ".join(f"`{effort}`" for effort in REASONING_EFFORT_ORDER if effort in supported)
    return (
        f"Reasoning effort `{reasoning_effort}` is not supported by `{model}`. "
        f"Supported values: {allowed}."
    )


# Reasoning modes (Responses API, GPT-5.6+). `standard` is the API default and is
# never sent; only `pro` is ever emitted (see build_reasoning_config).
REASONING_MODE_STANDARD = "standard"
REASONING_MODE_PRO = "pro"

# Models accepting `reasoning.mode = "pro"`. Live-probed 2026-08-28 with the bot's own
# Responses payload: gpt-5.6-sol/-terra/-luna accept pro with any effort (none..max)
# or with no effort at all (the API then defaults to medium). gpt-5.5 returns a 400
# `unsupported_value` on reasoning.mode; gpt-5.5-pro accepts it as a no-op and is
# excluded on purpose. Mode and effort are independent. Pro bills at the model's
# standard token rates but on far more tokens (~1.5k fixed input overhead per call,
# roughly 4-6x per turn, tool schemas and history multiplied), so pricing.yaml needs
# nothing: extract_usage already captures the inflated usage. The GPT-6, GPT-6.1 and
# GPT-6.2 models accept pro as well; gpt-6.3-astra returns 400 on reasoning.mode and
# is absent.
PRO_MODE_MODELS = frozenset(
    {
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
    }
)


def reasoning_mode_error(model: str, reasoning_mode: str | None) -> str | None:
    """Return a user-facing error when ``model`` rejects ``reasoning_mode``, else None.

    Mirrors ``reasoning_effort_error``: an unset mode and ``standard`` (the API
    default) always pass; ``pro`` is refused unless ``model`` is in PRO_MODE_MODELS.
    """
    if not reasoning_mode or reasoning_mode == REASONING_MODE_STANDARD:
        return None
    if model in PRO_MODE_MODELS:
        return None
    allowed = ", ".join(f"`{name}`" for name in sorted(PRO_MODE_MODELS))
    return (
        f"Reasoning mode `{reasoning_mode}` is not supported by `{model}`. "
        f"Supported models: {allowed}."
    )


# Models that reject temperature/top_p outright, whatever the reasoning effort (400
# "Unsupported parameter: 'temperature'"): gpt-6.3-astra, the GPT-6.2 models,
# gpt-6-astra, gpt-6.1-sol and the Pro tiers. None of them has a `none` effort to
# lift the restriction.
NO_SAMPLING_MODELS = frozenset(
    {
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-5.5-pro",
        "gpt-5.4-pro",
        "gpt-5.2-pro",
    }
)

# Models that reason at the API's default effort (medium) when the request sends no
# effort, and so reject temperature/top_p unless the effort is explicitly `none`.
# gpt-5.4 and older accept temperature/top_p with no effort and are absent.
REASONING_BY_DEFAULT_MODELS = frozenset(
    {
        "gpt-6.1-terra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
    }
)
RICH_TTS_MODELS = ["gpt-4o-mini-tts"]

RICH_TTS_VOICES = {"ballad", "verse", "marin", "cedar"}
STANDARD_TTS_VOICES = {"alloy", "ash", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer"}
DEFAULT_TTS_VOICE = "marin"
DEFAULT_STANDARD_TTS_VOICE = "coral"
MODEL_SUPPORTED_TTS_VOICES = {
    "tts-1": STANDARD_TTS_VOICES,
    "tts-1-hd": STANDARD_TTS_VOICES,
    "gpt-4o-mini-tts": STANDARD_TTS_VOICES | RICH_TTS_VOICES,
}
DEFAULT_SUPPORTED_TTS_VOICES = STANDARD_TTS_VOICES | RICH_TTS_VOICES


class ResponseParameters:
    """Parameters for OpenAI Responses API (replacement for Chat Completions)."""

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        instructions: str = "You are a helpful assistant.",
        input: Any = None,  # Can be string or list of content items
        previous_response_id: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning: dict | None = None,
        verbosity: str | None = None,
        tools: list[dict] | None = None,
        tool_names: list[str] | None = None,
        mcp_preset_names: list[str] | None = None,
        # Discord-specific fields (not sent to API)
        conversation_starter: Any | None = None,
        conversation_starter_id: int | None = None,
        conversation_id: int | None = None,
        channel_id: int | None = None,
        paused: bool = False,
        pending_mcp_approval: PendingMcpApproval | None = None,
        last_user_input: Any = None,
        last_user_message_id: int | None = None,
        updated_at: datetime | None = None,
        # For regeneration support
        response_id_history: list[str] | None = None,
        # OpenAI safety identifier (keyed HMAC of the user ID, see build_safety_identifier)
        safety_identifier: str | None = None,
        # Processing tier requested for every turn (SERVICE_TIER_FAST); None = API default
        service_tier: str | None = None,
    ):
        self.model = model
        self.instructions = instructions
        # Input can be a string or a list of content items
        self.input = input if input is not None else ""
        self.previous_response_id = previous_response_id

        # Handle model-specific reasoning and temperature/top_p restrictions.
        self.reasoning = reasoning
        if model in NO_SAMPLING_MODELS:
            # These models reject temperature/top_p at every effort.
            self.temperature = None
            self.top_p = None
        else:
            # GPT-6 Sol/Luna, GPT-5.6/5.5/5.4/5.2/5.1, GPT-4.x, etc.
            # temperature/top_p are not supported when reasoning effort is not "none".
            # With no explicit effort, pro mode and REASONING_BY_DEFAULT_MODELS reason
            # at the API default (medium), so they drop them too; an explicit effort
            # "none" keeps them.
            effort = reasoning.get("effort") if reasoning else None
            pro_mode = reasoning is not None and reasoning.get("mode") == REASONING_MODE_PRO
            reasons_without_effort = pro_mode or model in REASONING_BY_DEFAULT_MODELS
            if (effort and effort != REASONING_EFFORT_NONE) or (
                not effort and reasons_without_effort
            ):
                self.temperature = None
                self.top_p = None
            else:
                self.temperature = temperature
                self.top_p = top_p
        self.verbosity = verbosity
        self.tools = [tool.copy() for tool in tools] if tools is not None else []
        self.tool_names = (
            list(tool_names)
            if tool_names is not None
            else [
                tool.get("type")
                for tool in self.tools
                if isinstance(tool, dict) and isinstance(tool.get("type"), str)
            ]
        )
        self.mcp_preset_names = list(mcp_preset_names) if mcp_preset_names is not None else []

        # Discord-specific fields
        self.conversation_starter = conversation_starter
        self.conversation_starter_id = conversation_starter_id
        if self.conversation_starter_id is None and conversation_starter is not None:
            self.conversation_starter_id = getattr(conversation_starter, "id", None)
        self.conversation_id = conversation_id
        self.channel_id = channel_id
        self.paused = paused
        self.pending_mcp_approval = pending_mcp_approval
        self.last_user_input = deepcopy(last_user_input) if last_user_input is not None else None
        self.last_user_message_id = last_user_message_id
        self.updated_at = updated_at if updated_at is not None else datetime.now(UTC)

        # Response ID history for regeneration
        self.response_id_history = response_id_history if response_id_history is not None else []
        self.safety_identifier = safety_identifier
        self.service_tier = service_tier

    def touch(self) -> None:
        """Update the in-memory activity timestamp for this conversation."""
        self.updated_at = datetime.now(UTC)

    def set_last_user_input(self, input_content: Any, message_id: int | None = None) -> None:
        """Store the latest normalized user input for deterministic regeneration."""
        self.last_user_input = deepcopy(input_content)
        self.last_user_message_id = message_id
        self.touch()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API calls (excludes Discord-specific fields)."""
        payload: dict[str, Any] = {
            "model": self.model,
        }

        if self.instructions:
            payload["instructions"] = self.instructions
        if self.input:
            payload["input"] = self.input
        if self.previous_response_id:
            payload["previous_response_id"] = self.previous_response_id
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        if self.verbosity:
            payload["text"] = {"verbosity": self.verbosity}
        if self.tools:
            payload["tools"] = self.tools
        payload["context_management"] = CONTEXT_MANAGEMENT
        payload["prompt_cache_retention"] = PROMPT_CACHE_RETENTION
        if self.instructions:
            payload["prompt_cache_key"] = hashlib.sha256(self.instructions.encode()).hexdigest()[
                :16
            ]
        if self.safety_identifier:
            payload["safety_identifier"] = self.safety_identifier
        if self.service_tier:
            payload["service_tier"] = self.service_tier

        return payload


IMAGE_BACKGROUND_TRANSPARENT = "transparent"


class ImageGenerationParameters:
    def __init__(
        self,
        prompt: str = "",
        model: str = "gpt-image-2.6-sunburst",
        n: int = 1,
        quality: str | None = "auto",
        size: str | None = "auto",
        background: str | None = "auto",
        output_format: str | None = None,
        safety_identifier: str | None = None,
    ):
        self.prompt = prompt
        self.model = model
        self.n = n
        self.quality = quality
        self.size = size
        self.background = background
        # A transparent background needs png or webp output (jpeg has no alpha);
        # the bot saves every image as .png, so png is forced unless overridden.
        if output_format is None and background == IMAGE_BACKGROUND_TRANSPARENT:
            output_format = "png"
        self.output_format = output_format
        self.safety_identifier = safety_identifier

    def to_dict(self):
        payload = {
            "prompt": self.prompt,
            "model": self.model,
            "n": self.n,
        }
        if self.quality is not None:
            payload["quality"] = self.quality
        if self.size is not None:
            payload["size"] = self.size
        if self.background is not None:
            payload["background"] = self.background
        if self.output_format is not None:
            payload["output_format"] = self.output_format
        if self.safety_identifier is not None:
            payload["safety_identifier"] = self.safety_identifier
        return payload


class ResearchParameters:
    """Parameters for OpenAI Deep Research via the Responses API with background mode."""

    def __init__(
        self,
        prompt: str = "",
        model: str = "gpt-6.3-astra",
        file_search: bool = False,
        code_interpreter: bool = False,
        safety_identifier: str | None = None,
    ):
        self.prompt = prompt
        self.model = model
        self.file_search = file_search
        self.code_interpreter = code_interpreter
        self.safety_identifier = safety_identifier

    def to_dict(self, tools: list[dict]) -> dict[str, Any]:
        """Convert to dictionary for API calls.

        Args:
            tools: Pre-resolved tool list (web_search is always included).
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "input": self.prompt,
            "tools": tools,
            "background": True,
        }
        if self.safety_identifier:
            payload["safety_identifier"] = self.safety_identifier
        return payload


class TextToSpeechParameters:
    def __init__(
        self,
        input: str = "",
        model: str = "gpt-4o-mini-tts",
        voice: str = DEFAULT_TTS_VOICE,
        instructions: str = "",
        response_format: str = "mp3",
        speed: float = 1.0,
    ):
        self.input = input
        self.model = model

        supported_voices = MODEL_SUPPORTED_TTS_VOICES.get(model, DEFAULT_SUPPORTED_TTS_VOICES)
        if voice in supported_voices:
            self.voice = voice
        elif DEFAULT_TTS_VOICE in supported_voices:
            self.voice = DEFAULT_TTS_VOICE
        else:
            self.voice = DEFAULT_STANDARD_TTS_VOICE

        if model in RICH_TTS_MODELS:
            self.instructions = instructions
        else:
            self.instructions = None

        self.response_format = response_format
        self.speed = speed

    def to_dict(self):
        return {
            "input": self.input,
            "model": self.model,
            "voice": self.voice,
            "instructions": self.instructions,
            "response_format": self.response_format,
            "speed": self.speed,
        }


def chunk_text(text, size=CHUNK_TEXT_SIZE):
    """Yield successive size chunks from text."""
    return list(text[i : i + size] for i in range(0, len(text), size))


def truncate_text(text, max_length, suffix="..."):
    """Truncate text to max_length, adding suffix if truncated.

    Args:
        text: The text to truncate
        max_length: Maximum length before truncation
        suffix: String to append when truncated (default "...")

    Returns:
        Original text if under max_length, otherwise truncated with suffix
    """
    if text is None:
        return None
    if len(text) <= max_length:
        return text
    return text[:max_length] + suffix


def _parse_error_payload(payload: Any) -> dict[str, str]:
    """Pull standard OpenAI error fields from a payload structure."""
    if not isinstance(payload, dict):
        return {}

    candidate = payload.get("error")
    if isinstance(candidate, dict):
        payload = candidate

    extracted: dict[str, str] = {}
    for key in ("message", "type", "code", "param"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            extracted[key] = value.strip()
    return extracted


def _extract_response_error_info(response: Any) -> dict[str, str]:
    """Attempt to parse error details from an HTTP-like response object."""
    info: dict[str, str] = {}
    if response is None:
        return info

    if hasattr(response, "json"):
        try:
            payload = response.json()
        except Exception:
            payload = None
        else:
            info = _parse_error_payload(payload)
            if not info and isinstance(payload, dict):
                for key in ("detail", "message", "error"):
                    value = payload.get(key)
                    if isinstance(value, str) and value.strip():
                        info["message"] = value.strip()
                        break

    if "message" not in info:
        text_value = getattr(response, "text", None)
        if isinstance(text_value, str) and text_value.strip():
            info.setdefault("message", text_value.strip())

    return info


def format_openai_error(error: Exception) -> str:
    """Return a readable description for exceptions raised by OpenAI operations."""
    message = getattr(error, "message", None)
    if not isinstance(message, str) or not message.strip():
        message = str(error).strip()

    status = getattr(error, "status_code", None)
    error_type = getattr(error, "type", None)
    code = getattr(error, "code", None)
    param = getattr(error, "param", None)

    if isinstance(error, APIError):
        extracted = _parse_error_payload(getattr(error, "body", None))
    else:
        response = getattr(error, "response", None)
        if response is not None and status is None:
            status = getattr(response, "status_code", None)
        extracted = _extract_response_error_info(response)

    if extracted.get("message"):
        message = extracted["message"]
    error_type = error_type or extracted.get("type")
    code = code or extracted.get("code")
    param = param or extracted.get("param")

    message = message or "An unexpected error occurred."

    details = []
    if status is not None:
        details.append(f"Status: {status}")

    error_name = type(error).__name__
    if error_name and error_name != "Exception":
        details.append(f"Error: {error_name}")

    if error_type:
        details.append(f"Type: {error_type}")
    if code:
        details.append(f"Code: {code}")
    if param:
        details.append(f"Param: {param}")

    if details:
        return f"{message}\n\n" + "\n".join(details)
    return message


def build_input_content(text: str | None, attachments: list) -> Any:
    """Build Responses API input from text and optional Discord attachments.

    Returns a plain string when there are no attachments, or a one-item list
    holding a user message with the content blocks when multimodal input is
    needed: the Responses API takes content blocks only inside a message.
    An ``audio/*`` attachment becomes an ``AUDIO_ATTACHMENT_REF_TYPE`` placeholder
    that ``resolve_audio_attachments`` turns into ``input_audio`` at request time.
    """
    if not attachments:
        return text or ""
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": INPUT_TEXT_TYPE, "text": text})
    for att in attachments:
        content_type = getattr(att, "content_type", None)
        url = getattr(att, "url", None)
        if not (content_type and url):
            continue
        if is_audio_content_type(content_type):
            content.append(
                {
                    "type": AUDIO_ATTACHMENT_REF_TYPE,
                    "url": url,
                    "media_type": audio_media_type(content_type) or _bare_media_type(content_type),
                }
            )
        else:
            content.append(build_attachment_content_block(content_type, url))
    if not content:
        return text or ""
    return [{"role": "user", "content": content}]


async def fetch_attachment_bytes(url: str) -> bytes:
    """Download an attachment into memory and return its bytes."""
    async with aiohttp.ClientSession() as session, session.get(url) as resp:
        if resp.status != 200:
            raise Exception(f"Failed to download the attachment (status {resp.status}).")
        return await resp.read()
