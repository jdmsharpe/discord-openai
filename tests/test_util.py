import base64
import copy
import hashlib
import hmac
import importlib
import re
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from openai import APIError

import discord_openai
import discord_openai.config
import discord_openai.config.auth
import discord_openai.util
from discord_openai.cogs.openai.command_options import CHAT_MODEL_IDS
from discord_openai.cogs.openai.tooling import (
    TOOL_CODE_INTERPRETER,
    TOOL_FILE_SEARCH,
    TOOL_SHELL,
    TOOL_WEB_SEARCH,
)
from discord_openai.config.mcp import CONNECTOR_UNSUPPORTED_MODELS
from discord_openai.util import (
    AUDIO_ATTACHMENT_REF_TYPE,
    AUDIO_INPUT_MODELS,
    CACHE_WRITE_PRICING,
    CACHED_INPUT_PRICING,
    CONTEXT_MANAGEMENT,
    DEEP_RESEARCH_MODELS,
    FAST_SERVICE_TIERS,
    FAST_TIER_PRICING,
    IMAGE_BACKGROUND_TRANSPARENT,
    IMAGE_PRICING,
    IMAGE_PRICING_DEFAULTS,
    INLINE_AUDIO_DATA_URL_MAX_BYTES,
    INPUT_FILE_TYPE,
    INPUT_IMAGE_TYPE,
    INPUT_TEXT_TYPE,
    LONG_CONTEXT_PRICING,
    MODEL_PRICING,
    NO_SAMPLING_MODELS,
    PRO_MODE_MODELS,
    PROMPT_CACHE_RETENTION,
    REASONING_BY_DEFAULT_MODELS,
    REASONING_EFFORT_ORDER,
    SAFETY_IDENTIFIER_KEY_LABEL,
    STT_PRICING_PER_MINUTE,
    STT_TRANSLATION_MODEL,
    SUPPORTED_REASONING_EFFORTS,
    TTS_PRICING_PER_CHAR,
    ImageGenerationParameters,
    ResearchParameters,
    ResponseParameters,
    TextToSpeechParameters,
    _extract_response_error_info,
    _parse_error_payload,
    audio_attachment_error,
    audio_media_type,
    build_attachment_content_block,
    build_input_audio_block,
    build_input_content,
    build_safety_identifier,
    calculate_cost,
    calculate_image_cost,
    calculate_image_cost_from_usage,
    calculate_stt_cost,
    calculate_tool_cost,
    calculate_tts_cost,
    chunk_text,
    derive_safety_identifier_key,
    estimate_audio_duration_seconds,
    extract_usage,
    format_openai_error,
    image_quality_error,
    inline_audio_size_error,
    reasoning_effort_error,
    reasoning_mode_error,
    resolve_audio_attachments,
    service_tier_error,
    truncate_text,
)


class TestResponseParameters:
    def test_service_tier_is_sent_only_when_requested(self):
        assert "service_tier" not in ResponseParameters(model="gpt-5.6-sol").to_dict()
        fast = ResponseParameters(model="gpt-5.6-sol", service_tier="fast")
        assert fast.to_dict()["service_tier"] == "fast"

    def test_to_dict_basic(self):
        """Test basic to_dict output for non-reasoning model."""
        params = ResponseParameters(
            model="gpt-5.2",
            instructions="You are a helpful assistant.",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Hello!"}],
            temperature=0.8,
            top_p=0.9,
        )
        result = params.to_dict()
        assert result["model"] == "gpt-5.2"
        assert result["instructions"] == "You are a helpful assistant."
        assert result["input"] == [{"type": INPUT_TEXT_TYPE, "text": "Hello!"}]
        assert result["temperature"] == 0.8
        assert result["top_p"] == 0.9
        assert "reasoning" not in result
        assert "previous_response_id" not in result

    def test_default_model_is_gpt_6_3_astra(self):
        """Guard the promoted default: gpt-6.3-astra, priced, and menu-selectable."""
        params = ResponseParameters(temperature=0.7, top_p=0.9)
        assert params.model == "gpt-6.3-astra"
        payload = params.to_dict()
        assert payload["model"] == "gpt-6.3-astra"
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "reasoning" not in payload
        assert "gpt-6.3-astra" in MODEL_PRICING

    def test_no_model_gets_a_forced_reasoning_effort(self):
        """No reasoning config is added when the request names no effort or mode."""
        for model in ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-5.5-pro", "gpt-5.4", "gpt-4.1"):
            payload = ResponseParameters(model=model).to_dict()
            assert "reasoning" not in payload, model

    def test_non_reasoning_model_behavior(self):
        """Test that non-reasoning models use temperature and top_p."""
        params = ResponseParameters(
            model="gpt-4o",  # Not a reasoning model and not in NO_SAMPLING_MODELS
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            temperature=0.7,
            top_p=0.9,
        )
        result = params.to_dict()
        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9
        assert "reasoning" not in result

    def test_reasoning_effort_strips_temperature(self):
        """Test that temperature/top_p are stripped when reasoning effort is not none."""
        params = ResponseParameters(
            model="gpt-5.4",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            temperature=0.7,
            top_p=0.9,
            reasoning={"effort": "high"},
        )
        result = params.to_dict()
        assert "temperature" not in result
        assert "top_p" not in result
        assert result["reasoning"]["effort"] == "high"

    def test_reasoning_effort_none_keeps_temperature(self):
        """Test that temperature/top_p are kept when reasoning effort is 'none'."""
        params = ResponseParameters(
            model="gpt-5.4",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            temperature=0.7,
            top_p=0.9,
            reasoning={"effort": "none"},
        )
        result = params.to_dict()
        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9

    def test_pro_mode_without_effort_strips_temperature(self):
        """Pro mode with no effort reasons at the API default, which rejects temperature."""
        params = ResponseParameters(
            model="gpt-5.6-sol",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            temperature=0.7,
            top_p=0.9,
            reasoning={"mode": "pro", "summary": "auto"},
        )
        result = params.to_dict()
        assert "temperature" not in result
        assert "top_p" not in result
        assert result["reasoning"] == {"mode": "pro", "summary": "auto"}

    def test_pro_mode_with_effort_none_keeps_temperature(self):
        """Pro mode plus effort 'none' still accepts temperature/top_p (probed 2026-08-28)."""
        params = ResponseParameters(
            model="gpt-5.6-sol",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            temperature=0.7,
            top_p=0.9,
            reasoning={"effort": "none", "mode": "pro", "summary": "auto"},
        )
        result = params.to_dict()
        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9
        assert result["reasoning"]["mode"] == "pro"

    def test_verbosity_included_in_payload(self):
        """Test that verbosity is included in the text block when set."""
        params = ResponseParameters(
            model="gpt-5.4",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            verbosity="low",
        )
        result = params.to_dict()
        assert result["text"] == {"verbosity": "low"}

    def test_verbosity_omitted_when_not_set(self):
        """Test that text block is omitted when verbosity is not set."""
        params = ResponseParameters(
            model="gpt-5.4",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
        )
        result = params.to_dict()
        assert "text" not in result

    def test_previous_response_id(self):
        """Test that previous_response_id is included when set."""
        params = ResponseParameters(
            model="gpt-5.2",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Follow-up"}],
            previous_response_id="resp_abc123",
        )
        result = params.to_dict()
        assert result["previous_response_id"] == "resp_abc123"

    def test_input_with_image(self):
        """Test input with text and image content."""
        params = ResponseParameters(
            model="gpt-5.2",
            input=[
                {"type": INPUT_TEXT_TYPE, "text": "What's in this image?"},
                {
                    "type": INPUT_IMAGE_TYPE,
                    "image_url": "https://example.com/image.jpg",
                },
            ],
        )
        result = params.to_dict()
        assert len(result["input"]) == 2
        assert result["input"][0]["type"] == "input_text"
        assert result["input"][1]["type"] == "input_image"

    def test_discord_fields_excluded(self):
        """Test that Discord-specific fields are not included in to_dict."""
        params = ResponseParameters(
            model="gpt-5.2",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            conversation_starter="user123",
            conversation_id=123456,
            channel_id=789012,
            paused=True,
            response_id_history=["resp_1", "resp_2"],
            tool_names=["web_search"],
            mcp_preset_names=["github"],
            pending_mcp_approval={
                "approval_request_id": "mcpr_1",
                "request_response_id": "resp_pending",
                "server_label": "GitHub",
                "tool_name": "create_issue",
                "arguments": "{}",
                "intro_title": None,
                "intro_description": None,
                "attachment_url": None,
                "input_tokens": 10,
                "output_tokens": 5,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
                "tool_call_counts": {},
            },
        )
        result = params.to_dict()
        assert "conversation_starter" not in result
        assert "conversation_id" not in result
        assert "channel_id" not in result
        assert "paused" not in result
        assert "response_id_history" not in result
        assert "tool_names" not in result
        assert "mcp_preset_names" not in result
        assert "pending_mcp_approval" not in result

    def test_response_parameters_store_mcp_fields(self):
        params = ResponseParameters(
            model="gpt-5.4",
            input=[{"type": INPUT_TEXT_TYPE, "text": "Test"}],
            tools=[{"type": "web_search"}],
            tool_names=["web_search"],
            mcp_preset_names=["github", "gmail"],
        )

        assert params.tool_names == ["web_search"]
        assert params.mcp_preset_names == ["github", "gmail"]
        assert params.pending_mcp_approval is None

    def test_input_string_format(self):
        """Test that input can be a simple string."""
        params = ResponseParameters(
            model="gpt-5.2",
            input="Hello, world!",
        )
        result = params.to_dict()
        assert result["input"] == "Hello, world!"

    def test_input_list_format(self):
        """Test that input can be a list of content items for multimodal."""
        params = ResponseParameters(
            model="gpt-5.2",
            input=[
                {"type": INPUT_TEXT_TYPE, "text": "What's in this?"},
                {"type": INPUT_IMAGE_TYPE, "image_url": "https://example.com/img.jpg"},
            ],
        )
        result = params.to_dict()
        assert len(result["input"]) == 2

    def test_response_id_history_default_isolated(self):
        """Test that response_id_history list is isolated between instances."""
        params_one = ResponseParameters()
        params_one.response_id_history.append("resp_123")
        params_two = ResponseParameters()
        assert params_two.response_id_history == []
        assert params_one.response_id_history is not params_two.response_id_history

    def test_tools_default_empty(self):
        """Tools should default to an empty list and be omitted from payload."""
        params = ResponseParameters()
        assert params.tools == []
        assert "tools" not in params.to_dict()

    def test_tools_single_included_in_payload(self):
        """Tools should be included in API payload when configured."""
        params = ResponseParameters(tools=[TOOL_WEB_SEARCH])
        result = params.to_dict()
        assert "tools" in result
        assert result["tools"] == [TOOL_WEB_SEARCH]

    def test_tools_multiple_included_in_payload(self):
        """Multiple tools should be serialized in order."""
        params = ResponseParameters(tools=[TOOL_WEB_SEARCH, TOOL_CODE_INTERPRETER])
        result = params.to_dict()
        assert result["tools"] == [TOOL_WEB_SEARCH, TOOL_CODE_INTERPRETER]

    def test_tools_file_search_and_shell_included(self):
        """Additional tools should be serialized correctly."""
        params = ResponseParameters(tools=[TOOL_FILE_SEARCH, TOOL_SHELL])
        result = params.to_dict()
        assert result["tools"] == [TOOL_FILE_SEARCH, TOOL_SHELL]

    def test_tools_default_isolated_between_instances(self):
        """Default tools list should not be shared across instances."""
        params_one = ResponseParameters()
        params_one.tools.append(TOOL_WEB_SEARCH.copy())
        params_two = ResponseParameters()
        assert params_two.tools == []
        assert params_one.tools is not params_two.tools

    def test_context_management_always_present(self):
        """context_management with compaction should always be in to_dict output."""
        params = ResponseParameters()
        result = params.to_dict()
        assert result["context_management"] == CONTEXT_MANAGEMENT
        assert result["context_management"][0]["type"] == "compaction"
        assert result["context_management"][0]["compact_threshold"] == 200_000

    def test_prompt_cache_retention_always_present(self):
        """prompt_cache_retention should always be in to_dict output."""
        params = ResponseParameters()
        result = params.to_dict()
        assert result["prompt_cache_retention"] == PROMPT_CACHE_RETENTION
        assert result["prompt_cache_retention"] == "24h"


class TestImageGenerationParameters:
    def test_background_defaults_to_auto_and_transparent_forces_png(self):
        """`transparent` needs png/webp output (jpeg has no alpha); the bot saves .png."""
        default = ImageGenerationParameters(prompt="A cat").to_dict()
        assert default["background"] == "auto"
        assert "output_format" not in default

        transparent = ImageGenerationParameters(
            prompt="A cat", background=IMAGE_BACKGROUND_TRANSPARENT
        ).to_dict()
        assert transparent["background"] == "transparent"
        assert transparent["output_format"] == "png"

        opaque = ImageGenerationParameters(prompt="A cat", background="opaque").to_dict()
        assert opaque["background"] == "opaque"
        assert "output_format" not in opaque

        unset = ImageGenerationParameters(prompt="A cat", background=None).to_dict()
        assert "background" not in unset

    def test_to_dict(self):
        params = ImageGenerationParameters(
            prompt="A house in the woods",
            model="gpt-image-2.6-flare",
            n=1,
            quality="high",
            size="1024x1024",
        )
        result = params.to_dict()
        assert result["prompt"] == "A house in the woods"
        assert result["model"] == "gpt-image-2.6-flare"
        assert result["n"] == 1
        assert result["quality"] == "high"
        assert result["size"] == "1024x1024"

    def test_defaults(self):
        params = ImageGenerationParameters(prompt="Test prompt")
        result = params.to_dict()
        assert result["model"] == "gpt-image-2.6-sunburst"
        assert result["quality"] == "auto"
        assert result["size"] == "auto"
        assert result["n"] == 1

    def test_quality_auto(self):
        params = ImageGenerationParameters(
            prompt="Test prompt",
            model="gpt-image-2.6-flare",
            quality="auto",
        )
        result = params.to_dict()
        assert result["quality"] == "auto"

    def test_size_auto(self):
        params = ImageGenerationParameters(
            prompt="Test prompt",
            model="gpt-image-2.6-flare",
            size="auto",
        )
        result = params.to_dict()
        assert result["size"] == "auto"


class TestTextToSpeechParameters:
    def test_to_dict(self):
        params = TextToSpeechParameters(
            input="Hello, world!",
            model="gpt-4o-mini-tts",
            voice="alloy",
            response_format="mp3",
            speed=1.0,
        )
        result = params.to_dict()
        assert result["input"] == "Hello, world!"
        assert result["model"] == "gpt-4o-mini-tts"
        assert result["voice"] == "alloy"
        assert result["response_format"] == "mp3"
        assert result["speed"] == 1.0

    def test_standard_voice_preserved_for_tts(self):
        params = TextToSpeechParameters(input="Hi", model="tts-1", voice="echo")
        assert params.voice == "echo"
        assert params.instructions is None

    def test_invalid_voice_falls_back_to_default(self):
        params = TextToSpeechParameters(input="Hi", model="tts-1", voice="marin")
        assert params.voice == "coral"
        assert params.instructions is None

    def test_rich_model_retains_voice_and_instructions(self):
        params = TextToSpeechParameters(
            input="Hi",
            model="gpt-4o-mini-tts",
            voice="ash",
            instructions="whisper tone",
        )
        assert params.voice == "ash"
        assert params.instructions == "whisper tone"


class TestResearchParameters:
    def test_defaults(self):
        params = ResearchParameters(prompt="Test research")
        assert params.prompt == "Test research"
        assert params.model == "gpt-6.3-astra"
        assert params.file_search is False
        assert params.code_interpreter is False

    def test_to_dict_basic(self):
        params = ResearchParameters(prompt="What is quantum computing?")
        tools = [TOOL_WEB_SEARCH]
        result = params.to_dict(tools)
        assert result["model"] == "gpt-6.3-astra"
        assert result["input"] == "What is quantum computing?"
        assert result["tools"] == [TOOL_WEB_SEARCH]
        assert result["background"] is True

    def test_to_dict_with_multiple_tools(self):
        params = ResearchParameters(
            prompt="Analyze market data",
            model="gpt-5.5-pro",
            file_search=True,
            code_interpreter=True,
        )
        tools = [TOOL_WEB_SEARCH, TOOL_FILE_SEARCH, TOOL_CODE_INTERPRETER]
        result = params.to_dict(tools)
        assert result["model"] == "gpt-5.5-pro"
        assert len(result["tools"]) == 3
        assert result["background"] is True

    def test_deep_research_models_constant(self):
        assert DEEP_RESEARCH_MODELS == [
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

    def test_deep_research_models_have_pricing(self):
        for model in DEEP_RESEARCH_MODELS:
            assert model in MODEL_PRICING, f"Missing pricing for {model}"


class TestChunkText:
    def test_chunk_text(self):
        text = "This is a test."
        size = 4
        result = list(chunk_text(text, size))
        # The text is split into chunks of size 4
        assert result == [
            "This",
            " is ",
            "a te",
            "st.",
        ]

    def test_chunk_text_long(self):
        text = "This is a test. " * 64  # len(text) * 64 = 1024
        size = 1024
        result = list(chunk_text(text, size))
        assert len(result[0]) == size


class TestTruncateText:
    def test_truncate_short_text(self):
        """Text under max_length should be returned unchanged."""
        text = "Hello, world!"
        result = truncate_text(text, 100)
        assert result == "Hello, world!"

    def test_truncate_exact_length(self):
        """Text exactly at max_length should be returned unchanged."""
        text = "12345"
        result = truncate_text(text, 5)
        assert result == "12345"

    def test_truncate_long_text(self):
        """Text over max_length should be truncated with suffix."""
        text = "This is a very long string that needs truncation"
        result = truncate_text(text, 10)
        assert result == "This is a ..."
        assert len(result) == 13  # 10 + len("...")

    def test_truncate_none(self):
        """None input should return None."""
        result = truncate_text(None, 100)
        assert result is None

    def test_truncate_custom_suffix(self):
        """Custom suffix should be used when truncating."""
        text = "This is a long string"
        result = truncate_text(text, 10, suffix="[...]")
        assert result == "This is a [...]"

    def test_truncate_empty_suffix(self):
        """Empty suffix should truncate without adding anything."""
        text = "Hello, world!"
        result = truncate_text(text, 5, suffix="")
        assert result == "Hello"

    def test_truncate_embed_prompt_limit(self):
        """Test with actual embed prompt limit (2000 chars)."""
        long_prompt = "x" * 2500
        result = truncate_text(long_prompt, 2000)
        assert len(result) == 2003  # 2000 + len("...")
        assert result.endswith("...") is True

    def test_truncate_embed_response_limit(self):
        """Test with actual embed response limit (3500 chars)."""
        long_response = "y" * 4000
        result = truncate_text(long_response, 3500)
        assert len(result) == 3503  # 3500 + len("...")
        assert result.endswith("...") is True


class TestBuildAttachmentContentBlock:
    def test_image_png(self):
        result = build_attachment_content_block("image/png", "https://cdn.example.com/photo.png")
        assert result["type"] == INPUT_IMAGE_TYPE
        assert result["image_url"] == "https://cdn.example.com/photo.png"

    def test_image_jpeg(self):
        result = build_attachment_content_block("image/jpeg", "https://cdn.example.com/photo.jpg")
        assert result["type"] == INPUT_IMAGE_TYPE

    def test_image_gif(self):
        result = build_attachment_content_block("image/gif", "https://cdn.example.com/anim.gif")
        assert result["type"] == INPUT_IMAGE_TYPE

    def test_image_webp(self):
        result = build_attachment_content_block("image/webp", "https://cdn.example.com/photo.webp")
        assert result["type"] == INPUT_IMAGE_TYPE

    def test_pdf_file(self):
        result = build_attachment_content_block(
            "application/pdf", "https://cdn.example.com/report.pdf"
        )
        assert result["type"] == INPUT_FILE_TYPE
        assert result["file_url"] == "https://cdn.example.com/report.pdf"

    def test_docx_file(self):
        result = build_attachment_content_block(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "https://cdn.example.com/doc.docx",
        )
        assert result["type"] == INPUT_FILE_TYPE
        assert result["file_url"] == "https://cdn.example.com/doc.docx"

    def test_csv_file(self):
        result = build_attachment_content_block("text/csv", "https://cdn.example.com/data.csv")
        assert result["type"] == INPUT_FILE_TYPE

    def test_text_plain(self):
        result = build_attachment_content_block("text/plain", "https://cdn.example.com/notes.txt")
        assert result["type"] == INPUT_FILE_TYPE

    def test_none_content_type(self):
        """Unknown/missing content type should default to input_file."""
        result = build_attachment_content_block(None, "https://cdn.example.com/mystery")
        assert result["type"] == INPUT_FILE_TYPE

    def test_content_type_with_charset(self):
        """Content types with parameters like charset should still match."""
        result = build_attachment_content_block(
            "image/png; charset=utf-8", "https://cdn.example.com/photo.png"
        )
        assert result["type"] == INPUT_IMAGE_TYPE


class TestModelPricing:
    CHAT_MODELS: ClassVar[list[str]] = [
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.4-pro",
        "gpt-5.4",
        "gpt-5.3-chat-latest",
        "gpt-5.2-pro",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-5-pro",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.5-pro",
        "gpt-5.5",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "o4-mini",
        "o3-pro",
        "o3",
        "o3-mini",
        "o1-pro",
        "o1",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
    ]

    def test_all_chat_models_have_pricing(self):
        for model in self.CHAT_MODELS:
            assert model in MODEL_PRICING, f"Missing pricing for {model}"

    def test_pricing_values_positive(self):
        for model, (inp, out) in MODEL_PRICING.items():
            assert inp > 0, f"{model} input price must be positive"
            assert out > 0, f"{model} output price must be positive"

    def test_output_price_gte_input_price(self):
        for model, (inp, out) in MODEL_PRICING.items():
            assert out >= inp, f"{model} output should be >= input price"

    def test_calculate_cost_known_model(self):
        cost = calculate_cost("gpt-4o", 1_000_000, 1_000_000)
        assert cost == pytest.approx(12.50)  # 2.50 + 10.00

    def test_calculate_cost_zero_tokens(self):
        cost = calculate_cost("gpt-4o", 0, 0)
        assert cost == 0.0

    def test_calculate_cost_unknown_model_uses_default(self):
        cost = calculate_cost("unknown-model", 1_000_000, 1_000_000)
        assert cost == pytest.approx(12.50)  # default (2.50, 10.00)

    def test_calculate_cost_small_tokens(self):
        cost = calculate_cost("gpt-4.1-nano", 100, 50)
        expected = (100 / 1_000_000) * 0.10 + (50 / 1_000_000) * 0.40
        assert cost == pytest.approx(expected)

    def test_calculate_cost_cached_explicit_rate(self):
        """gpt-5.6 bills cached input at its declared rate (10%), not the 50% fallback.

        Prompts stay under the 272K long-context threshold here so the base tier applies;
        the tier itself is covered by the test_long_context_tier_* cases.
        """
        cost = calculate_cost("gpt-5.6-sol", 200_000, 0, cached_tokens=200_000)
        assert cost == pytest.approx(0.10)  # 200k @ $0.50/M

    def test_calculate_cost_cache_write_surcharge(self):
        """GPT-5.6 bills cache-write tokens at cache_write_per_million (1.25x input)."""
        cost = calculate_cost("gpt-5.6-sol", 200_000, 0, cache_write_tokens=200_000)
        assert cost == pytest.approx(1.25)  # 200k @ $6.25/M

    def test_calculate_cost_cache_write_splits_ordinary_input(self):
        """ordinary input = input - cached - cache_write, each slice at its own rate."""
        cost = calculate_cost(
            "gpt-5.6-sol", 250_000, 0, cached_tokens=100_000, cache_write_tokens=25_000
        )
        # 125k ordinary @ 5.00 + 100k cached @ 0.50 + 25k written @ 6.25
        assert cost == pytest.approx(0.625 + 0.05 + 0.15625)

    def test_calculate_cost_cache_write_no_surcharge_without_declared_rate(self):
        """Rows without cache_write_per_million bill cache-write tokens as ordinary input."""
        assert "gpt-5.4" not in CACHE_WRITE_PRICING
        cost = calculate_cost("gpt-5.4", 1_000_000, 0, cache_write_tokens=1_000_000)
        assert cost == pytest.approx(calculate_cost("gpt-5.4", 1_000_000, 0))

    def test_calculate_cost_ordinary_input_never_negative(self):
        cost = calculate_cost("gpt-5.6-sol", 100, 0, cached_tokens=100, cache_write_tokens=100)
        assert cost == pytest.approx((100 / 1_000_000) * 0.50 + (100 / 1_000_000) * 6.25)

    def test_gpt_5_6_cache_write_rates_are_125_percent_of_input(self):
        """Every gpt-6 / gpt-5.6 row declares cache_write_per_million == 1.25x its input rate.

        The pricing table's "Cache writes" column prints a value only for the GPT-6 and
        GPT-5.6 rows (every other row prints "-"), so the declared set must be exactly those
        rows: a stray declaration elsewhere would add a surcharge the vendor does not
        charge, and a missing one would under-bill first-turn writes.
        """
        gpt_5_6_rows = {model for model in MODEL_PRICING if model.startswith(("gpt-6", "gpt-5.6"))}
        assert gpt_5_6_rows, "no gpt-6 / gpt-5.6 rows in pricing.yaml"
        assert set(CACHE_WRITE_PRICING) == gpt_5_6_rows
        for model in sorted(gpt_5_6_rows):
            input_price = MODEL_PRICING[model][0]
            assert CACHE_WRITE_PRICING[model] == pytest.approx(input_price * 1.25), (
                f"{model} cache-write rate should be 125% of ${input_price}/M input"
            )

    def test_long_context_tier_not_applied_below_threshold(self):
        """272,000 prompt tokens is still the short tier (gpt-5.6-sol bills $5/M)."""
        assert calculate_cost("gpt-5.6-sol", 272_000, 0) == pytest.approx(272_000 / 1e6 * 5.00)

    def test_long_context_tier_bills_every_bucket_at_the_tier_rate(self):
        """At 272,001 prompt tokens the WHOLE request moves to the tier — input $10,
        cached $1.00, cache writes $12.50, output $45 on gpt-5.6-sol — not just the overflow."""
        cost = calculate_cost(
            "gpt-5.6-sol", 272_001, 1_000, cached_tokens=100_000, cache_write_tokens=50_000
        )
        ordinary = 272_001 - 100_000 - 50_000
        expected = (
            ordinary / 1e6 * 10.00
            + 100_000 / 1e6 * 1.00
            + 50_000 / 1e6 * 12.50
            + 1_000 / 1e6 * 45.00
        )
        assert cost == pytest.approx(expected)
        # One token shorter and every bucket bills the base tier.
        short = calculate_cost(
            "gpt-5.6-sol", 272_000, 1_000, cached_tokens=100_000, cache_write_tokens=50_000
        )
        assert short == pytest.approx(
            (272_000 - 150_000) / 1e6 * 5.00
            + 100_000 / 1e6 * 0.50
            + 50_000 / 1e6 * 6.25
            + 1_000 / 1e6 * 30.00
        )

    def test_long_context_tier_without_cached_rate_falls_back_to_half_tier_input(self):
        """gpt-5.5-pro publishes no cached rate at either tier: 50% of the TIER input ($30)."""
        cost = calculate_cost("gpt-5.5-pro", 300_000, 0, cached_tokens=300_000)
        assert cost == pytest.approx(300_000 / 1e6 * 30.00)

    def test_flat_rows_ignore_prompt_size(self):
        """Models without a long_context block bill the same rate at any prompt size."""
        assert calculate_cost("gpt-5.2", 1_000_000, 0) == pytest.approx(1.75)

    def test_fast_tier_bills_every_bucket_at_the_fast_rate(self):
        """Sol under Fast mode: $10 in / $1.00 cached / $12.50 cache-write / $60 out per 1M
        (a prompt below the 272K long-context threshold, so standard is the base rate)."""
        cost = calculate_cost("gpt-5.6-sol", 200_000, 10_000, 50_000, 20_000, service_tier="fast")
        # 130k ordinary input @10 + 50k cached @1 + 20k cache-write @12.5 + 10k out @60
        assert cost == pytest.approx(1.30 + 0.05 + 0.25 + 0.60)
        standard = calculate_cost("gpt-5.6-sol", 200_000, 10_000, 50_000, 20_000)
        assert cost == pytest.approx(2 * standard)

    def test_fast_tier_honours_the_priority_alias_the_response_reports(self):
        # 100K tokens stays below Luna's fast long-context threshold (272K).
        fast = calculate_cost("gpt-5.6-luna", 100_000, 0, service_tier="fast")
        priority = calculate_cost("gpt-5.6-luna", 100_000, 0, service_tier="priority")
        assert fast == priority == pytest.approx(0.04)
        assert {"fast", "priority"} == FAST_SERVICE_TIERS

    def test_other_service_tiers_bill_standard(self):
        standard = calculate_cost("gpt-5.6-sol", 1_000_000, 0)
        for tier in (None, "default", "auto", "flex", "scale", "ultrafast"):
            assert calculate_cost("gpt-5.6-sol", 1_000_000, 0, service_tier=tier) == standard

    def test_fast_tier_without_a_fast_row_falls_back_to_standard(self):
        standard = calculate_cost("gpt-5.5-pro", 1_000_000, 0)
        assert calculate_cost("gpt-5.5-pro", 1_000_000, 0, service_tier="priority") == standard

    def test_fast_tier_uses_the_fast_long_context_tier_where_published(self):
        """The Fast tab prices >272K prompts at 2x the long-context rates for the GPT-5.6
        trio and GPT-6 Astra, so a fast long prompt bills that tier, not the flat fast rate
        and not the standard long-context tier."""
        cost = calculate_cost("gpt-5.6-sol", 300_000, 1_000, service_tier="priority")
        assert cost == pytest.approx(300_000 / 1_000_000 * 20.00 + 1_000 / 1_000_000 * 90.00)
        assert calculate_cost("gpt-5.6-sol", 272_000, 0, service_tier="fast") == pytest.approx(
            272_000 / 1_000_000 * 10.00
        )

    def test_fast_tier_stays_flat_without_a_fast_long_context_tier(self):
        """Models whose fast row publishes no long-context split bill the flat fast rate."""
        cost = calculate_cost("gpt-5.5", 300_000, 0, service_tier="priority")
        assert cost == pytest.approx(300_000 / 1_000_000 * 12.50)

    def test_fast_tier_without_cached_rate_falls_back_to_half_fast_input(self):
        tier_without_cached = {
            "input_per_million": 10.0,
            "output_per_million": 20.0,
            "cached_input_per_million": None,
            "cache_write_per_million": None,
        }
        with patch.dict("discord_openai.util.FAST_TIER_PRICING", {"gpt-5": tier_without_cached}):
            cost = calculate_cost("gpt-5", 1_000_000, 0, 400_000, 100_000, service_tier="fast")
        # 500k @10 + 400k cached @5 + 100k cache-write @10 (no surcharge without a rate)
        assert cost == pytest.approx(5.0 + 2.0 + 1.0)

    def test_calculate_cost_cached_fallback_rate(self):
        """Models with no published cached rate keep the historical 50% rule.

        Must use a model in NO_PUBLISHED_CACHED_RATE — anything that declares a
        rate exercises the lookup, not the fallback.
        """
        cost = calculate_cost("gpt-4", 1_000_000, 0, cached_tokens=1_000_000)
        assert cost == pytest.approx(15.00)  # 50% of 30.00

    # OpenAI's published cached-input discount varies by generation, so the 50%
    # fallback in calculate_cost() is wrong for most of the catalog. Anything not
    # listed here MUST declare cached_input_per_million in pricing.yaml. Verified
    # against the official pricing page 2026-08-18.
    CACHED_DISCOUNT_BY_MODEL: ClassVar[dict[str, float]] = {
        # gpt-5 family and newer: 90% off
        "gpt-6.3-astra": 0.05,
        "gpt-6.2-astra": 0.05,  # cache reads are 0.05x of the uncached input rate
        "gpt-6.2-sol": 0.05,
        "gpt-6-astra": 0.10,
        "gpt-6.1-sol": 0.05,  # model page: "5% of the uncached input token rate"
        "gpt-6.1-terra": 0.05,
        "gpt-6-sol": 0.10,
        "gpt-6-luna": 0.10,
        "gpt-5.6-sol": 0.10,
        "gpt-5.6-terra": 0.10,
        "gpt-5.6-luna": 0.10,
        "gpt-5.5": 0.10,
        "gpt-5.4": 0.10,
        "gpt-5.4-mini": 0.10,
        "gpt-5.4-nano": 0.10,
        "gpt-5.3-chat-latest": 0.10,  # retired 2026-08-10; row kept for historical costing
        "gpt-5.2": 0.10,
        "gpt-5.1": 0.10,
        "gpt-5": 0.10,
        "gpt-5-mini": 0.10,
        "gpt-5-nano": 0.10,
        # gpt-4.1 / o3 / o4-mini generation: 75% off
        "gpt-4.1": 0.25,
        "gpt-4.1-mini": 0.25,
        "gpt-4.1-nano": 0.25,
        "o3": 0.25,
        "o4-mini": 0.25,
        # gpt-4o / o1 / o3-mini generation: 50% off
        "o3-mini": 0.50,
        "o1": 0.50,
        "gpt-4o": 0.50,
        "gpt-4o-mini": 0.50,
    }

    # Models that genuinely publish no cached price (Pro tiers and legacy ids),
    # plus retired ids retained only so historical conversations still cost
    # correctly. These are the ONLY models allowed to reach the 50% fallback.
    NO_PUBLISHED_CACHED_RATE: ClassVar[set[str]] = {
        "gpt-5.5-pro",
        "gpt-5.4-pro",
        "gpt-5.2-pro",
        "gpt-5-pro",
        "o3-pro",
        "o1-pro",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
    }

    def test_declared_cached_rates_match_published(self):
        for model, discount in self.CACHED_DISCOUNT_BY_MODEL.items():
            assert model in CACHED_INPUT_PRICING, (
                f"{model} is missing cached_input_per_million; the 50% fallback misbills it"
            )
            input_price = MODEL_PRICING[model][0]
            assert CACHED_INPUT_PRICING[model] == pytest.approx(input_price * discount), (
                f"{model} cached rate should be {discount:.0%} of ${input_price}/M input"
            )

    def test_every_model_declares_or_is_exempt(self):
        """No model may silently rely on the 50% fallback without being vetted."""
        unaccounted = (
            set(MODEL_PRICING) - set(self.CACHED_DISCOUNT_BY_MODEL) - self.NO_PUBLISHED_CACHED_RATE
        )
        assert not unaccounted, (
            f"{sorted(unaccounted)} neither declare a cached rate nor are listed as "
            "having none published — check the pricing page and update pricing.yaml"
        )


class TestGpt62CostVectors:
    """Literal dollar amounts for GPT-6.3 Astra and the GPT-6.2 models, worked by hand from
    the pricing page
    (per 1M tokens: input / cached / cache write / output). They deliberately avoid the
    code's own formula so a wrong rate or a wrong tier choice fails here."""

    # (model, input, output, cached, cache_write, service_tier, expected dollars)
    VECTORS: ClassVar[list[tuple[str, int, int, int, int, str | None, float]]] = [
        # GPT-6.3 Astra has the GPT-6.2 Astra rates.
        # 60k ordinary $0.48 + 100k cached $0.04 + 40k written $0.40 + 10k output $0.40
        ("gpt-6.3-astra", 200_000, 10_000, 100_000, 40_000, None, 1.32),
        # long context: 150k ordinary $2.40 + 100k cached $0.08 + 50k written $1.00 + 1k $0.06
        ("gpt-6.3-astra", 300_000, 1_000, 100_000, 50_000, None, 3.54),
        # fast: 50k ordinary $0.80 + 40k cached $0.032 + 10k written $0.20 + 10k output $0.80
        ("gpt-6.3-astra", 100_000, 10_000, 40_000, 10_000, "fast", 1.832),
        # fast long context: 150k $4.80 + 100k cached $0.16 + 50k written $2.00 + 1k $0.12
        ("gpt-6.3-astra", 300_000, 1_000, 100_000, 50_000, "fast", 7.08),
        # Astra standard $8 / $0.40 / $10 / $40
        # 200k input $1.60 + 100k output $4.00
        ("gpt-6.2-astra", 200_000, 100_000, 0, 0, None, 5.60),
        ("gpt-6.2-astra", 200_000, 0, 200_000, 0, None, 0.08),
        ("gpt-6.2-astra", 200_000, 0, 0, 200_000, None, 2.00),
        # 60k ordinary $0.48 + 100k cached $0.04 + 40k written $0.40 + 10k output $0.40
        ("gpt-6.2-astra", 200_000, 10_000, 100_000, 40_000, None, 1.32),
        # Astra long context (>272K) $16 / $0.80 / $20 / $60:
        # 150k ordinary $2.40 + 100k cached $0.08 + 50k written $1.00 + 1k output $0.06
        ("gpt-6.2-astra", 300_000, 1_000, 100_000, 50_000, None, 3.54),
        # Astra fast $16 / $0.80 / $20 / $80:
        # 50k ordinary $0.80 + 40k cached $0.032 + 10k written $0.20 + 10k output $0.80
        ("gpt-6.2-astra", 100_000, 10_000, 40_000, 10_000, "fast", 1.832),
        # Astra fast long context $32 / $1.60 / $40 / $120:
        # 150k ordinary $4.80 + 100k cached $0.16 + 50k written $2.00 + 1k output $0.12
        ("gpt-6.2-astra", 300_000, 1_000, 100_000, 50_000, "priority", 7.08),
        # Sol standard $2 / $0.10 / $2.50 / $10
        # 200k input $0.40 + 100k output $1.00
        ("gpt-6.2-sol", 200_000, 100_000, 0, 0, None, 1.40),
        ("gpt-6.2-sol", 200_000, 0, 200_000, 0, None, 0.02),
        ("gpt-6.2-sol", 200_000, 0, 0, 200_000, None, 0.50),
        # 60k ordinary $0.12 + 100k cached $0.01 + 40k written $0.10 + 10k output $0.10
        ("gpt-6.2-sol", 200_000, 10_000, 100_000, 40_000, None, 0.33),
        # Sol long context $4 / $0.20 / $5 / $15:
        # 150k ordinary $0.60 + 100k cached $0.02 + 50k written $0.25 + 1k output $0.015
        ("gpt-6.2-sol", 300_000, 1_000, 100_000, 50_000, None, 0.885),
        # Sol fast $4 / $0.20 / $5 / $20:
        # 50k ordinary $0.20 + 40k cached $0.008 + 10k written $0.05 + 10k output $0.20
        ("gpt-6.2-sol", 100_000, 10_000, 40_000, 10_000, "fast", 0.458),
        # Sol fast long context $8 / $0.40 / $10 / $30:
        # 150k ordinary $1.20 + 100k cached $0.04 + 50k written $0.50 + 1k output $0.03
        ("gpt-6.2-sol", 300_000, 1_000, 100_000, 50_000, "priority", 1.77),
    ]

    @pytest.mark.parametrize(
        "model,input_tokens,output_tokens,cached,cache_write,service_tier,expected", VECTORS
    )
    def test_cost_matches_hand_worked_vector(
        self, model, input_tokens, output_tokens, cached, cache_write, service_tier, expected
    ):
        cost = calculate_cost(
            model,
            input_tokens,
            output_tokens,
            cached_tokens=cached,
            cache_write_tokens=cache_write,
            service_tier=service_tier,
        )
        assert cost == pytest.approx(expected, abs=1e-9)

    def test_long_context_starts_at_272001_input_tokens(self):
        assert calculate_cost("gpt-6.2-astra", 272_000, 0) == pytest.approx(2.176)  # 272k @ $8
        assert calculate_cost("gpt-6.2-astra", 272_001, 0) == pytest.approx(4.352016)  # @ $16
        assert calculate_cost("gpt-6.2-sol", 272_000, 0) == pytest.approx(0.544)  # 272k @ $2
        assert calculate_cost("gpt-6.2-sol", 272_001, 0) == pytest.approx(1.088004)  # @ $4

    def test_ultrafast_is_not_priced_and_bills_standard(self):
        assert calculate_cost("gpt-6.2-astra", 200_000, 0, service_tier="ultrafast") == (
            pytest.approx(1.60)
        )
        assert calculate_cost("gpt-6.2-sol", 200_000, 0, service_tier="ultrafast") == (
            pytest.approx(0.40)
        )


class TestImagePricing:
    IMAGE_MODELS: ClassVar[list[str]] = [
        "gpt-image-2",
        "gpt-image-1.5",
        "gpt-image-1",
        "gpt-image-1-mini",
    ]
    QUALITIES: ClassVar[list[str]] = ["low", "medium", "high"]
    SIZES: ClassVar[list[str]] = ["1024x1024", "1024x1536", "1536x1024"]

    def test_all_combos_have_pricing(self):
        for model in self.IMAGE_MODELS:
            for quality in self.QUALITIES:
                for size in self.SIZES:
                    assert (model, quality, size) in IMAGE_PRICING, (
                        f"Missing pricing for ({model}, {quality}, {size})"
                    )

    def test_all_models_have_default(self):
        for model in self.IMAGE_MODELS:
            assert model in IMAGE_PRICING_DEFAULTS

    def test_pricing_values_positive(self):
        for key, price in IMAGE_PRICING.items():
            assert price > 0, f"{key} price must be positive"

    def test_calculate_known_combo(self):
        cost = calculate_image_cost("gpt-image-1.5", "high", "1024x1024")
        assert cost == pytest.approx(0.133)

    def test_calculate_auto_uses_default(self):
        cost = calculate_image_cost("gpt-image-1.5", "auto", "auto")
        assert cost == pytest.approx(IMAGE_PRICING_DEFAULTS["gpt-image-1.5"])

    def test_calculate_multiple_images(self):
        cost = calculate_image_cost("gpt-image-1-mini", "low", "1024x1024", n=3)
        assert cost == pytest.approx(0.005 * 3)

    def test_calculate_unknown_model_uses_fallback(self):
        cost = calculate_image_cost("unknown-model", "high", "1024x1024")
        assert cost == pytest.approx(0.034)  # global default


class TestTtsPricing:
    def test_all_models_have_pricing(self):
        for model in ["tts-1", "tts-1-hd", "gpt-4o-mini-tts"]:
            assert model in TTS_PRICING_PER_CHAR

    def test_calculate_known_model(self):
        cost = calculate_tts_cost("tts-1", 1_000_000)
        assert cost == pytest.approx(15.00)

    def test_calculate_tts_hd(self):
        cost = calculate_tts_cost("tts-1-hd", 1_000_000)
        assert cost == pytest.approx(30.00)

    def test_calculate_unknown_model(self):
        cost = calculate_tts_cost("unknown-tts", 1_000_000)
        assert cost == pytest.approx(15.00)  # default fallback

    def test_zero_characters(self):
        cost = calculate_tts_cost("tts-1", 0)
        assert cost == 0.0


class TestSttPricing:
    def test_all_models_have_pricing(self):
        for model in [
            "gpt-transcribe",
            "gpt-4o-transcribe",
            "gpt-4o-transcribe-diarize",
            "gpt-4o-mini-transcribe",
            "whisper-1",
        ]:
            assert model in STT_PRICING_PER_MINUTE

    def test_calculate_one_minute(self):
        cost = calculate_stt_cost("whisper-1", 60.0)
        assert cost == pytest.approx(0.006)

    def test_calculate_mini_transcribe(self):
        cost = calculate_stt_cost("gpt-4o-mini-transcribe", 120.0)
        assert cost == pytest.approx(0.006)  # $0.003/min * 2 min

    def test_zero_duration(self):
        cost = calculate_stt_cost("whisper-1", 0.0)
        assert cost == 0.0

    def test_estimate_duration_mp3(self):
        # 128kbps = 16000 bytes/sec, so 160000 bytes = 10 seconds
        duration = estimate_audio_duration_seconds(160_000, "audio.mp3")
        assert duration == pytest.approx(10.0)

    def test_estimate_duration_wav(self):
        # WAV ~88000 bytes/sec, so 880000 bytes = 10 seconds
        duration = estimate_audio_duration_seconds(880_000, "audio.wav")
        assert duration == pytest.approx(10.0)

    def test_estimate_duration_unknown_ext(self):
        # Falls back to compressed rate
        duration = estimate_audio_duration_seconds(160_000, "audio.ogg")
        assert duration == pytest.approx(10.0)


class TestFormatOpenAIError:
    def test_format_openai_error_api_error(self):
        class DummyStatusError(APIError):
            def __init__(self, response_body):
                request = httpx2.Request("POST", "https://api.example.com/test")
                super().__init__("Error code: 400", request, body=response_body)
                self.status_code = 400

        body = {
            "error": {
                "message": "Unsupported file format mov",
                "type": "invalid_request_error",
                "param": "file",
                "code": "unsupported_value",
            }
        }

        error = DummyStatusError(body)
        formatted = format_openai_error(error)
        expected = "\n".join(
            [
                "Unsupported file format mov",
                "",
                "Status: 400",
                "Error: DummyStatusError",
                "Type: invalid_request_error",
                "Code: unsupported_value",
                "Param: file",
            ]
        )
        assert formatted == expected

    def test_format_openai_error_generic_response(self):
        class DummyResponse:  # pragma: no cover - simple stand-in for http response
            def __init__(self):
                self.status_code = 403
                self.text = "Forbidden"

            def json(self):
                raise ValueError("No JSON available")

        class DummyException(Exception):
            def __init__(self, response):
                super().__init__("Request failed")
                self.response = response

        error = DummyException(DummyResponse())
        formatted = format_openai_error(error)
        expected = "\n".join(
            [
                "Forbidden",
                "",
                "Status: 403",
                "Error: DummyException",
            ]
        )
        assert formatted == expected


class TestSafetyIdentifier:
    USER_ID = 1234567890123456789
    SECRET_KEY = b"operator-secret"

    def _identifier(self, monkeypatch, user_id: int, key: bytes | None) -> str | None:
        monkeypatch.setattr("discord_openai.util.SAFETY_IDENTIFIER_KEY", key)
        return build_safety_identifier(user_id)

    def test_is_64_lowercase_hex_chars(self, monkeypatch):
        result = self._identifier(monkeypatch, self.USER_ID, self.SECRET_KEY)
        assert result is not None
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result) is True

    def test_is_hmac_sha256_of_the_decimal_user_id(self, monkeypatch):
        expected = hmac.new(self.SECRET_KEY, str(self.USER_ID).encode(), hashlib.sha256).hexdigest()
        assert self._identifier(monkeypatch, self.USER_ID, self.SECRET_KEY) == expected

    def test_deterministic_per_user_and_key(self, monkeypatch):
        first = self._identifier(monkeypatch, self.USER_ID, self.SECRET_KEY)
        second = self._identifier(monkeypatch, self.USER_ID, self.SECRET_KEY)
        assert first == second

    def test_differs_across_users(self, monkeypatch):
        first = self._identifier(monkeypatch, 1, self.SECRET_KEY)
        second = self._identifier(monkeypatch, 2, self.SECRET_KEY)
        assert first != second

    def test_differs_across_keys(self, monkeypatch):
        first = self._identifier(monkeypatch, self.USER_ID, b"secret-a")
        second = self._identifier(monkeypatch, self.USER_ID, b"secret-b")
        assert first != second

    def test_does_not_expose_the_raw_or_unkeyed_id(self, monkeypatch):
        result = self._identifier(monkeypatch, self.USER_ID, self.SECRET_KEY)
        assert result is not None
        unkeyed = hashlib.sha256(str(self.USER_ID).encode()).hexdigest()
        assert result != str(self.USER_ID)
        assert result != format(self.USER_ID, "x")
        assert result != unkeyed
        assert not unkeyed.startswith(result[:16])
        assert str(self.USER_ID) not in result
        assert format(self.USER_ID, "x") not in result

    def test_no_identifier_without_a_key(self, monkeypatch):
        assert self._identifier(monkeypatch, self.USER_ID, None) is None


class TestDeriveSafetyIdentifierKey:
    def test_secret_overrides_bot_token(self):
        key = derive_safety_identifier_key("operator-secret", "discord-token")
        assert key == b"operator-secret"

    def test_secret_is_utf8_encoded(self):
        assert derive_safety_identifier_key("s\u00e9cret", None) == "s\u00e9cret".encode()

    def test_falls_back_to_a_key_derived_from_the_bot_token(self):
        expected = hmac.new(b"discord-token", b"safety-identifier-v1", hashlib.sha256).digest()
        assert SAFETY_IDENTIFIER_KEY_LABEL == b"safety-identifier-v1"
        assert derive_safety_identifier_key(None, "discord-token") == expected
        assert derive_safety_identifier_key("", "discord-token") == expected

    def test_bot_token_fallback_is_not_the_raw_token(self):
        assert derive_safety_identifier_key(None, "discord-token") != b"discord-token"

    def test_different_bot_tokens_give_different_keys(self):
        assert derive_safety_identifier_key(None, "token-a") != derive_safety_identifier_key(
            None, "token-b"
        )

    def test_no_key_without_secret_or_bot_token(self):
        assert derive_safety_identifier_key(None, None) is None
        assert derive_safety_identifier_key("", "") is None

    @pytest.mark.parametrize(
        ("secret", "bot_token", "expected"),
        [
            pytest.param(
                None,
                "tok",
                "e4c4e9a56e63186621396e88847c96bf5ebd4caae31c5b1097c7933eb939c85e",
                id="bot-token-fallback",
            ),
            pytest.param(
                "shared-secret",
                "tok",
                "1f4ae57d70d012644d5b186e086ba1651888e8dbb7cc311b6f9fefee5dc8862f",
                id="secret-set",
            ),
        ],
    )
    def test_fixed_vectors_shared_with_sibling_bots(self, monkeypatch, secret, bot_token, expected):
        """The same literal values discord-claude, discord-openrouter and discord-grok
        produce for user 111222333, so a change to how the key or the user ID is
        encoded fails here instead of giving one user different values per bot."""
        key = derive_safety_identifier_key(secret, bot_token)
        monkeypatch.setattr("discord_openai.util.SAFETY_IDENTIFIER_KEY", key)
        assert build_safety_identifier(111222333) == expected

    def test_module_key_uses_the_secret_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("SAFETY_IDENTIFIER_SECRET", "env-secret")
        with _fresh_util_module(monkeypatch) as util:
            assert util.SAFETY_IDENTIFIER_KEY == b"env-secret"

    def test_module_key_falls_back_to_bot_token_from_the_environment(self, monkeypatch):
        monkeypatch.delenv("SAFETY_IDENTIFIER_SECRET", raising=False)
        monkeypatch.setenv("BOT_TOKEN", "env-bot-token")
        expected = derive_safety_identifier_key(None, "env-bot-token")
        with _fresh_util_module(monkeypatch) as util:
            assert expected == util.SAFETY_IDENTIFIER_KEY

    def test_module_sends_no_identifier_without_either_env_var(self, monkeypatch):
        monkeypatch.delenv("SAFETY_IDENTIFIER_SECRET", raising=False)
        monkeypatch.delenv("BOT_TOKEN", raising=False)
        with _fresh_util_module(monkeypatch) as util:
            assert util.SAFETY_IDENTIFIER_KEY is None
            assert util.build_safety_identifier(123) is None


@contextmanager
def _fresh_util_module(monkeypatch):
    """Import discord_openai.config.auth and discord_openai.util again from the env."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_, **__: None)
    # Keep the package attributes pointing at the original modules after the test.
    monkeypatch.setattr(discord_openai.config, "auth", discord_openai.config.auth)
    monkeypatch.setattr(discord_openai, "util", discord_openai.util)
    names = ("discord_openai.config.auth", "discord_openai.util")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    for name in names:
        sys.modules.pop(name, None)
    try:
        importlib.import_module("discord_openai.config.auth")
        yield importlib.import_module("discord_openai.util")
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class TestCalculateToolCost:
    def test_single_web_search(self):
        cost = calculate_tool_cost({"web_search": 1})
        assert cost == pytest.approx(0.01)

    def test_multiple_web_searches(self):
        cost = calculate_tool_cost({"web_search": 5})
        assert cost == pytest.approx(0.05)

    def test_code_interpreter(self):
        cost = calculate_tool_cost({"code_interpreter": 1})
        assert cost == pytest.approx(0.03)

    def test_file_search(self):
        cost = calculate_tool_cost({"file_search": 1})
        assert cost == pytest.approx(0.0025)

    def test_shell(self):
        cost = calculate_tool_cost({"shell": 1})
        assert cost == pytest.approx(0.03)

    def test_mixed_tools(self):
        cost = calculate_tool_cost({"web_search": 3, "code_interpreter": 1})
        assert cost == pytest.approx(0.03 + 0.03)

    def test_empty_dict(self):
        cost = calculate_tool_cost({})
        assert cost == 0.0

    def test_unknown_tool_is_free(self):
        cost = calculate_tool_cost({"unknown_tool": 10})
        assert cost == 0.0

    def test_unknown_tool_mixed_with_known(self):
        cost = calculate_tool_cost({"web_search": 1, "some_future_tool": 5})
        assert cost == pytest.approx(0.01)


class TestExtractUsage:
    def test_full_usage(self):
        response = MagicMock()
        response.usage.input_tokens = 100
        response.usage.output_tokens = 200
        response.usage.input_tokens_details.cached_tokens = 50
        response.usage.input_tokens_details.cache_write_tokens = 20
        response.usage.output_tokens_details.reasoning_tokens = 30
        result = extract_usage(response)
        assert result["input_tokens"] == 100
        assert result["output_tokens"] == 200
        assert result["cached_tokens"] == 50
        assert result["cache_write_tokens"] == 20
        assert result["reasoning_tokens"] == 30

    def test_no_usage_attribute(self):
        response = object()  # no 'usage' attribute
        result = extract_usage(response)
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0
        assert result["cached_tokens"] == 0
        assert result["cache_write_tokens"] == 0
        assert result["reasoning_tokens"] == 0

    def test_none_token_values_default_to_zero(self):
        response = MagicMock()
        response.usage.input_tokens = None
        response.usage.output_tokens = None
        response.usage.input_tokens_details.cached_tokens = None
        response.usage.input_tokens_details.cache_write_tokens = None
        response.usage.output_tokens_details.reasoning_tokens = None
        result = extract_usage(response)
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0
        assert result["cached_tokens"] == 0
        assert result["cache_write_tokens"] == 0
        assert result["reasoning_tokens"] == 0

    def test_no_details(self):
        """When input/output details are missing, cached/reasoning should be 0."""
        response = MagicMock()
        response.usage.input_tokens = 500
        response.usage.output_tokens = 300
        response.usage.input_tokens_details = None
        response.usage.output_tokens_details = None
        result = extract_usage(response)
        assert result["input_tokens"] == 500
        assert result["output_tokens"] == 300
        assert result["cached_tokens"] == 0
        assert result["cache_write_tokens"] == 0
        assert result["reasoning_tokens"] == 0

    def test_service_tier_is_read_from_the_response(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            service_tier="priority",
        )
        assert extract_usage(response)["service_tier"] == "priority"

    def test_service_tier_is_none_when_missing_or_not_a_string(self):
        assert extract_usage(SimpleNamespace(usage=None))["service_tier"] is None
        assert extract_usage(MagicMock())["service_tier"] is None  # MagicMock attribute

    def test_older_usage_shape_without_cache_write_field(self):
        """Pre-GPT-5.6 usage objects carry no cache_write_tokens; it must read as 0."""
        response = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=10,
                input_tokens_details=SimpleNamespace(cached_tokens=40),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
        )
        result = extract_usage(response)
        assert result["cached_tokens"] == 40
        assert result["cache_write_tokens"] == 0


class TestSupportedReasoningEfforts:
    """Pin the live-probed per-model effort map and the chat-path gate built on it."""

    # Probed with the bot's Responses payload, max_output_tokens=16, one call per
    # effort: 2026-07-13 (5.6 minimal) and 2026-08-28 (everything else).
    PROBED: ClassVar[dict[str, set[str]]] = {
        "gpt-6.3-astra": {"low", "medium", "high", "xhigh", "max"},  # 2026-12-12
        "gpt-6.2-astra": {"low", "medium", "high", "xhigh", "max"},  # 2026-11-20
        "gpt-6.2-sol": {"low", "medium", "high", "xhigh", "max"},  # 2026-11-20
        "gpt-6-astra": {"low", "medium", "high", "xhigh", "max"},  # 2026-09-15
        "gpt-6.1-sol": {"low", "medium", "high", "xhigh", "max"},  # 2026-10-08
        "gpt-6.1-terra": {"none", "low", "medium", "high", "xhigh", "max"},
        "gpt-6-sol": {"none", "low", "medium", "high", "xhigh", "max"},  # 2026-09-22
        "gpt-6-luna": {"none", "low", "medium", "high", "xhigh", "max"},  # 2026-09-22
        "gpt-5.6-sol": {"none", "low", "medium", "high", "xhigh", "max"},
        "gpt-5.6-terra": {"none", "low", "medium", "high", "xhigh", "max"},
        "gpt-5.6-luna": {"none", "low", "medium", "high", "xhigh", "max"},
        "gpt-5.5": {"none", "low", "medium", "high", "xhigh"},
        "gpt-5.4": {"none", "low", "medium", "high", "xhigh"},
        "gpt-5.4-mini": {"none", "low", "medium", "high", "xhigh"},
        "gpt-5.4-nano": {"none", "low", "medium", "high", "xhigh"},
        "gpt-5.2": {"none", "low", "medium", "high", "xhigh"},
        "gpt-5.1": {"none", "low", "medium", "high"},
        "gpt-5.5-pro": {"medium", "high", "xhigh"},
        "gpt-5.4-pro": {"medium", "high", "xhigh"},
        "gpt-5.2-pro": {"medium", "high", "xhigh"},
    }

    def test_map_matches_probed_results(self):
        """Exact pin: adding a model or loosening a set requires a fresh probe."""
        actual = {model: set(efforts) for model, efforts in SUPPORTED_REASONING_EFFORTS.items()}
        assert actual == self.PROBED

    def test_every_supported_value_is_a_known_effort(self):
        known = set(REASONING_EFFORT_ORDER)
        for model, efforts in SUPPORTED_REASONING_EFFORTS.items():
            assert efforts <= known, f"{model} lists an unknown effort: {efforts - known}"

    @pytest.mark.parametrize(
        "model,effort",
        [
            ("gpt-6.3-astra", "none"),
            ("gpt-6.3-astra", "minimal"),
            ("gpt-6.2-astra", "none"),
            ("gpt-6.2-astra", "minimal"),
            ("gpt-6.2-sol", "none"),
            ("gpt-6.2-sol", "minimal"),
            ("gpt-6-astra", "none"),
            ("gpt-6-astra", "minimal"),
            ("gpt-6.1-sol", "none"),
            ("gpt-6.1-sol", "minimal"),
            ("gpt-6-sol", "minimal"),
            ("gpt-6-luna", "minimal"),
            ("gpt-5.6-sol", "minimal"),
            ("gpt-5.1", "minimal"),
            ("gpt-5.5", "max"),
            ("gpt-5.5-pro", "low"),
        ],
    )
    def test_rejects_unsupported_combination(self, model, effort):
        error = reasoning_effort_error(model, effort)
        assert error is not None
        assert f"`{effort}`" in error
        assert f"`{model}`" in error

    @pytest.mark.parametrize(
        "model,effort",
        [
            ("gpt-5.6-sol", "max"),
            ("gpt-5.1", "none"),
            ("gpt-6-sol", "none"),
            ("gpt-6-luna", "max"),
            ("gpt-6.3-astra", "max"),
            ("gpt-6.3-astra", "low"),
            ("gpt-6.2-astra", "max"),
            ("gpt-6.2-sol", "low"),
        ],
    )
    def test_accepts_supported_combination(self, model, effort):
        assert reasoning_effort_error(model, effort) is None

    def test_no_effort_passes_and_unmapped_models_reject_explicit_effort(self):
        assert reasoning_effort_error("gpt-5.6-sol", None) is None
        assert reasoning_effort_error("gpt-4.1", None) is None

        error = reasoning_effort_error("gpt-4.1", "high")
        assert error is not None
        assert "`high`" in error
        assert "`gpt-4.1`" in error
        assert "Leave reasoning effort unset" in error

    def test_error_lists_supported_values_in_menu_order(self):
        error = reasoning_effort_error("gpt-6.2-astra", "none")
        assert error is not None
        assert error.endswith("Supported values: `low`, `medium`, `high`, `xhigh`, `max`.")

    def test_no_model_accepts_minimal(self):
        """`minimal` is not offered: no mapped model accepts it and it is not a known effort."""
        assert "minimal" not in REASONING_EFFORT_ORDER
        for model, efforts in SUPPORTED_REASONING_EFFORTS.items():
            assert "minimal" not in efforts, model


class TestReasoningModeError:
    """Pin the pro-mode model set and the chat-path gate built on it."""

    PRO_IDS: ClassVar[set[str]] = {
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

    def test_pro_mode_models_match_probed_results(self):
        """Exact pin: gpt-5.5 and gpt-6.3-astra return 400 on reasoning.mode, 5.5-pro is a no-op."""
        assert set(PRO_MODE_MODELS) == self.PRO_IDS

    @pytest.mark.parametrize("model", sorted(PRO_IDS))
    def test_accepts_pro_on_every_pinned_model(self, model):
        assert reasoning_mode_error(model, "pro") is None

    @pytest.mark.parametrize(
        "model", ["gpt-6.3-astra", "gpt-5.5", "gpt-5.5-pro", "gpt-5.4", "gpt-4.1"]
    )
    def test_rejects_pro_elsewhere_and_lists_supported_ids(self, model):
        error = reasoning_mode_error(model, "pro")
        assert error is not None
        assert "`pro`" in error
        assert f"`{model}`" in error
        for supported in self.PRO_IDS:
            assert f"`{supported}`" in error

    @pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-5.5", "gpt-5.6-sol", "gpt-5.4"])
    @pytest.mark.parametrize("mode", [None, "", "standard"])
    def test_unset_and_standard_pass_through(self, model, mode):
        assert reasoning_mode_error(model, mode) is None


def _message_blocks(result):
    """Return the content blocks of the single user message ``build_input_content`` builds."""
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["role"] == "user"
    return result[0]["content"]


class TestBuildInputContent:
    def test_text_only_no_attachments(self):
        """Plain text with no attachments returns a string."""
        result = build_input_content("Hello", [])
        assert result == "Hello"

    def test_none_text_no_attachments(self):
        result = build_input_content(None, [])
        assert result == ""

    def test_empty_text_no_attachments(self):
        result = build_input_content("", [])
        assert result == ""

    def test_text_with_image_attachment(self):
        att = MagicMock()
        att.content_type = "image/png"
        att.url = "https://cdn.example.com/photo.png"
        blocks = _message_blocks(build_input_content("Describe this", [att]))
        assert blocks == [
            {"type": "input_text", "text": "Describe this"},
            {"type": "input_image", "image_url": "https://cdn.example.com/photo.png"},
        ]

    def test_text_with_file_attachment(self):
        att = MagicMock()
        att.content_type = "application/pdf"
        att.url = "https://cdn.example.com/doc.pdf"
        blocks = _message_blocks(build_input_content("Read this", [att]))
        assert blocks == [
            {"type": "input_text", "text": "Read this"},
            {"type": "input_file", "file_url": "https://cdn.example.com/doc.pdf"},
        ]

    def test_no_text_with_attachment(self):
        att = MagicMock()
        att.content_type = "image/jpeg"
        att.url = "https://cdn.example.com/img.jpg"
        blocks = _message_blocks(build_input_content(None, [att]))
        assert len(blocks) == 1
        assert blocks[0]["type"] == "input_image"

    def test_multiple_attachments(self):
        att1 = MagicMock()
        att1.content_type = "image/png"
        att1.url = "https://cdn.example.com/a.png"
        att2 = MagicMock()
        att2.content_type = "application/pdf"
        att2.url = "https://cdn.example.com/b.pdf"
        blocks = _message_blocks(build_input_content("Check these", [att1, att2]))
        assert len(blocks) == 3  # text + 2 attachments

    def test_attachment_missing_url_skipped(self):
        att = MagicMock()
        att.content_type = "image/png"
        att.url = None
        blocks = _message_blocks(build_input_content("Hello", [att]))
        # Attachment with None url is skipped, only text remains
        assert blocks == [{"type": "input_text", "text": "Hello"}]

    def test_attachment_missing_content_type_skipped(self):
        att = MagicMock()
        att.content_type = None
        att.url = "https://cdn.example.com/mystery"
        blocks = _message_blocks(build_input_content("Hello", [att]))
        # content_type is None, so the `content_type and url` check fails
        assert blocks == [{"type": "input_text", "text": "Hello"}]

    def test_all_attachments_invalid_falls_back(self):
        """If all attachments are skipped, returns text or empty string."""
        att = MagicMock()
        att.content_type = None
        att.url = None
        result = build_input_content(None, [att])
        # content is empty list, falls back to text or ""
        assert result == ""

    def test_audio_attachment_becomes_a_url_placeholder(self):
        """Stored input holds the attachment URL; the audio is downloaded per request."""
        att = SimpleNamespace(
            content_type="audio/ogg", url="https://cdn.example.com/voice-message.ogg", size=10
        )
        blocks = _message_blocks(build_input_content(None, [att]))
        assert blocks == [
            {
                "type": AUDIO_ATTACHMENT_REF_TYPE,
                "url": "https://cdn.example.com/voice-message.ogg",
                "media_type": "audio/ogg",
            }
        ]

    def test_audio_alias_content_type_is_normalised(self):
        att = SimpleNamespace(content_type="audio/x-wav", url="https://cdn.example.com/a.wav")
        blocks = _message_blocks(build_input_content("Hi", [att]))
        assert blocks[1]["media_type"] == "audio/wav"


class TestAudioInput:
    def test_every_audio_input_model_is_on_the_chat_menu(self):
        assert frozenset({"gpt-6.3-astra"}) == AUDIO_INPUT_MODELS
        assert set(CHAT_MODEL_IDS) >= AUDIO_INPUT_MODELS

    def test_translation_model_accepts_audio_input(self):
        assert STT_TRANSLATION_MODEL == "gpt-6.3-astra"
        assert STT_TRANSLATION_MODEL in AUDIO_INPUT_MODELS

    def test_input_audio_block_is_a_base64_data_url(self):
        assert build_input_audio_block(b"OggS audio", "audio/ogg") == {
            "type": "input_audio",
            "audio_url": "data:audio/ogg;base64," + base64.b64encode(b"OggS audio").decode(),
        }

    @pytest.mark.parametrize(
        ("content_type", "filename", "expected"),
        [
            ("audio/ogg", None, "audio/ogg"),
            ("audio/ogg; codecs=opus", None, "audio/ogg"),
            ("audio/mpeg", None, "audio/mpeg"),
            ("audio/x-wav", None, "audio/wav"),
            ("audio/x-m4a", None, "audio/mp4"),
            ("audio/flac", None, "audio/flac"),
            ("video/webm", None, "audio/webm"),
            (None, "voice-message.ogg", "audio/ogg"),
            (None, "clip.MP3", "audio/mpeg"),
            ("application/octet-stream", "notes.txt", None),
            (None, None, None),
        ],
    )
    def test_audio_media_type(self, content_type, filename, expected):
        assert audio_media_type(content_type, filename) == expected

    def test_inline_size_limit_counts_the_prefix_and_base64(self):
        prefix = len("data:audio/ogg;base64,")
        largest = (INLINE_AUDIO_DATA_URL_MAX_BYTES - prefix) // 4 * 3
        assert inline_audio_size_error(largest, "audio/ogg") is None
        error = inline_audio_size_error(largest + 1, "audio/ogg", "big.ogg")
        assert error is not None
        assert "`big.ogg`" in error
        assert "37.5 MiB" in error

    def test_audio_on_a_model_without_audio_input_is_refused(self):
        att = SimpleNamespace(content_type="audio/ogg", url="u", size=100, filename="v.ogg")
        error = audio_attachment_error("gpt-6.2-astra", [att])
        assert error is not None
        assert "`gpt-6.2-astra`" in error
        assert "GPT-6.3 Astra" in error
        assert audio_attachment_error("gpt-6.3-astra", [att]) is None

    def test_oversize_audio_is_refused_on_the_audio_model(self):
        att = SimpleNamespace(
            content_type="audio/wav", url="u", size=40 * 1024 * 1024, filename="long.wav"
        )
        error = audio_attachment_error("gpt-6.3-astra", [att])
        assert error is not None
        assert "`long.wav`" in error

    def test_non_audio_attachments_pass_on_every_model(self):
        image = SimpleNamespace(content_type="image/png", url="u", size=10**9, filename="a.png")
        pdf = SimpleNamespace(content_type="application/pdf", url="u", size=10, filename="a.pdf")
        assert audio_attachment_error("gpt-5.4-mini", [image, pdf]) is None

    @pytest.mark.asyncio
    async def test_resolve_swaps_placeholders_for_this_request_only(self):
        att = SimpleNamespace(content_type="audio/ogg", url="https://cdn.example.com/v.ogg")
        stored = build_input_content("What is said?", [att])
        snapshot = copy.deepcopy(stored)
        fetch = AsyncMock(return_value=b"ogg bytes")
        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            resolved = await resolve_audio_attachments(stored)
        fetch.assert_awaited_once_with("https://cdn.example.com/v.ogg")
        assert resolved == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is said?"},
                    build_input_audio_block(b"ogg bytes", "audio/ogg"),
                ],
            }
        ]
        assert stored == snapshot

    @pytest.mark.asyncio
    async def test_resolve_leaves_input_without_audio_unchanged(self):
        att = SimpleNamespace(content_type="image/png", url="https://cdn.example.com/a.png")
        stored = build_input_content("Look", [att])
        fetch = AsyncMock()
        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            assert await resolve_audio_attachments(stored) is stored
            assert await resolve_audio_attachments("plain text") == "plain text"
        fetch.assert_not_awaited()


class TestParseErrorPayload:
    def test_standard_openai_error_body(self):
        payload = {
            "error": {
                "message": "Rate limit exceeded",
                "type": "rate_limit_error",
                "code": "rate_limit",
                "param": None,
            }
        }
        result = _parse_error_payload(payload)
        assert result["message"] == "Rate limit exceeded"
        assert result["type"] == "rate_limit_error"
        assert result["code"] == "rate_limit"
        assert "param" not in result  # None is not a str, so excluded

    def test_flat_error_fields(self):
        payload = {
            "message": "Something went wrong",
            "type": "server_error",
        }
        result = _parse_error_payload(payload)
        assert result["message"] == "Something went wrong"
        assert result["type"] == "server_error"

    def test_non_dict_returns_empty(self):
        assert _parse_error_payload("not a dict") == {}
        assert _parse_error_payload(None) == {}
        assert _parse_error_payload(42) == {}

    def test_empty_dict(self):
        assert _parse_error_payload({}) == {}

    def test_whitespace_values_excluded(self):
        payload = {"message": "  ", "type": "valid_type"}
        result = _parse_error_payload(payload)
        assert "message" not in result
        assert result["type"] == "valid_type"


class TestExtractResponseErrorInfo:
    def test_none_response(self):
        assert _extract_response_error_info(None) == {}

    def test_json_with_standard_error(self):
        response = MagicMock()
        response.json.return_value = {
            "error": {
                "message": "Invalid API key",
                "type": "auth_error",
            }
        }
        result = _extract_response_error_info(response)
        assert result["message"] == "Invalid API key"
        assert result["type"] == "auth_error"

    def test_json_with_detail_fallback(self):
        response = MagicMock()
        response.json.return_value = {"detail": "Not found"}
        result = _extract_response_error_info(response)
        assert result["message"] == "Not found"

    def test_json_parse_failure_falls_back_to_text(self):
        response = MagicMock()
        response.json.side_effect = ValueError("No JSON")
        response.text = "Internal Server Error"
        result = _extract_response_error_info(response)
        assert result["message"] == "Internal Server Error"

    def test_no_json_method_uses_text(self):
        class SimpleResponse:
            text = "Bad Gateway"

        result = _extract_response_error_info(SimpleResponse())
        assert result["message"] == "Bad Gateway"

    def test_empty_text_returns_empty(self):
        response = MagicMock()
        response.json.side_effect = ValueError()
        response.text = "   "
        result = _extract_response_error_info(response)
        assert result == {}


class TestServiceTierError:
    def test_unset_and_standard_pass(self):
        assert service_tier_error("gpt-5.6-sol", None, offered_models=CHAT_MODEL_IDS) is None
        assert service_tier_error("gpt-5.5-pro", "standard", offered_models=CHAT_MODEL_IDS) is None

    def test_fast_passes_on_priced_models(self):
        for model in (
            "gpt-6.3-astra",
            "gpt-5.6-sol",
            "gpt-5.6-luna",
            "gpt-5.4-mini",
            "gpt-4o-mini",
        ):
            assert service_tier_error(model, "fast", offered_models=CHAT_MODEL_IDS) is None, model

    def test_fast_is_refused_where_no_fast_rate_is_published(self):
        error = service_tier_error("gpt-5.5-pro", "fast", offered_models=CHAT_MODEL_IDS)
        assert error is not None
        assert "`gpt-5.5-pro`" in error
        assert "`gpt-6.3-astra`" in error
        assert "`gpt-5.6-sol`" in error

    def test_refusal_names_only_menu_models(self):
        """FAST_TIER_PRICING keeps rows for shut-down ids (historical costing); the refusal
        must offer only models a user can pick, in menu order."""
        error = service_tier_error("gpt-5.5-pro", "fast", offered_models=CHAT_MODEL_IDS)
        assert error is not None
        listed = re.findall(r"`([^`]+)`", error.split("Fast-mode models:", 1)[1])
        expected = [model for model in CHAT_MODEL_IDS if model in FAST_TIER_PRICING]
        assert listed == expected
        for retired in ("gpt-5", "gpt-5-mini", "o3", "gpt-4.1-nano", "o4-mini", "gpt-4o"):
            assert retired in FAST_TIER_PRICING
            assert f"`{retired}`" not in error

    def test_unknown_tiers_are_refused(self):
        error = service_tier_error("gpt-5.6-sol", "ultrafast", offered_models=CHAT_MODEL_IDS)
        assert error is not None and "`ultrafast`" in error


class TestGpt63AstraDefault:
    """gpt-6.3-astra, the chat and research default: its row in every per-model table
    (probed 2026-12-12: efforts low..max, temperature 400, reasoning.mode pro 400,
    connector_id 400, fast reported as `fast`, ultrafast 400, hosted shell and the
    research request completed)."""

    MODEL = "gpt-6.3-astra"

    def test_membership_in_every_per_model_table(self):
        assert CHAT_MODEL_IDS[0] == self.MODEL
        assert DEEP_RESEARCH_MODELS[0] == self.MODEL
        assert SUPPORTED_REASONING_EFFORTS[self.MODEL] == {"low", "medium", "high", "xhigh", "max"}
        assert self.MODEL in NO_SAMPLING_MODELS
        assert self.MODEL not in REASONING_BY_DEFAULT_MODELS
        assert self.MODEL not in PRO_MODE_MODELS
        assert self.MODEL in CONNECTOR_UNSUPPORTED_MODELS
        assert self.MODEL in FAST_TIER_PRICING
        assert self.MODEL in LONG_CONTEXT_PRICING
        assert self.MODEL in CACHE_WRITE_PRICING

    def test_sampling_parameters_are_dropped_at_every_effort(self):
        for reasoning in (None, {"effort": "low", "summary": "auto"}):
            payload = ResponseParameters(
                model=self.MODEL, temperature=0.7, top_p=0.9, reasoning=reasoning
            ).to_dict()
            assert "temperature" not in payload
            assert "top_p" not in payload

    def test_pro_mode_refusal_names_the_models_that_accept_it(self):
        error = reasoning_mode_error(self.MODEL, "pro")
        assert error is not None
        assert f"`{self.MODEL}`" in error
        for model in PRO_MODE_MODELS:
            assert f"`{model}`" in error


class TestGpt6AstraRequestShape:
    """gpt-6-astra, gpt-6.1-sol and the GPT-6.2 models reject temperature/top_p outright
    (probed 2026-09-15, 2026-10-08 and 2026-11-20)."""

    MODELS: ClassVar[list[str]] = ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.1-sol"]

    def test_model_set_is_in_the_no_sampling_set(self):
        assert set(self.MODELS) <= NO_SAMPLING_MODELS
        assert not set(self.MODELS) & REASONING_BY_DEFAULT_MODELS

    @pytest.mark.parametrize("model", MODELS)
    def test_sampling_parameters_are_dropped(self, model):
        params = ResponseParameters(model=model, temperature=0.7, top_p=0.9)
        assert params.temperature is None
        assert params.top_p is None
        payload = params.to_dict()
        assert "temperature" not in payload
        assert "top_p" not in payload

    @pytest.mark.parametrize("model", MODELS)
    def test_reasoning_and_pro_mode_pass_through(self, model):
        params = ResponseParameters(
            model=model, reasoning={"effort": "low", "mode": "pro", "summary": "auto"}
        )
        assert params.to_dict()["reasoning"] == {"effort": "low", "mode": "pro", "summary": "auto"}
        assert reasoning_mode_error(model, "pro") is None


class TestSamplingParametersWithoutEffort:
    """temperature/top_p on models that reason when the request sends no effort.

    The Pro tiers have no `none` effort, so they never accept temperature/top_p. GPT-6
    Sol/Luna, the GPT-5.6 trio and GPT-5.5 reason at medium when no effort is sent and
    accept them only at an explicit effort `none`. GPT-5.4 and older accept them with
    no effort.
    """

    REASONING_BY_DEFAULT: ClassVar[set[str]] = {
        "gpt-6.1-terra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
    }
    PRO_TIERS: ClassVar[set[str]] = {"gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro"}
    ACCEPTS_WITHOUT_EFFORT: ClassVar[set[str]] = {
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4o-mini",
    }

    def test_model_sets_are_pinned(self):
        assert set(REASONING_BY_DEFAULT_MODELS) == self.REASONING_BY_DEFAULT
        assert self.PRO_TIERS <= NO_SAMPLING_MODELS
        assert not REASONING_BY_DEFAULT_MODELS & NO_SAMPLING_MODELS
        assert not self.ACCEPTS_WITHOUT_EFFORT & (REASONING_BY_DEFAULT_MODELS | NO_SAMPLING_MODELS)

    @pytest.mark.parametrize("model", sorted(REASONING_BY_DEFAULT))
    def test_no_effort_drops_sampling(self, model):
        payload = ResponseParameters(model=model, temperature=0.5, top_p=0.9).to_dict()
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "reasoning" not in payload

    @pytest.mark.parametrize("model", sorted(REASONING_BY_DEFAULT))
    def test_effort_none_keeps_sampling(self, model):
        payload = ResponseParameters(
            model=model,
            temperature=0.5,
            top_p=0.9,
            reasoning={"effort": "none", "summary": "auto"},
        ).to_dict()
        assert payload["temperature"] == 0.5
        assert payload["top_p"] == 0.9

    def test_explicit_effort_above_none_drops_sampling(self):
        payload = ResponseParameters(
            model="gpt-5.6-luna", temperature=0.5, reasoning={"effort": "medium", "summary": "auto"}
        ).to_dict()
        assert "temperature" not in payload

    @pytest.mark.parametrize("model", sorted(PRO_TIERS))
    @pytest.mark.parametrize("reasoning", [None, {"effort": "high", "summary": "auto"}])
    def test_pro_tiers_never_send_sampling(self, model, reasoning):
        payload = ResponseParameters(
            model=model, temperature=0.5, top_p=0.9, reasoning=reasoning
        ).to_dict()
        assert "temperature" not in payload
        assert "top_p" not in payload

    @pytest.mark.parametrize("model", sorted(ACCEPTS_WITHOUT_EFFORT))
    def test_older_models_keep_sampling_without_effort(self, model):
        payload = ResponseParameters(model=model, temperature=0.5, top_p=0.9).to_dict()
        assert payload["temperature"] == 0.5
        assert payload["top_p"] == 0.9


class TestImageCostFromUsage:
    """Images API responses carry token usage; billing from it is exact."""

    @staticmethod
    def _usage(text_in: int, image_in: int, image_out: int):
        return SimpleNamespace(
            input_tokens=text_in + image_in,
            input_tokens_details=SimpleNamespace(text_tokens=text_in, image_tokens=image_in),
            output_tokens=image_out,
            output_tokens_details=SimpleNamespace(image_tokens=image_out, text_tokens=0),
        )

    def test_bills_text_image_input_and_image_output_tokens(self):
        # 2026-09-15 probe: gpt-image-2.5-flare medium 1024x1024 = 14 text in, 439 image out.
        cost = calculate_image_cost_from_usage("gpt-image-2.5-flare", self._usage(14, 0, 439))
        assert cost == pytest.approx((14 * 5.00 + 439 * 30.00) / 1_000_000)
        cost = calculate_image_cost_from_usage("gpt-image-1", self._usage(10, 1_000, 2_000))
        assert cost == pytest.approx((10 * 5.00 + 1_000 * 10.00 + 2_000 * 40.00) / 1_000_000)

    def test_auto_requests_no_longer_bill_the_flat_default(self):
        # An `auto` request served at low quality (215 image tokens) costs about
        # $0.0065, not the $0.013 medium-square default the table would charge.
        cost = calculate_image_cost_from_usage("gpt-image-2.5-sunburst", self._usage(14, 0, 215))
        assert cost == pytest.approx(0.00652)
        assert cost < calculate_image_cost("gpt-image-2.5-sunburst", "auto", "auto")

    @pytest.mark.parametrize("model", ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"])
    def test_gpt_image_2_6_default_request_cost(self, model):
        cost = calculate_image_cost_from_usage(model, self._usage(11, 0, 664))
        assert cost == pytest.approx(664 * 30e-6 + 11 * 5e-6)

    def test_returns_none_without_rates_or_usage(self):
        assert calculate_image_cost_from_usage("unknown-model", self._usage(1, 0, 100)) is None
        assert calculate_image_cost_from_usage("gpt-image-2", None) is None
        assert calculate_image_cost_from_usage("gpt-image-2", self._usage(0, 0, 0)) is None
        assert calculate_image_cost_from_usage("gpt-image-2", SimpleNamespace()) is None


class TestImageQualityGate:
    """xhigh / max are GPT Image 2.5 and 2.6 only; older models 400 on them."""

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-image-2.6-sunburst",
            "gpt-image-2.6-flare",
            "gpt-image-2.5-sunburst",
            "gpt-image-2.5-flare",
        ],
    )
    @pytest.mark.parametrize("quality", ["xhigh", "max"])
    def test_extended_qualities_pass_on_gpt_image_2_5_and_2_6(self, model, quality):
        assert image_quality_error(model, quality) is None

    @pytest.mark.parametrize("model", ["gpt-image-2"])
    def test_extended_qualities_are_refused_elsewhere(self, model):
        error = image_quality_error(model, "xhigh")
        assert error is not None
        assert "`xhigh`" in error
        assert f"`{model}`" in error
        assert "`gpt-image-2.5-sunburst`" in error
        assert "`gpt-image-2.6-sunburst`" in error

    @pytest.mark.parametrize("quality", [None, "auto", "low", "medium", "high"])
    def test_standard_qualities_pass_everywhere(self, quality):
        assert image_quality_error("gpt-image-2", quality) is None
