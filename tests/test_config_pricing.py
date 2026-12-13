"""Tests for the YAML-backed pricing loader."""

import importlib
import sys
import textwrap
from pathlib import Path

import pytest


def _reload_pricing():
    for mod_name in ("discord_openai.config.pricing",):
        sys.modules.pop(mod_name, None)
    return importlib.import_module("discord_openai.config.pricing")


class TestPricingLoader:
    def test_bundled_yaml_loads_model_pricing(self):
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-5"] == (1.25, 10.0)
        assert pricing.MODEL_PRICING["gpt-4o"] == (2.5, 10.0)

    def test_gpt_5_6_family_rates_are_pinned(self):
        """Pin the default family's absolute rates.

        ``test_declared_cached_rates_match_published`` only checks the cached rate as a
        RATIO of input, so a row scaled uniformly stays a perfect 10% and passes — which
        is how terra and luna went unnoticed while overbilling 25% and 5x.
        """
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-5.6-sol"] == (5.00, 30.00)
        assert pricing.MODEL_PRICING["gpt-5.6-terra"] == (2.00, 12.00)
        assert pricing.MODEL_PRICING["gpt-5.6-luna"] == (0.20, 1.20)
        assert pricing.CACHED_INPUT_PRICING["gpt-5.6-sol"] == 0.50
        assert pricing.CACHED_INPUT_PRICING["gpt-5.6-terra"] == 0.20
        assert pricing.CACHED_INPUT_PRICING["gpt-5.6-luna"] == 0.02

    def test_gpt_6_astra_rates_are_pinned(self):
        """gpt-6-astra (GA 2026-09-03): $10 / $1 cached / $12.50 cache write / $50."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6-astra"] == (10.00, 50.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6-astra"] == 1.00
        assert pricing.CACHE_WRITE_PRICING["gpt-6-astra"] == 12.50
        assert pricing.LONG_CONTEXT_PRICING["gpt-6-astra"] == {
            "threshold_tokens": 272001,
            "input_per_million": 20.00,
            "output_per_million": 75.00,
            "cached_input_per_million": 2.00,
            "cache_write_per_million": 25.00,
        }

    def test_gpt_6_3_astra_rates_are_pinned(self):
        """gpt-6.3-astra: $8 / $0.40 cached (5% of input) / $10 cache write / $40; long context
        $16 / $0.80 / $20 / $60; fast $16 / $0.80 / $20 / $80; fast long context $32 / $1.60 /
        $40 / $120 (the gpt-6.2-astra rates)."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6.3-astra"] == (8.00, 40.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6.3-astra"] == 0.40
        assert pricing.CACHE_WRITE_PRICING["gpt-6.3-astra"] == 10.00
        assert pricing.LONG_CONTEXT_PRICING["gpt-6.3-astra"] == {
            "threshold_tokens": 272001,
            "input_per_million": 16.00,
            "output_per_million": 60.00,
            "cached_input_per_million": 0.80,
            "cache_write_per_million": 20.00,
        }
        fast = pricing.FAST_TIER_PRICING["gpt-6.3-astra"]
        assert fast["input_per_million"] == 16.00
        assert fast["output_per_million"] == 80.00
        assert fast["cached_input_per_million"] == 0.80
        assert fast["cache_write_per_million"] == 20.00
        assert fast["long_context"] == {
            "threshold_tokens": 272001,
            "input_per_million": 32.00,
            "output_per_million": 120.00,
            "cached_input_per_million": 1.60,
            "cache_write_per_million": 40.00,
        }

    def test_gpt_6_2_astra_rates_are_pinned(self):
        """gpt-6.2-astra: $8 / $0.40 cached (5% of input, not 10%) / $10 cache write / $40;
        long context $16 / $0.80 / $20 / $60."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6.2-astra"] == (8.00, 40.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6.2-astra"] == 0.40
        assert pricing.CACHE_WRITE_PRICING["gpt-6.2-astra"] == 10.00
        assert pricing.LONG_CONTEXT_PRICING["gpt-6.2-astra"] == {
            "threshold_tokens": 272001,
            "input_per_million": 16.00,
            "output_per_million": 60.00,
            "cached_input_per_million": 0.80,
            "cache_write_per_million": 20.00,
        }

    def test_gpt_6_2_sol_rates_are_pinned(self):
        """gpt-6.2-sol: $2 / $0.10 cached (5% of input, not 10%) / $2.50 cache write / $10;
        long context $4 / $0.20 / $5 / $15."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6.2-sol"] == (2.00, 10.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6.2-sol"] == 0.10
        assert pricing.CACHE_WRITE_PRICING["gpt-6.2-sol"] == 2.50
        assert pricing.LONG_CONTEXT_PRICING["gpt-6.2-sol"] == {
            "threshold_tokens": 272001,
            "input_per_million": 4.00,
            "output_per_million": 15.00,
            "cached_input_per_million": 0.20,
            "cache_write_per_million": 5.00,
        }

    def test_gpt_6_sol_and_luna_rates_are_pinned(self):
        """gpt-6-sol: $2 / $0.20 cached / $2.50 cache write / $10; gpt-6-luna: $0.10 /
        $0.01 / $0.125 / $0.50."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6-sol"] == (2.00, 10.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6-sol"] == 0.20
        assert pricing.CACHE_WRITE_PRICING["gpt-6-sol"] == 2.50
        assert pricing.MODEL_PRICING["gpt-6-luna"] == (0.10, 0.50)
        assert pricing.CACHED_INPUT_PRICING["gpt-6-luna"] == 0.01
        assert pricing.CACHE_WRITE_PRICING["gpt-6-luna"] == 0.125

    def test_gpt_6_1_sol_rates_are_pinned(self):
        """gpt-6.1-sol (GA 2026-09-29): $2 / $0.10 cached (5% of input, not 10%) / $2.50
        cache write / $10; long context $4 / $0.20 / $5 / $15."""
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING["gpt-6.1-sol"] == (2.00, 10.00)
        assert pricing.CACHED_INPUT_PRICING["gpt-6.1-sol"] == 0.10
        assert pricing.CACHE_WRITE_PRICING["gpt-6.1-sol"] == 2.50
        assert pricing.LONG_CONTEXT_PRICING["gpt-6.1-sol"] == {
            "threshold_tokens": 272001,
            "input_per_million": 4.00,
            "output_per_million": 15.00,
            "cached_input_per_million": 0.20,
            "cache_write_per_million": 5.00,
        }

    def test_gpt_5_6_cache_write_rates_are_pinned(self):
        """Cache writes (1.25x input) are declared on the GPT-6 and GPT-5.6 rows only."""
        pricing = _reload_pricing()
        assert pricing.CACHE_WRITE_PRICING == {
            "gpt-6.3-astra": 10.00,
            "gpt-6.2-astra": 10.00,
            "gpt-6.2-sol": 2.50,
            "gpt-6-astra": 12.50,
            "gpt-6.1-sol": 2.50,
            "gpt-6.1-terra": 1.25,
            "gpt-6-sol": 2.50,
            "gpt-6-luna": 0.125,
            "gpt-5.6-sol": 6.25,
            "gpt-5.6-terra": 2.50,
            "gpt-5.6-luna": 0.25,
        }

    def test_long_context_tiers_are_pinned(self):
        """Prompts over 272K input tokens bill 2x input / 1.5x output for the whole request.

        Published for the GPT-5.4 / 5.5 / 5.6 / 6 families only (pricing page tooltips
        "Short context <=272K" / "Long context >272K"; model pages: "for the full
        session"). Cache writes double with the input rate; the Pro tiers publish no
        cached rate at either tier.
        """
        pricing = _reload_pricing()
        assert set(pricing.LONG_CONTEXT_PRICING) == {
            "gpt-6.3-astra",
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
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.4-pro",
        }
        assert pricing.LONG_CONTEXT_PRICING["gpt-6-sol"] == {
            "threshold_tokens": 272001,
            "input_per_million": 4.00,
            "output_per_million": 15.00,
            "cached_input_per_million": 0.40,
            "cache_write_per_million": 5.00,
        }
        assert pricing.LONG_CONTEXT_PRICING["gpt-6-luna"] == {
            "threshold_tokens": 272001,
            "input_per_million": 0.20,
            "output_per_million": 0.75,
            "cached_input_per_million": 0.02,
            "cache_write_per_million": 0.25,
        }
        assert pricing.LONG_CONTEXT_PRICING["gpt-5.6-sol"] == {
            "threshold_tokens": 272001,
            "input_per_million": 10.00,
            "output_per_million": 45.00,
            "cached_input_per_million": 1.00,
            "cache_write_per_million": 12.50,
        }
        assert pricing.LONG_CONTEXT_PRICING["gpt-5.5"] == {
            "threshold_tokens": 272001,
            "input_per_million": 10.00,
            "output_per_million": 45.00,
            "cached_input_per_million": 1.00,
            "cache_write_per_million": None,
        }
        assert pricing.LONG_CONTEXT_PRICING["gpt-5.5-pro"]["cached_input_per_million"] is None
        for model, tier in pricing.LONG_CONTEXT_PRICING.items():
            base_input, base_output = pricing.MODEL_PRICING[model]
            assert tier["threshold_tokens"] == 272001, model
            assert tier["input_per_million"] == pytest.approx(2 * base_input), model
            assert tier["output_per_million"] == pytest.approx(1.5 * base_output), model
            if model in pricing.CACHED_INPUT_PRICING:
                cached = tier["cached_input_per_million"]
                assert cached == pytest.approx(2 * pricing.CACHED_INPUT_PRICING[model]), model
            if model in pricing.CACHE_WRITE_PRICING:
                assert tier["cache_write_per_million"] == pytest.approx(
                    2 * pricing.CACHE_WRITE_PRICING[model]
                ), model

    def test_bundled_yaml_loads_tool_pricing(self):
        pricing = _reload_pricing()
        assert pricing.TOOL_CALL_PRICING["web_search"] == 0.01
        assert pricing.TOOL_CALL_PRICING["code_interpreter"] == 0.03

    def test_bundled_yaml_flattens_image_pricing(self):
        pricing = _reload_pricing()
        assert pricing.IMAGE_PRICING[("gpt-image-2", "low", "1024x1024")] == 0.006
        assert pricing.IMAGE_PRICING[("gpt-image-2", "high", "1024x1024")] == 0.211
        assert pricing.IMAGE_PRICING[("gpt-image-1.5", "low", "1024x1024")] == 0.009
        assert pricing.IMAGE_PRICING[("gpt-image-1", "high", "1536x1024")] == 0.25

    def test_image_token_rates_are_pinned(self):
        """Per-token image rates (pricing page 2026-09-15); 2.5 matches GPT Image 2."""
        pricing = _reload_pricing()
        gpt_image_2 = {
            "text_input": 5.00,
            "cached_text_input": 1.25,
            "image_input": 8.00,
            "cached_image_input": 2.00,
            "image_output": 30.00,
        }
        assert {
            "gpt-image-2.6-sunburst": gpt_image_2,
            "gpt-image-2.6-flare": gpt_image_2,
            "gpt-image-2.5-sunburst": gpt_image_2,
            "gpt-image-2.5-flare": gpt_image_2,
            "gpt-image-2": gpt_image_2,
            "gpt-image-1.5": {**gpt_image_2, "image_output": 32.00},
            "gpt-image-1": {
                "text_input": 5.00,
                "cached_text_input": 1.25,
                "image_input": 10.00,
                "cached_image_input": 2.50,
                "image_output": 40.00,
            },
            "gpt-image-1-mini": {
                "text_input": 2.00,
                "cached_text_input": 0.20,
                "image_input": 2.50,
                "cached_image_input": 0.25,
                "image_output": 8.00,
            },
        } == pricing.IMAGE_TOKEN_PRICING

    def test_gpt_image_2_5_per_image_rows(self):
        """Calculator-derived rows, confirmed by live token counts on 2026-09-15."""
        pricing = _reload_pricing()
        for model in ("gpt-image-2.5-sunburst", "gpt-image-2.5-flare"):
            assert pricing.IMAGE_PRICING_DEFAULTS[model] == 0.013
            assert pricing.IMAGE_PRICING[(model, "low", "1024x1024")] == 0.006
            assert pricing.IMAGE_PRICING[(model, "medium", "1024x1024")] == 0.013
            assert pricing.IMAGE_PRICING[(model, "high", "1536x1024")] == 0.041
            assert pricing.IMAGE_PRICING[(model, "xhigh", "1024x1024")] == 0.094
            assert pricing.IMAGE_PRICING[(model, "max", "1024x1024")] == 0.211
        assert ("gpt-image-2", "xhigh", "1024x1024") not in pricing.IMAGE_PRICING

    def test_gpt_image_2_6_per_image_rows(self):
        """Square rows come from measured output tokens (low 824, medium 1,449, xhigh 3,122)."""
        pricing = _reload_pricing()
        for model in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare"):
            assert pricing.IMAGE_PRICING_DEFAULTS[model] == 0.025
            assert pricing.IMAGE_PRICING[(model, "low", "1024x1024")] == 0.025
            assert pricing.IMAGE_PRICING[(model, "low", "1536x1024")] == 0.020
            assert pricing.IMAGE_PRICING[(model, "low", "1024x1536")] == 0.020
            assert pricing.IMAGE_PRICING[(model, "medium", "1024x1024")] == 0.043
            assert pricing.IMAGE_PRICING[(model, "medium", "1536x1024")] == 0.035
            assert pricing.IMAGE_PRICING[(model, "high", "1024x1024")] == 0.053
            assert pricing.IMAGE_PRICING[(model, "xhigh", "1024x1024")] == 0.094
            # No cell of a 2.6 row is cheaper than the measured low square cell.
            row = {k: v for k, v in pricing.IMAGE_PRICING.items() if k[0] == model}
            assert min(v for (_, quality, _), v in row.items() if quality != "low") > 0.025
            assert pricing.IMAGE_TOKEN_PRICING[model] == pricing.IMAGE_TOKEN_PRICING["gpt-image-2"]

    def test_bundled_yaml_loads_image_defaults(self):
        pricing = _reload_pricing()
        assert pricing.IMAGE_PRICING_DEFAULTS["gpt-image-2"] == 0.053
        assert pricing.IMAGE_PRICING_DEFAULTS["gpt-image-1.5"] == 0.034

    def test_bundled_yaml_loads_tts_stt(self):
        pricing = _reload_pricing()
        assert pricing.TTS_PRICING_PER_CHAR["tts-1"] == 0.000015
        assert pricing.STT_PRICING_PER_MINUTE["whisper-1"] == 0.006

    def test_fallback_constants_loaded(self):
        pricing = _reload_pricing()
        assert pricing.UNKNOWN_CHAT_MODEL_PRICING == (2.5, 10.0)
        assert pricing.UNKNOWN_IMAGE_MODEL_PRICING == 0.034
        assert pricing.UNKNOWN_TTS_MODEL_PRICING == 0.000015
        assert pricing.UNKNOWN_STT_MODEL_PRICING == 0.006

    def test_env_var_override_path(self, monkeypatch, tmp_path: Path):
        custom_yaml = tmp_path / "custom-pricing.yaml"
        custom_yaml.write_text(
            textwrap.dedent(
                """
                models:
                  custom-model:
                    input_per_million: 1.5
                    output_per_million: 3.0
                    cache_write_per_million: 2.0
                tools:
                  custom_tool:
                    per_call: 0.007
                image_generation:
                  fake-image:
                    default_per_image: 0.99
                    by_quality_size:
                      high:
                        1024x1024: 1.23
                text_to_speech:
                  fake-tts:
                    per_character: 0.0001
                speech_to_text:
                  fake-stt:
                    per_minute: 0.02
                fallbacks:
                  unknown_chat_model: { input_per_million: 42.0, output_per_million: 100.0 }
                  unknown_image_model: { per_image: 0.5 }
                  unknown_tts_model: { per_character: 0.0005 }
                  unknown_stt_model: { per_minute: 0.1 }
                """
            ).strip()
        )
        monkeypatch.setenv("OPENAI_PRICING_PATH", str(custom_yaml))

        pricing = _reload_pricing()

        assert pricing.MODEL_PRICING == {"custom-model": (1.5, 3.0)}
        assert pricing.CACHED_INPUT_PRICING == {}
        assert pricing.CACHE_WRITE_PRICING == {"custom-model": 2.0}
        assert pricing.TOOL_CALL_PRICING == {"custom_tool": 0.007}
        assert pricing.IMAGE_PRICING[("fake-image", "high", "1024x1024")] == 1.23
        assert pricing.IMAGE_PRICING_DEFAULTS == {"fake-image": 0.99}
        assert pricing.UNKNOWN_CHAT_MODEL_PRICING == (42.0, 100.0)


class TestFastTiers:
    """Fast mode (`service_tier: "fast"` / "priority") rates from the pricing page's
    "Fast mode" tab, 2026-09-15. One flat rate per model, except the GPT-5.6 trio and
    the GPT-6 models, whose fast rows carry their own long-context tier."""

    def test_fast_tiers_are_pinned(self):
        pricing = _reload_pricing()
        expected = {
            # model: (input, output, cached input, cache write)
            "gpt-6.3-astra": (16.00, 80.00, 0.80, 20.00),
            "gpt-6.2-astra": (16.00, 80.00, 0.80, 20.00),
            "gpt-6.2-sol": (4.00, 20.00, 0.20, 5.00),
            "gpt-6-astra": (20.00, 100.00, 2.00, 25.00),
            "gpt-6.1-sol": (4.00, 20.00, 0.20, 5.00),
            "gpt-6.1-terra": (2.00, 10.00, 0.10, 2.50),
            "gpt-6-sol": (4.00, 20.00, 0.40, 5.00),
            "gpt-6-luna": (0.20, 1.00, 0.02, 0.25),
            "gpt-5.6-sol": (10.00, 60.00, 1.00, 12.50),
            "gpt-5.6-terra": (4.00, 24.00, 0.40, 5.00),
            "gpt-5.6-luna": (0.40, 2.40, 0.04, 0.50),
            "gpt-5.5": (12.50, 75.00, 1.25, None),
            "gpt-5.4": (5.00, 30.00, 0.50, None),
            "gpt-5.4-mini": (1.50, 9.00, 0.15, None),
            "gpt-5.2": (3.50, 28.00, 0.35, None),
            "gpt-5.1": (2.50, 20.00, 0.25, None),
            "gpt-5": (2.50, 20.00, 0.25, None),
            "gpt-5-mini": (0.45, 3.60, 0.045, None),
            "gpt-4.1": (3.50, 14.00, 0.875, None),
            "gpt-4.1-mini": (0.70, 2.80, 0.175, None),
            "gpt-4.1-nano": (0.20, 0.80, 0.05, None),
            "o4-mini": (2.00, 8.00, 0.50, None),
            "o3": (3.50, 14.00, 0.875, None),
            "gpt-4o": (4.25, 17.00, 2.125, None),
            "gpt-4o-mini": (0.25, 1.00, 0.125, None),
        }
        assert set(pricing.FAST_TIER_PRICING) == set(expected)
        for model, (inp, out, cached, write) in expected.items():
            tier = pricing.FAST_TIER_PRICING[model]
            assert tier["input_per_million"] == inp, model
            assert tier["output_per_million"] == out, model
            assert tier["cached_input_per_million"] == cached, model
            assert tier["cache_write_per_million"] == write, model

    def test_fast_long_context_tiers_are_pinned(self):
        """Fast tab columns 6-9: 2x the long-context rates, on the models that publish them."""
        pricing = _reload_pricing()
        expected = {
            # model: (input, output, cached input, cache write)
            "gpt-6.3-astra": (32.00, 120.00, 1.60, 40.00),
            "gpt-6.2-astra": (32.00, 120.00, 1.60, 40.00),
            "gpt-6.2-sol": (8.00, 30.00, 0.40, 10.00),
            "gpt-6-astra": (40.00, 150.00, 4.00, 50.00),
            "gpt-6.1-sol": (8.00, 30.00, 0.40, 10.00),
            "gpt-6.1-terra": (4.00, 15.00, 0.20, 5.00),
            "gpt-6-sol": (8.00, 30.00, 0.80, 10.00),
            "gpt-6-luna": (0.40, 1.50, 0.04, 0.50),
            "gpt-5.6-sol": (20.00, 90.00, 2.00, 25.00),
            "gpt-5.6-terra": (8.00, 36.00, 0.80, 10.00),
            "gpt-5.6-luna": (0.80, 3.60, 0.08, 1.00),
        }
        for model, fast in pricing.FAST_TIER_PRICING.items():
            tier = fast["long_context"]
            if model not in expected:
                assert tier is None, f"{model} has an unexpected fast long-context tier"
                continue
            assert tier is not None, model
            inp, out, cached, write = expected[model]
            assert tier["threshold_tokens"] == 272001, model
            assert tier["input_per_million"] == inp, model
            assert tier["output_per_million"] == out, model
            assert tier["cached_input_per_million"] == cached, model
            assert tier["cache_write_per_million"] == write, model
            standard = pricing.LONG_CONTEXT_PRICING[model]
            assert inp == pytest.approx(2 * standard["input_per_million"]), model
            assert out == pytest.approx(2 * standard["output_per_million"]), model

    def test_gpt_5_6_fast_rates_are_double_standard(self):
        pricing = _reload_pricing()
        for model in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
            tier = pricing.FAST_TIER_PRICING[model]
            std_in, std_out = pricing.MODEL_PRICING[model]
            assert tier["input_per_million"] == pytest.approx(2 * std_in), model
            assert tier["output_per_million"] == pytest.approx(2 * std_out), model
            assert tier["cached_input_per_million"] == pytest.approx(
                2 * pricing.CACHED_INPUT_PRICING[model]
            ), model
            assert tier["cache_write_per_million"] == pytest.approx(
                2 * pricing.CACHE_WRITE_PRICING[model]
            ), model

    def test_every_fast_model_is_a_priced_chat_model(self):
        pricing = _reload_pricing()
        assert set(pricing.FAST_TIER_PRICING) <= set(pricing.MODEL_PRICING)
        # The Pro tiers and legacy ids the page lists no Fast-mode rate for are absent.
        for model in ("gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro", "gpt-5-pro", "o3-pro", "o1"):
            assert model not in pricing.FAST_TIER_PRICING
