import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from discord import Embed

from discord_openai import OpenAICog
from discord_openai.cogs.openai.chat import (
    handle_mcp_approval_action,
    handle_new_message_in_conversation,
    handle_on_message,
    regenerate_conversation_response,
    run_chat_command,
)
from discord_openai.cogs.openai.tooling import resolve_selected_tools
from discord_openai.config.mcp import OpenAIMcpPreset
from discord_openai.util import PRO_MODE_MODELS, ResponseParameters, build_input_content


def _make_usage(
    *,
    input_tokens: int = 100,
    output_tokens: int = 25,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    reasoning_tokens: int = 0,
):
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=SimpleNamespace(
            cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens
        ),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


def _make_response(
    *,
    response_id: str,
    output: list[dict],
    output_text: str = "",
    usage=None,
):
    return SimpleNamespace(
        id=response_id,
        output=output,
        output_text=output_text,
        usage=usage or _make_usage(),
    )


class TestRunChatCommand:
    @pytest.mark.asyncio
    async def test_chat_command_stores_pending_mcp_approval(self):
        reply_message = MagicMock()
        approval_view = MagicMock()
        response = _make_response(
            response_id="resp_pending",
            output=[
                {
                    "type": "mcp_approval_request",
                    "id": "mcpr_1",
                    "server_label": "GitHub",
                    "name": "create_issue",
                    "arguments": '{"title":"Bug"}',
                }
            ],
        )

        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(return_value=response))
            ),
            resolve_selected_tools=MagicMock(
                return_value=(
                    [{"type": "web_search"}, {"type": "mcp", "server_label": "GitHub"}],
                    None,
                )
            ),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(return_value=approval_view),
            _create_button_view=MagicMock(),
            _track_daily_cost=MagicMock(return_value=1.23),
        )

        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=reply_message),
        )

        with patch("discord_openai.cogs.openai.chat.SHOW_COST_EMBEDS", True):
            await run_chat_command(
                cog,
                ctx,
                prompt="Open an issue",
                persona="You are helpful.",
                model="gpt-5.4",
                attachment=None,
                temperature=None,
                top_p=None,
                reasoning_effort=None,
                verbosity=None,
                web_search=True,
                code_interpreter=False,
                file_search=False,
                shell=False,
                mcp="github",
            )

        conversation = cog.conversation_histories[789]
        assert conversation.pending_mcp_approval is not None
        assert conversation.pending_mcp_approval["approval_request_id"] == "mcpr_1"
        assert conversation.previous_response_id is None
        assert conversation.response_id_history == []
        assert conversation.mcp_preset_names == ["github"]
        ctx.send_followup.assert_awaited_once()
        assert ctx.send_followup.await_args.kwargs["view"] is approval_view
        # The usage billed before the approval shows as the standard cost line.
        sent_embeds = ctx.send_followup.await_args.kwargs["embeds"]
        assert sent_embeds[-1].description == "$0.0006 · 100 in / 25 out · $1.23 today"
        assert cog.views[789][1] is approval_view
        assert cog.last_view_messages[789][1] is reply_message

    @pytest.mark.asyncio
    async def test_chat_command_rejects_unsupported_reasoning_effort_before_request(self):
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model="gpt-6.3-astra",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort="none",
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
        )

        create.assert_not_awaited()
        assert 789 not in cog.conversation_histories
        ctx.send_followup.assert_awaited_once()
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "`none`" in embeds[0].description
        assert "`gpt-6.3-astra`" in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_rejects_pro_mode_on_unsupported_model_before_request(self):
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model="gpt-5.5",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort="medium",
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            reasoning_mode="pro",
        )

        create.assert_not_awaited()
        assert 789 not in cog.conversation_histories
        ctx.send_followup.assert_awaited_once()
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "`pro`" in embeds[0].description
        assert "`gpt-5.5`" in embeds[0].description
        assert "`gpt-5.6-sol`" in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_rejects_pro_mode_on_default_model_and_names_pro_models(self):
        """GPT-6.3 Astra, the chat default, returns 400 on `reasoning.mode`; a user who picks
        pro mode without a model is told which models accept it."""
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )
        default_model = OpenAICog.chat.callback.__defaults__[1]
        assert default_model == "gpt-6.3-astra"

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model=default_model,
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            reasoning_mode="pro",
        )

        create.assert_not_awaited()
        assert 789 not in cog.conversation_histories
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "`gpt-6.3-astra`" in embeds[0].description
        for model in PRO_MODE_MODELS:
            assert f"`{model}`" in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_rejects_connector_preset_on_default_model_before_request(self):
        """The GPT-6 models 400 on an `mcp` tool carrying `connector_id`."""
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=resolve_selected_tools,
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )
        connector = OpenAIMcpPreset(
            name="dropbox",
            kind="connector",
            server_label="Dropbox",
            connector_id="connector_dropbox",
        )

        with patch.dict(
            "discord_openai.config.mcp.OPENAI_MCP_PRESETS", {"dropbox": connector}, clear=True
        ):
            await run_chat_command(
                cog,
                ctx,
                prompt="hi",
                persona="You are helpful.",
                model="gpt-6.3-astra",
                attachment=None,
                temperature=None,
                top_p=None,
                reasoning_effort=None,
                verbosity=None,
                web_search=False,
                code_interpreter=False,
                file_search=False,
                shell=False,
                mcp="dropbox",
            )

        create.assert_not_awaited()
        assert 789 not in cog.conversation_histories
        ctx.send_followup.assert_awaited_once()
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "`dropbox`" in embeds[0].description
        assert "`gpt-6.3-astra`" in embeds[0].description
        assert "`remote_mcp`" in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_rejects_fast_mode_on_unpriced_model_before_request(self):
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model="gpt-5.5-pro",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            service_tier="fast",
        )

        create.assert_not_awaited()
        assert 789 not in cog.conversation_histories
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "Fast mode is not offered for `gpt-5.5-pro`" in embeds[0].description
        assert "`gpt-6.3-astra`" in embeds[0].description
        # Pricing rows kept for shut-down ids are not offered as fast-mode models.
        assert "`gpt-5`" not in embeds[0].description
        assert "`o3`" not in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_sends_fast_service_tier_and_renders_it(self):
        reply_view = MagicMock()
        response = _make_response(response_id="resp_fast", output=[], output_text="Done")
        response.service_tier = "priority"
        create = AsyncMock(return_value=response)
        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=reply_view),
            _track_and_append_cost=MagicMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=MagicMock()),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Quick answer",
            persona="You are helpful.",
            model="gpt-5.6-sol",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            service_tier="fast",
        )

        payload = create.await_args.kwargs
        assert payload["service_tier"] == "fast"
        intro_description = ctx.send_followup.await_args.kwargs["embeds"][0].description
        assert "**Service Tier:** fast" in intro_description
        assert cog.conversation_histories[789].service_tier == "fast"

    @pytest.mark.asyncio
    async def test_chat_command_never_sends_the_standard_tier(self):
        response = _make_response(response_id="resp_std", output=[], output_text="Done")
        create = AsyncMock(return_value=response)
        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=MagicMock()),
            _track_and_append_cost=MagicMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=MagicMock()),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model="gpt-5.6-sol",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            service_tier="standard",
        )

        assert "service_tier" not in create.await_args.kwargs
        assert (
            "**Service Tier:**" not in ctx.send_followup.await_args.kwargs["embeds"][0].description
        )

    @pytest.mark.asyncio
    async def test_chat_command_sends_pro_mode_and_renders_it(self):
        reply_view = MagicMock()
        response = _make_response(response_id="resp_pro", output=[], output_text="Done")
        create = AsyncMock(return_value=response)
        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=reply_view),
            _track_and_append_cost=MagicMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=MagicMock()),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Think hard",
            persona="You are helpful.",
            model="gpt-5.6-sol",
            attachment=None,
            temperature=0.7,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            reasoning_mode="pro",
        )

        payload = create.await_args.kwargs
        assert payload["reasoning"]["mode"] == "pro"
        assert "effort" not in payload["reasoning"]
        # Pro with no effort reasons at the API default, which 400s on temperature.
        assert "temperature" not in payload
        intro_description = ctx.send_followup.await_args.kwargs["embeds"][0].description
        assert "**Reasoning Mode:** pro" in intro_description
        assert "**Temperature:**" not in intro_description
        assert cog.conversation_histories[789].reasoning["mode"] == "pro"

    @pytest.mark.asyncio
    async def test_chat_command_sends_the_gpt_6_3_astra_request_shape(self):
        """The request body for GPT-6.3 Astra: no sampling parameters, the chosen effort in
        `reasoning` without a mode, `service_tier: fast`, `text.verbosity` and the 24h
        prompt-cache retention."""
        response = _make_response(response_id="resp_63", output=[], output_text="Done")
        response.service_tier = "fast"
        create = AsyncMock(return_value=response)
        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=MagicMock()),
            _track_and_append_cost=MagicMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=MagicMock()),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Plan this",
            persona="You are helpful.",
            model="gpt-6.3-astra",
            attachment=None,
            temperature=0.7,
            top_p=0.9,
            reasoning_effort="max",
            verbosity="low",
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            service_tier="fast",
        )

        payload = create.await_args.kwargs
        assert payload["model"] == "gpt-6.3-astra"
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert payload["reasoning"] == {"effort": "max", "summary": "auto"}
        assert payload["service_tier"] == "fast"
        assert payload["text"] == {"verbosity": "low"}
        assert payload["prompt_cache_retention"] == "24h"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
    async def test_chat_command_sends_the_gpt_6_2_request_shape(self, model):
        """The request body for the GPT-6.2 models: no sampling parameters, the chosen effort
        and pro mode in `reasoning`, `service_tier: fast`, `text.verbosity` and the 24h
        prompt-cache retention."""
        response = _make_response(response_id="resp_62", output=[], output_text="Done")
        response.service_tier = "fast"
        create = AsyncMock(return_value=response)
        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=MagicMock()),
            _track_and_append_cost=MagicMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=MagicMock()),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Plan this",
            persona="You are helpful.",
            model=model,
            attachment=None,
            temperature=0.7,
            top_p=0.9,
            reasoning_effort="low",
            verbosity="low",
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
            reasoning_mode="pro",
            service_tier="fast",
        )

        payload = create.await_args.kwargs
        assert payload["model"] == model
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert payload["reasoning"] == {"summary": "auto", "mode": "pro", "effort": "low"}
        assert payload["service_tier"] == "fast"
        assert payload["text"] == {"verbosity": "low"}
        assert payload["prompt_cache_retention"] == "24h"

    @pytest.mark.asyncio
    async def test_chat_command_rejects_effort_none_on_gpt_6_2_before_request(self):
        create = AsyncMock()
        cog = SimpleNamespace(
            conversation_histories={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
        )
        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="hi",
            persona="You are helpful.",
            model="gpt-6.2-astra",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort="none",
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
        )

        create.assert_not_awaited()
        kwargs = ctx.send_followup.await_args.kwargs
        embeds = kwargs.get("embeds") or [kwargs["embed"]]
        assert embeds[0].title == "Error"
        assert "`none`" in embeds[0].description
        assert "`gpt-6.2-astra`" in embeds[0].description

    @pytest.mark.asyncio
    async def test_chat_command_renders_zero_numeric_params(self):
        reply_message = MagicMock()
        reply_view = MagicMock()
        response = _make_response(response_id="resp_done", output=[], output_text="Done")

        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(return_value=response))
            ),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=reply_view),
            _track_and_append_cost=MagicMock(),
        )

        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value=reply_message),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Render zero values",
            persona="You are helpful.",
            model="gpt-5.4",
            attachment=None,
            temperature=0.0,
            top_p=0.0,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
        )

        embeds = ctx.send_followup.await_args.kwargs["embeds"]
        intro_description = embeds[0].description
        assert "**Temperature:** 0.0" in intro_description
        assert "**Nucleus Sampling:** 0.0" in intro_description

    @pytest.mark.asyncio
    async def test_chat_batches_long_response_with_sidecar_without_plain_text_fallback(self):
        reply_view = MagicMock()
        response = _make_response(
            response_id="resp_done",
            output=[],
            output_text="Long response. " + ("x" * 9000),
        )

        def append_cost(embeds, *_args, **_kwargs):
            embeds.append(Embed(description="cost sidecar"))

        cog = SimpleNamespace(
            conversation_histories={},
            views={},
            last_view_messages={},
            daily_costs={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(return_value=response))
            ),
            resolve_selected_tools=MagicMock(return_value=([], None)),
            _prune_runtime_state=AsyncMock(),
            _cleanup_conversation=AsyncMock(),
            _create_mcp_approval_view=MagicMock(),
            _create_button_view=MagicMock(return_value=reply_view),
            _track_and_append_cost=MagicMock(side_effect=append_cost),
        )

        ctx = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel_id=456,
            interaction=SimpleNamespace(id=789),
            defer=AsyncMock(),
            send_followup=AsyncMock(return_value="message"),
        )

        await run_chat_command(
            cog,
            ctx,
            prompt="Long please",
            persona="You are helpful.",
            model="gpt-5.4",
            attachment=None,
            temperature=None,
            top_p=None,
            reasoning_effort=None,
            verbosity=None,
            web_search=False,
            code_interpreter=False,
            file_search=False,
            shell=False,
            mcp=None,
        )

        assert ctx.send_followup.await_count > 1
        assert all("embeds" in call.kwargs for call in ctx.send_followup.await_args_list)
        assert all("content" not in call.kwargs for call in ctx.send_followup.await_args_list)
        assert ctx.send_followup.await_args_list[-1].kwargs["view"] is reply_view


class TestHandleOnMessage:
    @pytest.mark.asyncio
    async def test_blocks_followup_while_mcp_approval_pending(self):
        conversation = ResponseParameters(
            model="gpt-5.4",
            input=[],
            conversation_starter_id=123,
            channel_id=456,
            conversation_id=789,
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
        message = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel=SimpleNamespace(id=456),
            reply=AsyncMock(),
        )
        cog = SimpleNamespace(
            bot=SimpleNamespace(user=SimpleNamespace(id=999)),
            conversation_histories={789: conversation},
            _prune_runtime_state=AsyncMock(),
            logger=MagicMock(),
        )

        await handle_on_message(cog, message)

        message.reply.assert_awaited_once()


class TestHandleNewMessageInConversation:
    @pytest.mark.asyncio
    async def test_followup_failure_removes_stale_conversation_history(self):
        conversation = ResponseParameters(
            model="gpt-5.4",
            input=[],
            conversation_starter_id=123,
            channel_id=456,
            conversation_id=789,
        )
        message = SimpleNamespace(
            author=SimpleNamespace(id=123),
            channel=SimpleNamespace(),
            content="hi",
            attachments=[],
            stickers=[],
            id=111,
            reply=AsyncMock(),
        )
        cog = SimpleNamespace(
            logger=MagicMock(),
            conversation_histories={789: conversation},
            openai_client=SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("boom")))
            ),
            resolve_selected_tools=MagicMock(return_value=([{"type": "web_search"}], None)),
            _cleanup_conversation=AsyncMock(),
        )

        with patch("discord_openai.cogs.openai.chat.keep_typing", new=AsyncMock()):
            await handle_new_message_in_conversation(cog, message, conversation)

        assert 789 not in cog.conversation_histories
        cog._cleanup_conversation.assert_awaited_once_with(123, 789)
        message.reply.assert_awaited_once()
        assert "Cleanup removed stale conversation id" in cog.logger.info.call_args.args[0]


class TestHandleMcpApprovalAction:
    @pytest.mark.asyncio
    async def test_approval_updates_response_chain_and_edits_message(self):
        conversation = ResponseParameters(
            model="gpt-5.4",
            input=[],
            tools=[{"type": "web_search"}],
            tool_names=["web_search"],
            mcp_preset_names=["github"],
            conversation_id=42,
            response_id_history=[],
            pending_mcp_approval={
                "approval_request_id": "mcpr_1",
                "request_response_id": "resp_pending",
                "server_label": "GitHub",
                "tool_name": "create_issue",
                "arguments": '{"title":"Bug"}',
                "intro_title": "Conversation Started",
                "intro_description": "**Prompt:** hi",
                "attachment_url": None,
                "input_tokens": 100,
                "output_tokens": 25,
                "cached_tokens": 5,
                "cache_write_tokens": 7,
                "reasoning_tokens": 3,
                "tool_call_counts": {},
            },
        )
        final_response = _make_response(
            response_id="resp_final",
            output=[],
            output_text="Created the issue.",
            usage=_make_usage(
                input_tokens=20,
                output_tokens=10,
                cached_tokens=2,
                cache_write_tokens=4,
                reasoning_tokens=1,
            ),
        )
        reply_view = MagicMock()
        message = MagicMock()
        message.edit = AsyncMock()

        cog = SimpleNamespace(
            views={},
            last_view_messages={},
            logger=MagicMock(),
            openai_client=SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(return_value=final_response))
            ),
            resolve_selected_tools=MagicMock(
                return_value=(
                    [{"type": "web_search"}, {"type": "mcp", "server_label": "GitHub"}],
                    None,
                )
            ),
            _track_daily_cost=MagicMock(return_value=2.34),
            _create_button_view=MagicMock(return_value=reply_view),
            _create_mcp_approval_view=MagicMock(),
            _prune_runtime_state=AsyncMock(),
        )
        interaction = SimpleNamespace(
            user=SimpleNamespace(id=123),
            channel=SimpleNamespace(),
            message=message,
            followup=SimpleNamespace(send=AsyncMock()),
        )

        with (
            patch("discord_openai.cogs.openai.chat.keep_typing", new=AsyncMock()),
            patch("discord_openai.cogs.openai.chat.SHOW_COST_EMBEDS", True),
        ):
            await handle_mcp_approval_action(cog, interaction, conversation, approve=True)

        # Cache-write tokens are billed in the cost; the line sums both responses' usage.
        assert cog._track_daily_cost.call_args.kwargs["cache_write_tokens"] == 4
        edited_embeds = message.edit.await_args.kwargs["embeds"]
        assert edited_embeds[-1].description == (
            "$0.0008 · 120 in (7 cached) / 35 out (4 thinking) · $2.34 today"
        )

        request_payload = cog.openai_client.responses.create.await_args.kwargs
        assert request_payload["previous_response_id"] == "resp_pending"
        assert request_payload["input"] == [
            {
                "type": "mcp_approval_response",
                "approve": True,
                "approval_request_id": "mcpr_1",
            }
        ]
        assert conversation.previous_response_id == "resp_final"
        assert conversation.response_id_history == ["resp_final"]
        assert conversation.pending_mcp_approval is None
        message.edit.assert_awaited_once()
        assert message.edit.await_args.kwargs["view"] is reply_view
        assert cog.views[42][1] is reply_view
        assert cog.last_view_messages[42][1] is message


def _followup_conversation_and_message(*, content: str, stickers: list):
    conversation = ResponseParameters(
        model="gpt-6-astra",
        input=[],
        conversation_starter_id=123,
        channel_id=456,
        conversation_id=789,
    )
    message = SimpleNamespace(
        author=SimpleNamespace(id=123),
        channel=SimpleNamespace(),
        content=content,
        attachments=[],
        stickers=stickers,
        id=111,
        reply=AsyncMock(),
    )
    return conversation, message


@pytest.mark.asyncio
async def test_sticker_only_followup_sends_the_sticker_name():
    """A sticker-only message has no text and no attachments. It used to be sent as an
    empty input (400 "Missing required parameter: 'input'"), and the error path removed
    the conversation; the sticker's name is now the follow-up's input."""
    conversation, message = _followup_conversation_and_message(
        content="", stickers=[SimpleNamespace(name="EEYUP")]
    )
    cog = SimpleNamespace(
        logger=MagicMock(),
        conversation_histories={789: conversation},
        _cleanup_conversation=AsyncMock(),
    )

    with patch(
        "discord_openai.cogs.openai.chat._run_followup_response", AsyncMock()
    ) as run_followup:
        await handle_new_message_in_conversation(cog, message, conversation)

    assert run_followup.await_args.kwargs["input_content"] == "[Sticker: EEYUP]"
    cog._cleanup_conversation.assert_not_awaited()
    assert cog.conversation_histories == {789: conversation}


@pytest.mark.asyncio
async def test_followup_with_nothing_to_send_is_ignored_and_keeps_the_conversation():
    """A message with no text, no sticker and no attachment would be an empty input,
    which the Responses API rejects; it is ignored and the conversation stays open."""
    conversation, message = _followup_conversation_and_message(content="", stickers=[])
    create = AsyncMock()
    cog = SimpleNamespace(
        logger=MagicMock(),
        conversation_histories={789: conversation},
        openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        _cleanup_conversation=AsyncMock(),
    )

    await handle_new_message_in_conversation(cog, message, conversation)

    create.assert_not_awaited()
    message.reply.assert_not_awaited()
    cog._cleanup_conversation.assert_not_awaited()
    assert cog.conversation_histories == {789: conversation}


# --- Audio attachments (input_audio on AUDIO_INPUT_MODELS) ---

_AUDIO_URL = "https://cdn.example/voice-message.ogg"


def _audio_attachment(*, size: int = 4096, content_type: str = "audio/ogg"):
    return SimpleNamespace(
        url=_AUDIO_URL, filename="voice-message.ogg", size=size, content_type=content_type
    )


def _audio_block(data: bytes) -> dict:
    return {
        "type": "input_audio",
        "audio_url": "data:audio/ogg;base64," + base64.b64encode(data).decode(),
    }


def _chat_cog(create):
    return SimpleNamespace(
        conversation_histories={},
        views={},
        last_view_messages={},
        daily_costs={},
        logger=MagicMock(),
        openai_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        resolve_selected_tools=MagicMock(return_value=([], None)),
        _prune_runtime_state=AsyncMock(),
        _cleanup_conversation=AsyncMock(),
        _strip_previous_view=AsyncMock(),
        _create_mcp_approval_view=MagicMock(),
        _create_button_view=MagicMock(return_value=MagicMock()),
        _track_and_append_cost=MagicMock(),
    )


def _chat_ctx():
    return SimpleNamespace(
        author=SimpleNamespace(id=123),
        channel_id=456,
        interaction=SimpleNamespace(id=789),
        defer=AsyncMock(),
        send_followup=AsyncMock(return_value=MagicMock()),
    )


async def _run_chat_with_attachment(cog, ctx, *, model: str, attachment):
    await run_chat_command(
        cog,
        ctx,
        prompt="What is said?",
        persona="You are helpful.",
        model=model,
        attachment=attachment,
        temperature=None,
        top_p=None,
        reasoning_effort=None,
        verbosity=None,
        web_search=False,
        code_interpreter=False,
        file_search=False,
        shell=False,
    )


class TestAudioAttachments:
    @pytest.mark.asyncio
    async def test_chat_command_sends_audio_as_inline_input_audio(self):
        create = AsyncMock(return_value=_make_response(response_id="r1", output=[]))
        cog, ctx = _chat_cog(create), _chat_ctx()
        fetch = AsyncMock(return_value=b"ogg bytes")

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await _run_chat_with_attachment(
                cog, ctx, model="gpt-6.3-astra", attachment=_audio_attachment()
            )

        fetch.assert_awaited_once_with(_AUDIO_URL)
        assert create.await_args.kwargs["input"] == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is said?"},
                    _audio_block(b"ogg bytes"),
                ],
            }
        ]
        # The stored conversation keeps the attachment URL, not the audio.
        conversation = cog.conversation_histories[789]
        assert conversation.input == []
        assert "base64" not in repr(conversation.last_user_input)
        assert _AUDIO_URL in repr(conversation.last_user_input)

    @pytest.mark.parametrize(
        ("content_type", "url", "block"),
        [
            (
                "image/png",
                "https://cdn.example/a.png",
                {"type": "input_image", "image_url": "https://cdn.example/a.png"},
            ),
            (
                "application/pdf",
                "https://cdn.example/a.pdf",
                {"type": "input_file", "file_url": "https://cdn.example/a.pdf"},
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_image_and_document_blocks_are_unchanged(self, content_type, url, block):
        create = AsyncMock(return_value=_make_response(response_id="r1", output=[]))
        cog, ctx = _chat_cog(create), _chat_ctx()
        attachment = SimpleNamespace(url=url, filename="a", size=10, content_type=content_type)
        fetch = AsyncMock()

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await _run_chat_with_attachment(cog, ctx, model="gpt-6.3-astra", attachment=attachment)

        fetch.assert_not_awaited()
        assert create.await_args.kwargs["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "What is said?"}, block]}
        ]

    @pytest.mark.asyncio
    async def test_chat_command_refuses_audio_on_a_model_without_audio_input(self):
        create = AsyncMock()
        cog, ctx = _chat_cog(create), _chat_ctx()
        fetch = AsyncMock()

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await _run_chat_with_attachment(
                cog, ctx, model="gpt-6.2-astra", attachment=_audio_attachment()
            )

        create.assert_not_awaited()
        fetch.assert_not_awaited()
        assert cog.conversation_histories == {}
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert embed.title == "Error"
        assert "`gpt-6.2-astra`" in embed.description
        assert "GPT-6.3 Astra" in embed.description

    @pytest.mark.asyncio
    async def test_chat_command_refuses_oversize_audio_before_download(self):
        create = AsyncMock()
        cog, ctx = _chat_cog(create), _chat_ctx()
        fetch = AsyncMock()

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await _run_chat_with_attachment(
                cog,
                ctx,
                model="gpt-6.3-astra",
                attachment=_audio_attachment(size=40 * 1024 * 1024),
            )

        create.assert_not_awaited()
        fetch.assert_not_awaited()
        assert cog.conversation_histories == {}
        assert "`voice-message.ogg`" in ctx.send_followup.await_args.kwargs["embed"].description

    @pytest.mark.asyncio
    async def test_chat_command_failed_audio_download_replies_with_an_error(self):
        create = AsyncMock()
        cog, ctx = _chat_cog(create), _chat_ctx()
        fetch = AsyncMock(side_effect=Exception("Failed to download the attachment (status 404)."))

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await _run_chat_with_attachment(
                cog, ctx, model="gpt-6.3-astra", attachment=_audio_attachment()
            )

        create.assert_not_awaited()
        assert cog.conversation_histories == {}
        cog._cleanup_conversation.assert_awaited_once_with(123, 789)
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert "Failed to download the attachment (status 404)." in embed.description

    @pytest.mark.asyncio
    async def test_voice_message_followup_sends_input_audio(self):
        """A Discord voice message has an audio/ogg attachment and no text."""
        conversation, message = _followup_conversation_and_message(content="", stickers=[])
        conversation.model = "gpt-6.3-astra"
        message.attachments = [_audio_attachment()]
        create = AsyncMock(return_value=_make_response(response_id="r2", output=[]))
        cog = _chat_cog(create)
        cog.conversation_histories[789] = conversation
        fetch = AsyncMock(return_value=b"voice")

        with (
            patch("discord_openai.util.fetch_attachment_bytes", fetch),
            patch("discord_openai.cogs.openai.chat.keep_typing", new=AsyncMock()),
        ):
            await handle_new_message_in_conversation(cog, message, conversation)

        assert create.await_args.kwargs["input"] == [
            {"role": "user", "content": [_audio_block(b"voice")]}
        ]
        assert conversation.previous_response_id == "r2"
        assert conversation.input == []
        assert "base64" not in repr(conversation.last_user_input)
        assert cog.conversation_histories == {789: conversation}

    @pytest.mark.asyncio
    async def test_regenerate_downloads_the_audio_again(self):
        conversation, _ = _followup_conversation_and_message(content="", stickers=[])
        conversation.model = "gpt-6.3-astra"
        conversation.set_last_user_input(
            build_input_content("Again?", [_audio_attachment()]), message_id=111
        )
        create = AsyncMock(return_value=_make_response(response_id="r3", output=[]))
        cog = _chat_cog(create)
        interaction = SimpleNamespace(
            user=SimpleNamespace(id=123), channel=SimpleNamespace(send=AsyncMock())
        )
        fetch = AsyncMock(return_value=b"voice")

        with (
            patch("discord_openai.util.fetch_attachment_bytes", fetch),
            patch("discord_openai.cogs.openai.chat.keep_typing", new=AsyncMock()),
        ):
            await regenerate_conversation_response(cog, interaction, conversation)

        fetch.assert_awaited_once_with(_AUDIO_URL)
        assert create.await_args.kwargs["input"][0]["content"][1] == _audio_block(b"voice")

    @pytest.mark.asyncio
    async def test_followup_refuses_audio_on_a_model_without_audio_input(self):
        conversation, message = _followup_conversation_and_message(content="hi", stickers=[])
        conversation.model = "gpt-6.2-astra"
        message.attachments = [_audio_attachment()]
        create = AsyncMock()
        cog = _chat_cog(create)
        cog.conversation_histories[789] = conversation
        fetch = AsyncMock()

        with patch("discord_openai.util.fetch_attachment_bytes", fetch):
            await handle_new_message_in_conversation(cog, message, conversation)

        create.assert_not_awaited()
        fetch.assert_not_awaited()
        cog._cleanup_conversation.assert_not_awaited()
        assert cog.conversation_histories == {789: conversation}
        embed = message.reply.await_args.kwargs["embed"]
        assert embed.title == "Error"
        assert "GPT-6.3 Astra" in embed.description

    @pytest.mark.asyncio
    async def test_followup_refuses_oversize_audio_and_keeps_the_conversation(self):
        conversation, message = _followup_conversation_and_message(content="", stickers=[])
        conversation.model = "gpt-6.3-astra"
        message.attachments = [_audio_attachment(size=40 * 1024 * 1024)]
        create = AsyncMock()
        cog = _chat_cog(create)
        cog.conversation_histories[789] = conversation

        await handle_new_message_in_conversation(cog, message, conversation)

        create.assert_not_awaited()
        cog._cleanup_conversation.assert_not_awaited()
        assert cog.conversation_histories == {789: conversation}
        assert "`voice-message.ogg`" in message.reply.await_args.kwargs["embed"].description
