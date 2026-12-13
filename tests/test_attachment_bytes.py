"""Attachments and generated speech stay in memory, so concurrent requests cannot share a file."""

import asyncio
import base64
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from discord_openai.cogs.openai.image import run_image_command
from discord_openai.cogs.openai.speech import run_stt_command, run_tts_command
from discord_openai.cogs.openai.state import track_and_append_cost
from discord_openai.util import (
    STT_TRANSLATION_MODEL,
    build_safety_identifier,
    fetch_attachment_bytes,
)


@pytest.fixture
def disk(monkeypatch, tmp_path: Path):
    """Point the temp directory and the working directory at empty read-only directories.

    Any attempt to write a file there raises, so a command that writes to disk
    replies with an error embed instead of the expected result.
    """
    temp_root = tmp_path / "temp-root"
    cwd = tmp_path / "cwd"
    temp_root.mkdir()
    cwd.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.chdir(cwd)
    temp_root.chmod(0o500)
    cwd.chmod(0o500)
    yield [temp_root, cwd]
    temp_root.chmod(0o700)
    cwd.chmod(0o700)


def _files_on(disk: list[Path]) -> list[Path]:
    return [entry for directory in disk for entry in directory.iterdir()]


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def read(self) -> bytes:
        # Yield to the event loop so concurrent downloads interleave.
        await asyncio.sleep(0)
        return self._body


class _FakeSession:
    def __init__(self, bodies: dict[str, bytes], status: int = 200):
        self._bodies = bodies
        self._status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url: str) -> _FakeResponse:
        return _FakeResponse(self._status, self._bodies.get(url, b""))


def _patch_session(bodies: dict[str, bytes], status: int = 200):
    return patch(
        "discord_openai.util.aiohttp.ClientSession",
        new=lambda: _FakeSession(bodies, status),
    )


def _ctx():
    return SimpleNamespace(
        author=SimpleNamespace(id=1234),
        defer=AsyncMock(),
        send_followup=AsyncMock(return_value=MagicMock()),
    )


def _sent_file(ctx):
    files = [
        call.kwargs["file"]
        for call in ctx.send_followup.await_args_list
        if call.kwargs.get("file") is not None
    ]
    assert len(files) == 1
    return files[0]


def _speech_cog(**audio):
    return SimpleNamespace(
        logger=MagicMock(),
        openai_client=SimpleNamespace(audio=SimpleNamespace(**audio)),
        _track_daily_cost_direct=MagicMock(return_value=0.01),
    )


def _voice_attachment(url: str):
    return SimpleNamespace(url=url, filename="voice-message.ogg", size=4096)


class TestFetchAttachmentBytes:
    @pytest.mark.asyncio
    async def test_returns_the_body(self):
        with _patch_session({"https://cdn.example/x": b"data"}):
            assert await fetch_attachment_bytes("https://cdn.example/x") == b"data"

    @pytest.mark.asyncio
    async def test_failed_download_raises(self):
        with (
            _patch_session({}, status=404),
            pytest.raises(Exception, match="status 404"),
        ):
            await fetch_attachment_bytes("https://cdn.example/missing")


class TestSpeechToText:
    @pytest.mark.asyncio
    async def test_concurrent_voice_messages_each_send_their_own_audio(self, disk):
        """Discord names every voice message voice-message.ogg."""
        create = AsyncMock(return_value=SimpleNamespace(text="hello"))
        cog = _speech_cog(transcriptions=SimpleNamespace(create=create))
        first_ctx, second_ctx = _ctx(), _ctx()
        bodies = {"https://cdn.example/a": b"first user audio", "https://cdn.example/b": b"second"}

        with _patch_session(bodies):
            await asyncio.gather(
                run_stt_command(
                    cog,
                    first_ctx,
                    _voice_attachment("https://cdn.example/a"),
                    model="gpt-transcribe",
                    action="transcription",
                ),
                run_stt_command(
                    cog,
                    second_ctx,
                    _voice_attachment("https://cdn.example/b"),
                    model="gpt-transcribe",
                    action="transcription",
                ),
            )

        sent = sorted(call.kwargs["file"] for call in create.await_args_list)
        assert sent == [
            ("voice-message.ogg", b"first user audio"),
            ("voice-message.ogg", b"second"),
        ]
        first_reply, second_reply = _sent_file(first_ctx), _sent_file(second_ctx)
        assert first_reply.filename == second_reply.filename == "voice-message.ogg"
        assert first_reply.fp.read() == b"first user audio"
        assert second_reply.fp.read() == b"second"
        assert _files_on(disk) == []

    @pytest.mark.asyncio
    async def test_diarized_transcription_sends_the_attachment_bytes(self, disk):
        create = AsyncMock(return_value=SimpleNamespace(text="hello", segments=None))
        cog = _speech_cog(transcriptions=SimpleNamespace(create=create))
        ctx = _ctx()

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/a"),
                model="gpt-4o-transcribe-diarize",
                action="transcription",
            )

        kwargs = create.await_args.kwargs
        assert kwargs["file"] == ("voice-message.ogg", b"ogg bytes")
        assert kwargs["chunking_strategy"] == "auto"
        assert kwargs["response_format"] == "diarized_json"
        assert _sent_file(ctx).fp.read() == b"ogg bytes"

    @pytest.mark.asyncio
    async def test_failed_download_replies_with_an_error(self, disk):
        create = AsyncMock()
        cog = _speech_cog(transcriptions=SimpleNamespace(create=create))
        ctx = _ctx()

        with _patch_session({}, status=404):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/missing"),
                model="gpt-transcribe",
                action="transcription",
            )

        create.assert_not_awaited()
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert "Failed to download the attachment (status 404)." in embed.description


def _translation_response(
    text="Good afternoon.", status="completed", input_tokens=104, output_tokens=17
):
    return SimpleNamespace(
        id="resp_translation",
        status=status,
        output_text=text,
        output=[],
        service_tier="default",
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
            output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        ),
    )


def _translation_cog(responses_create, translations_create=None):
    cog = SimpleNamespace(
        logger=MagicMock(),
        openai_client=SimpleNamespace(
            responses=SimpleNamespace(create=responses_create),
            audio=SimpleNamespace(
                translations=SimpleNamespace(create=translations_create or AsyncMock())
            ),
        ),
        daily_costs={},
        _track_daily_cost_direct=MagicMock(return_value=0.0),
    )
    cog._track_and_append_cost = lambda *args, **kwargs: track_and_append_cost(cog, *args, **kwargs)
    return cog


def _sent_embeds(ctx):
    kwargs = ctx.send_followup.await_args.kwargs
    return kwargs.get("embeds") or [kwargs["embed"]]


class TestSpeechTranslation:
    """Translation is one Responses request on STT_TRANSLATION_MODEL with inline audio."""

    @pytest.mark.asyncio
    async def test_translation_sends_the_attachment_inline_to_responses(self, disk, monkeypatch):
        monkeypatch.setattr("discord_openai.util.SAFETY_IDENTIFIER_KEY", b"test-key")
        create = AsyncMock(return_value=_translation_response())
        translations_create = AsyncMock()
        cog = _translation_cog(create, translations_create)
        ctx = _ctx()

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/a"),
                model="whisper-1",
                action="translation",
            )

        translations_create.assert_not_awaited()
        kwargs = create.await_args.kwargs
        assert kwargs["model"] == STT_TRANSLATION_MODEL == "gpt-6.3-astra"
        assert kwargs["input"] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "audio_url": "data:audio/ogg;base64,"
                        + base64.b64encode(b"ogg bytes").decode(),
                    }
                ],
            }
        ]
        assert "English" in kwargs["instructions"]
        assert kwargs["reasoning"] == {"effort": "low"}
        assert kwargs["store"] is False
        assert kwargs["safety_identifier"] == build_safety_identifier(1234)
        assert "temperature" not in kwargs
        assert "top_p" not in kwargs
        embed = _sent_embeds(ctx)[0]
        assert "**Model:** gpt-6.3-astra" in embed.description
        assert "Good afternoon." in embed.description
        assert _sent_file(ctx).fp.read() == b"ogg bytes"
        assert _files_on(disk) == []

    @pytest.mark.asyncio
    async def test_translation_sends_no_identifier_without_a_key(self, disk, monkeypatch):
        monkeypatch.setattr("discord_openai.util.SAFETY_IDENTIFIER_KEY", None)
        create = AsyncMock(return_value=_translation_response())
        cog = _translation_cog(create)

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                _ctx(),
                _voice_attachment("https://cdn.example/a"),
                model="gpt-transcribe",
                action="translation",
            )

        assert "safety_identifier" not in create.await_args.kwargs

    @pytest.mark.asyncio
    async def test_translation_cost_comes_from_usage(self, disk):
        create = AsyncMock(return_value=_translation_response(input_tokens=104, output_tokens=17))
        cog = _translation_cog(create)
        ctx = _ctx()

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/a"),
                model="gpt-transcribe",
                action="translation",
            )

        # gpt-6.3-astra: $8 / 1M input (audio included), $40 / 1M output.
        expected = 104 * 8 / 1_000_000 + 17 * 40 / 1_000_000
        assert expected == pytest.approx(0.001512)
        assert next(iter(cog.daily_costs.values()))[0] == pytest.approx(expected)
        cog._track_daily_cost_direct.assert_not_called()
        cost_line = _sent_embeds(ctx)[-1].description
        assert cost_line.startswith("$0.0015")
        assert "104 in / 17 out" in cost_line
        log_line = cog.logger.info.call_args.args[0]
        assert "command=stt" in log_line
        assert "model=gpt-6.3-astra" in log_line

    @pytest.mark.asyncio
    async def test_oversize_attachment_is_refused_before_download(self, disk):
        create = AsyncMock()
        cog = _translation_cog(create)
        ctx = _ctx()
        attachment = SimpleNamespace(
            url="https://cdn.example/a", filename="long.wav", size=40 * 1024 * 1024
        )
        fetch = AsyncMock()

        with patch("discord_openai.cogs.openai.speech.fetch_attachment_bytes", fetch):
            await run_stt_command(
                cog, ctx, attachment, model="gpt-transcribe", action="translation"
            )

        fetch.assert_not_awaited()
        create.assert_not_awaited()
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert embed.title == "Error"
        assert "`long.wav`" in embed.description

    @pytest.mark.parametrize(
        ("content_type", "filename"),
        [(None, "notes.txt"), ("application/pdf", "report.pdf"), ("image/png", "voice")],
    )
    @pytest.mark.asyncio
    async def test_non_audio_attachment_is_refused_before_download(
        self, disk, content_type, filename
    ):
        create = AsyncMock()
        cog = _translation_cog(create)
        ctx = _ctx()
        attachment = SimpleNamespace(
            url="https://cdn.example/a", filename=filename, size=1024, content_type=content_type
        )
        fetch = AsyncMock()

        with patch("discord_openai.cogs.openai.speech.fetch_attachment_bytes", fetch):
            await run_stt_command(
                cog, ctx, attachment, model="gpt-transcribe", action="translation"
            )

        fetch.assert_not_awaited()
        create.assert_not_awaited()
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert embed.title == "Error"
        assert (
            embed.description
            == "Translation needs an audio or video file: MP3, MP4, MPEG, M4A, WAV, WebM or Ogg."
        )
        assert cog.daily_costs == {}

    @pytest.mark.parametrize(
        ("content_type", "filename", "media_type"),
        [
            # The content type alone decides: the file name has no extension.
            ("video/mp4", "clip", "audio/mp4"),
            ("video/webm", "clip", "audio/webm"),
            ("video/mpeg", "clip", "audio/mpeg"),
            # The extension alone decides: Discord sent no content type.
            (None, "clip.mp4", "audio/mp4"),
            (None, "clip.webm", "audio/webm"),
            (None, "clip.mpeg", "audio/mpeg"),
            (None, "clip.mpg", "audio/mpeg"),
        ],
    )
    @pytest.mark.asyncio
    async def test_video_container_is_sent_as_its_audio_type(
        self, disk, content_type, filename, media_type
    ):
        create = AsyncMock(return_value=_translation_response())
        cog = _translation_cog(create)
        attachment = SimpleNamespace(
            url="https://cdn.example/a", filename=filename, size=5, content_type=content_type
        )

        with _patch_session({"https://cdn.example/a": b"bytes"}):
            await run_stt_command(
                cog, _ctx(), attachment, model="gpt-transcribe", action="translation"
            )

        block = create.await_args.kwargs["input"][0]["content"][0]
        assert block["audio_url"].startswith(f"data:{media_type};base64,")

    @pytest.mark.parametrize(("status", "noted"), [("incomplete", True), ("completed", False)])
    @pytest.mark.asyncio
    async def test_incomplete_response_with_text_is_marked(self, disk, status, noted):
        create = AsyncMock(return_value=_translation_response(text="Good", status=status))
        cog = _translation_cog(create)
        ctx = _ctx()

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/a"),
                model="gpt-transcribe",
                action="translation",
            )

        description = _sent_embeds(ctx)[0].description
        assert "**Output:**\nGood\n" in description
        assert ("the translation is incomplete" in description) is noted
        assert _sent_file(ctx) is not None

    @pytest.mark.parametrize(
        ("text", "status"), [("", "incomplete"), (None, "completed"), ("  ", "completed")]
    )
    @pytest.mark.asyncio
    async def test_no_text_replies_with_an_error(self, disk, text, status):
        create = AsyncMock(return_value=_translation_response(text=text, status=status))
        cog = _translation_cog(create)
        ctx = _ctx()

        with _patch_session({"https://cdn.example/a": b"ogg bytes"}):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/a"),
                model="gpt-transcribe",
                action="translation",
            )

        embeds = _sent_embeds(ctx)
        assert embeds[0].title == "Error"
        assert "No translation was returned" in embeds[0].description
        assert f"status: {status}" in embeds[0].description
        assert not any("**Output:**" in (embed.description or "") for embed in embeds)
        assert ctx.send_followup.await_args.kwargs.get("file") is None
        # The tokens were still consumed, so the cost is tracked.
        assert len(cog.daily_costs) == 1

    @pytest.mark.asyncio
    async def test_failed_download_replies_with_an_error(self, disk):
        create = AsyncMock()
        cog = _translation_cog(create)
        ctx = _ctx()

        with _patch_session({}, status=404):
            await run_stt_command(
                cog,
                ctx,
                _voice_attachment("https://cdn.example/missing"),
                model="gpt-transcribe",
                action="translation",
            )

        create.assert_not_awaited()
        embed = ctx.send_followup.await_args.kwargs["embed"]
        assert "Failed to download the attachment (status 404)." in embed.description


class TestTextToSpeech:
    @pytest.mark.asyncio
    async def test_reply_attaches_the_response_audio_without_writing_a_file(self, disk):
        # No write_to_file attribute: calling it would raise AttributeError.
        create = AsyncMock(return_value=SimpleNamespace(content=b"mp3 bytes"))
        cog = _speech_cog(speech=SimpleNamespace(create=create))
        ctx = _ctx()

        await run_tts_command(cog, ctx, "Hi", "gpt-4o-mini-tts", "marin", "", "mp3", 1.0)

        reply = _sent_file(ctx)
        assert reply.filename == "marin_speech.mp3"
        assert reply.fp.read() == b"mp3 bytes"
        assert _files_on(disk) == []


class TestImageEdit:
    @pytest.mark.asyncio
    async def test_edit_sends_the_attachment_bytes(self, disk):
        edit = AsyncMock(side_effect=RuntimeError("stop after request"))
        cog = SimpleNamespace(
            logger=MagicMock(),
            openai_client=SimpleNamespace(images=SimpleNamespace(edit=edit)),
            _track_daily_cost_direct=MagicMock(return_value=0.01),
        )
        attachment = SimpleNamespace(
            url="https://cdn.example/image", filename="image.png", content_type="image/png"
        )

        with _patch_session({"https://cdn.example/image": b"png bytes"}):
            await run_image_command(
                cog,
                _ctx(),
                prompt="Make it blue",
                model="gpt-image-2.5-sunburst",
                quality="low",
                size="1024x1024",
                attachment=attachment,
            )

        assert edit.await_args.kwargs["image"] == ("image.png", b"png bytes")
        assert _files_on(disk) == []
