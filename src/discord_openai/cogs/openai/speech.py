import io
from typing import Any, cast

from discord import ApplicationContext, Attachment, Colour, Embed, File

from ...config.auth import SHOW_COST_EMBEDS
from ...cost_line import count_label
from ...util import (
    REASONING_EFFORT_LOW,
    STT_TRANSLATION_MODEL,
    audio_media_type,
    build_input_audio_block,
    build_safety_identifier,
    calculate_stt_cost,
    calculate_tts_cost,
    estimate_audio_duration_seconds,
    fetch_attachment_bytes,
    format_openai_error,
    inline_audio_size_error,
    truncate_text,
)
from .embed_delivery import send_embed_batches
from .embeds import append_flat_pricing_embed, error_embed
from .models import TextToSpeechParameters
from .tooling import extract_tool_info

STT_TRANSLATION_INSTRUCTIONS = (
    "Translate the speech in the audio into English. Reply with the translation only."
)


async def run_tts_command(
    cog,
    ctx: ApplicationContext,
    input: str,
    model: str,
    voice: str,
    instructions: str,
    response_format: str,
    speed: float,
) -> None:
    """Run the /openai-tools tts command."""
    await ctx.defer()

    params = TextToSpeechParameters(input, model, voice, instructions, response_format, speed)
    try:
        response = await cog.openai_client.audio.speech.create(**params.to_dict())
        speech_bytes = response.content

        description = (
            f"**Text:** {truncate_text(params.input, 1500)}\n"
            f"**Model:** {params.model}\n"
            f"**Voice:** {params.voice}\n"
            + (
                f"**Instructions:** {truncate_text(instructions, 500)}\n"
                if params.instructions
                else ""
            )
            + f"**Response Format:** {response_format}\n"
            + f"**Speed:** {params.speed}\n"
        )

        embed = Embed(
            title="Text-to-Speech Generation",
            description=description,
            color=Colour.blue(),
        )

        embeds = [embed]
        tts_cost = calculate_tts_cost(model, len(input))
        daily_cost = cog._track_daily_cost_direct(
            ctx.author.id,
            "tts",
            model,
            tts_cost,
            f"characters={len(input)} | voice={params.voice}",
        )
        if SHOW_COST_EMBEDS:
            append_flat_pricing_embed(
                embeds,
                tts_cost,
                daily_cost,
                [count_label(len(input), "char"), params.voice],
            )

        await send_embed_batches(
            ctx.send_followup,
            embeds=embeds,
            file=File(io.BytesIO(speech_bytes), filename=f"{voice}_speech.{response_format}"),
            logger=cog.logger,
        )
    except Exception as e:
        await send_embed_batches(
            ctx.send_followup,
            embed=error_embed(format_openai_error(e)),
            logger=cog.logger,
        )


async def run_stt_command(
    cog,
    ctx: ApplicationContext,
    attachment: Attachment,
    model: str,
    action: str,
) -> None:
    """Run the /openai-tools stt command.

    ``model`` applies to transcription only; translation runs on STT_TRANSLATION_MODEL.
    """
    await ctx.defer()

    if action == "translation":
        await run_stt_translation(cog, ctx, attachment)
        return

    try:
        speech_bytes = await fetch_attachment_bytes(attachment.url)
        speech_file = (attachment.filename, speech_bytes)
        if model == "gpt-4o-transcribe-diarize":
            response = await cog.openai_client.audio.transcriptions.create(
                model=model,
                file=speech_file,
                chunking_strategy=cast(Any, "auto"),
                response_format=cast(Any, "diarized_json"),
            )
        else:
            response = await cog.openai_client.audio.transcriptions.create(
                model=model,
                file=speech_file,
            )

        segments = getattr(response, "segments", None)
        if model == "gpt-4o-transcribe-diarize" and segments:
            lines = []
            for seg in segments:
                speaker = getattr(seg, "speaker", "Unknown")
                text = getattr(seg, "text", "").strip()
                if text:
                    lines.append(f"**{speaker}:** {text}")
            transcription_text = truncate_text("\n".join(lines), 3500)
        else:
            transcription_text = truncate_text(getattr(response, "text", None), 3500)
        description = (
            f"**Model:** {model}\n"
            + f"**Action:** {action}\n"
            + (f"**Output:**\n{transcription_text}\n" if transcription_text else "")
        )
        embed = Embed(title="Speech-to-Text", description=description, color=Colour.blue())

        embeds = [embed]
        est_duration = estimate_audio_duration_seconds(attachment.size, attachment.filename)
        stt_cost = calculate_stt_cost(model, est_duration)
        daily_cost = cog._track_daily_cost_direct(
            ctx.author.id,
            "stt",
            model,
            stt_cost,
            f"file={attachment.filename} | size={attachment.size}"
            f" | est_duration={est_duration:.1f}s",
        )
        if SHOW_COST_EMBEDS:
            append_flat_pricing_embed(
                embeds,
                stt_cost,
                daily_cost,
                [f"~{est_duration:.0f}s audio", model],
            )

        await send_embed_batches(
            ctx.send_followup,
            embeds=embeds,
            file=File(io.BytesIO(speech_bytes), filename=attachment.filename),
            logger=cog.logger,
        )
    except Exception as e:
        await send_embed_batches(
            ctx.send_followup,
            embed=error_embed(format_openai_error(e)),
            logger=cog.logger,
        )


def build_stt_translation_request(
    audio: bytes, media_type: str, safety_identifier: str | None
) -> dict[str, Any]:
    """Return the Responses request that translates ``audio`` into English.

    The audio goes inline as an ``input_audio`` data URL. Nothing chains from this
    request, so it is not stored; the model rejects sampling parameters, so none are sent.
    """
    payload: dict[str, Any] = {
        "model": STT_TRANSLATION_MODEL,
        "instructions": STT_TRANSLATION_INSTRUCTIONS,
        "input": [{"role": "user", "content": [build_input_audio_block(audio, media_type)]}],
        "reasoning": {"effort": REASONING_EFFORT_LOW},
        "store": False,
    }
    if safety_identifier is not None:
        payload["safety_identifier"] = safety_identifier
    return payload


async def run_stt_translation(cog, ctx: ApplicationContext, attachment: Attachment) -> None:
    """Translate an audio attachment into English with one Responses request."""
    media_type = audio_media_type(getattr(attachment, "content_type", None), attachment.filename)
    if media_type is None:
        await send_embed_batches(
            ctx.send_followup,
            embed=error_embed(
                "Translation needs an audio or video file: MP3, MP4, MPEG, M4A, WAV, WebM or Ogg."
            ),
            logger=cog.logger,
        )
        return
    size_error = inline_audio_size_error(attachment.size, media_type, attachment.filename)
    if size_error:
        await send_embed_batches(
            ctx.send_followup, embed=error_embed(size_error), logger=cog.logger
        )
        return

    try:
        speech_bytes = await fetch_attachment_bytes(attachment.url)
        response = await cog.openai_client.responses.create(
            **build_stt_translation_request(
                speech_bytes, media_type, build_safety_identifier(ctx.author.id)
            )
        )
        translation = (getattr(response, "output_text", None) or "").strip()
        status = getattr(response, "status", None) or "unknown"
        if translation:
            description = (
                f"**Model:** {STT_TRANSLATION_MODEL}\n"
                "**Action:** translation\n"
                f"**Output:**\n{truncate_text(translation, 3500)}\n"
            )
            if status == "incomplete":
                description += (
                    "\n**Note:** the response ended early, so the translation is incomplete.\n"
                )
            embeds = [Embed(title="Speech-to-Text", description=description, color=Colour.blue())]
        else:
            embeds = [error_embed(f"No translation was returned (response status: {status}).")]
        # Audio input is billed as input tokens at the model's text rates.
        cog._track_and_append_cost(
            embeds,
            ctx.author.id,
            STT_TRANSLATION_MODEL,
            response,
            extract_tool_info(response),
            command="stt",
        )
        await send_embed_batches(
            ctx.send_followup,
            embeds=embeds,
            file=(
                File(io.BytesIO(speech_bytes), filename=attachment.filename)
                if translation
                else None
            ),
            logger=cog.logger,
        )
    except Exception as e:
        await send_embed_batches(
            ctx.send_followup,
            embed=error_embed(format_openai_error(e)),
            logger=cog.logger,
        )
