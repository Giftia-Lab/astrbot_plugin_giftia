"""Hosted video reads for OpenAI's Responses API."""

import asyncio
import base64

from openai import AsyncOpenAI, OpenAIError

from astrbot.api import logger
from astrbot.api.provider import LLMResponse

from .provider_health import ProviderCapabilityError


async def read_openai_video(
    client: AsyncOpenAI | None, model: str, video_url: str, prompt: str
) -> LLMResponse:
    """Analyze the prepared MP4 and release the temporary upload after each attempt.

    Args:
        client: OpenAI client owned by the selected AstrBot provider.
        model: Configured model name, including any gateway namespace.
        video_url: Inline MP4 prepared by the media captioner.
        prompt: Caption instructions including the user's question.

    Returns:
        An AstrBot response with usage, and text only for a successful video read.

    Raises:
        ProviderCapabilityError: The gateway cannot handle this video request.
        ValueError: The video is missing or not an inline MP4.
        RuntimeError: The request failed.
    """
    if not isinstance(client, AsyncOpenAI):
        raise ProviderCapabilityError("Video reads require an OpenAI provider")
    if not video_url.startswith(("data:video/mp4;base64,", "base64://")):
        raise ValueError("Expected an inline MP4 video")

    # Keep the same project across upload, read and deletion if AstrBot rotates
    # the provider's key concurrently. The shared transport belongs to AstrBot.
    client = client.with_options(max_retries=0)
    data = await asyncio.to_thread(
        base64.b64decode,
        video_url.removeprefix("data:video/mp4;base64,").removeprefix("base64://"),
        validate=True,
    )
    if not data:
        raise ValueError("Empty MP4 video")

    file_id = None
    try:
        upload = await client.files.create(
            file=("clip.mp4", data, "video/mp4"),
            purpose="user_data",
            expires_after={"anchor": "created_at", "seconds": 3600},
        )
        file_id = upload.id
        if not file_id:
            raise ProviderCapabilityError("Video upload returned no file ID")
        response = await client.responses.create(
            model=model,
            store=False,
            instructions="请使用 video_read 查看视频画面，有音轨时结合声音。仅根据实际读到的内容作答。",
            tools=[{"type": "video_read", "execution": "server"}],
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_video_reference",
                            "execution": "server",
                            "file_id": file_id,
                        },
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
        )
    except OpenAIError as exc:
        status = getattr(exc, "status_code", None)
        # A chat gateway can lack Files or video_read without being offline.
        if status in (400, 403, 404, 405, 413, 415, 422, 501):
            raise ProviderCapabilityError(
                f"OpenAI video request rejected (HTTP {status}). Check Files and Responses video_read support"
            ) from exc
        raise RuntimeError(
            f"OpenAI video request failed ({type(exc).__name__}, status={status})"
        ) from exc
    finally:
        if file_id:
            try:
                deleted = await client.files.delete(file_id, timeout=10)
                if not deleted.deleted:
                    logger.warning("OpenAI did not confirm temporary video deletion")
            except Exception as exc:
                logger.warning(
                    "Temporary video deletion failed (%s)", type(exc).__name__
                )

    # A relay may silently drop the tool or return only a decoder diagnostic.
    # Keep token accounting but never cache an ungrounded caption in that case.
    text = ""
    if response.status == "completed":
        for item in response.output:
            if item.type != "video_read_call_output" or item.status != "completed":
                continue
            media = getattr(item, "output", None)
            if hasattr(media, "model_dump"):
                media = media.model_dump()
            if isinstance(media, dict) and (media.get("frames") or media.get("audio")):
                text = response.output_text
                break
    if not text:
        logger.warning("OpenAI returned no caption backed by a completed video read")
    return LLMResponse("assistant", completion_text=text, raw_completion=response)
