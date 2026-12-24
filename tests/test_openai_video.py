"""Verify video inspection against the OpenAI SDK without sending any media."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio
from core.llm.call_llm import CallLLM

from astrbot.api.provider import LLMResponse
from astrbot.core.provider.sources.openai_source import ProviderOpenAIOfficial

VIDEO = "data:video/mp4;base64,Y2xpcC1ieXRlcw=="


@pytest_asyncio.fixture
async def video_api():
    """Use AstrBot's real configured SDK client with an in-memory transport."""
    runtime = SimpleNamespace(
        requests=[], upload_status=200, status=200, delete_status=200
    )
    runtime.output = [
        {
            "type": "video_read_call",
            "call_id": "read_1",
            "execution": "server",
            "status": "completed",
        },
        {
            "type": "video_read_call_output",
            "call_id": "read_1",
            "execution": "server",
            "status": "completed",
            "output": {"frames": [{"timestamp_seconds": 0.5}]},
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": '{"caption":"A red bus"}'}],
        },
    ]

    def respond(request):
        runtime.requests.append(request)
        if request.method == "DELETE":
            return httpx.Response(runtime.delete_status, json={"deleted": True})
        if request.url.path == "/v1/files":
            if runtime.upload_status != 200:
                return httpx.Response(runtime.upload_status, json={"error": "no files"})
            # Simulate another message rotating the provider's key mid-request.
            provider.client.api_key = "another-project"
            return httpx.Response(200, json={"object": "file", "id": "file-clip"})
        if runtime.status == "cancel":
            raise asyncio.CancelledError
        if runtime.status != 200:
            return httpx.Response(runtime.status, json={"error": {"message": "denied"}})
        return httpx.Response(
            200,
            json={
                "object": "response",
                "status": "completed",
                "output": runtime.output,
                "usage": {"input_tokens": 42, "output_tokens": 8, "total_tokens": 50},
            },
        )

    with patch.object(
        ProviderOpenAIOfficial,
        "_create_http_client",
        return_value=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ):
        provider = ProviderOpenAIOfficial(
            {
                "id": "vision",
                "type": "openai_chat_completion",
                "model": "gpt-6.3-astra",
                "key": ["test-project"],
                "api_base": "https://gateway.test/v1",
            },
            {},
        )
    runtime.provider = provider
    runtime.generate = AsyncMock(
        return_value=LLMResponse("assistant", '{"caption":"Gemini"}')
    )
    runtime.log = AsyncMock()
    context = SimpleNamespace(
        get_provider_by_id={"vision": provider}.get,
        llm_generate=runtime.generate,
    )
    runtime.caller = CallLLM(
        context,
        None,
        {},
        {"media_caption_provider_ids": ["vision", "gemini"]},
        plugin=SimpleNamespace(db=SimpleNamespace(log_token_usage=runtime.log)),
    )
    try:
        yield runtime
    finally:
        await provider.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_status", [200, 500])
async def test_video_upload_read_and_cleanup_preserve_usage(video_api, delete_status):
    api = video_api
    api.delete_status = delete_status
    health = api.caller.provider_health
    health.prompt_suffix_provider_ids = {"vision"}
    health.prompt_suffix = "Extra instruction"
    caption = await api.caller.call_llm_video_caption(VIDEO, "Which vehicle?")

    assert caption.caption == "A red bus" and caption.media_type == "video"
    api.generate.assert_not_awaited()
    upload, read, _ = api.requests
    assert [(req.method, str(req.url)) for req in api.requests] == [
        ("POST", "https://gateway.test/v1/files"),
        ("POST", "https://gateway.test/v1/responses"),
        ("DELETE", "https://gateway.test/v1/files/file-clip"),
    ]
    assert all(
        req.headers["authorization"] == "Bearer test-project" for req in api.requests
    )
    assert b"clip-bytes" in upload.content and b"video/mp4" in upload.content
    assert b'name="purpose"\r\n\r\nuser_data' in upload.content
    assert b'name="expires_after[seconds]"\r\n\r\n3600' in upload.content
    body = json.loads(read.content)
    assert body["model"] == "gpt-6.3-astra" and body["store"] is False
    assert body["tools"] == [{"type": "video_read", "execution": "server"}]
    ref, prompt = body["input"][0]["content"]
    assert ref == {
        "type": "input_video_reference",
        "file_id": "file-clip",
        "execution": "server",
    }
    assert "Which vehicle?" in prompt["text"] and prompt["text"].endswith(
        health.prompt_suffix
    )
    assert api.log.await_count == 1
    assert api.log.await_args.kwargs["total_tokens"] == 50
    assert api.log.await_args.kwargs["type"] == "video_caption"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, expected_requests",
    [
        ("unsupported", ["POST", "POST", "DELETE"]),
        ("no_files", ["POST"]),
        ("no_read", ["POST", "POST", "DELETE"] * 2),
        ("disabled", []),
        ("older_gpt", []),
    ],
)
async def test_video_fallback_does_not_disable_chat(
    video_api, failure, expected_requests
):
    api = video_api
    health = api.caller.provider_health
    if failure == "disabled":
        health.disabled_provider_ids.add("vision")
    elif failure == "older_gpt":
        api.provider.set_model("gpt-6.2-astra")
    elif failure == "no_files":
        api.upload_status = 404
    elif failure == "unsupported":
        api.status = 404
    else:
        api.output[1]["output"] = "Video decoding failed"

    caption = await api.caller.call_llm_video_caption(VIDEO)

    assert caption.caption == "Gemini"
    api.generate.assert_awaited_once()
    assert api.generate.await_args.kwargs["chat_provider_id"] == "gemini"
    assert api.generate.await_args.kwargs["image_urls"] == [VIDEO]
    assert health.snapshot("vision")["failures"] == 0
    assert [req.method for req in api.requests] == expected_requests


@pytest.mark.asyncio
async def test_cancelled_analysis_deletes_the_upload(video_api):
    video_api.status = "cancel"
    with pytest.raises(asyncio.CancelledError):
        await video_api.caller.call_llm_video_caption(VIDEO)
    assert [r.method for r in video_api.requests] == ["POST", "POST", "DELETE"]
    video_api.generate.assert_not_awaited()
