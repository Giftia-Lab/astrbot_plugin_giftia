from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from core.database.data_cache import DataCache
from core.llm.call_llm import CallLLM
from core.llm.preset_prompts import build_xml_instructions
from core.llm.xml_parse import XmlParse
from core.utils.schemas import FeatureKey

from astrbot.core.provider.entities import LLMResponse


@pytest.fixture
def runtime():
    model = AsyncMock(
        return_value=LLMResponse("assistant", completion_text="<message>ok</message>")
    )
    event = SimpleNamespace(
        platform_meta=SimpleNamespace(id="adapter"),
        get_platform_name=Mock(return_value="aiocqhttp"),
        get_group_id=Mock(return_value="123"),
        get_self_id=Mock(return_value="456"),
        is_admin=Mock(return_value=True),
        bot=SimpleNamespace(call_action=AsyncMock()),
    )
    bot_config = {}
    cache = DataCache(None, None, None)
    plugin = SimpleNamespace(
        bot_map={"bot": bot_config},
        adapter_id_map={"adapter": "bot"},
        data_cache=cache,
    )
    caller = CallLLM(
        SimpleNamespace(tool_loop_agent=model),
        XmlParse(None, None),
        {"reply_retry_times": 1},
        {},
        plugin=plugin,
    )
    caller._log_token_usage_safely = AsyncMock()

    async def generate():
        return await caller.call_llm_reply(
            event, "session", ["provider"], "persona", "input"
        )

    async def reply():
        result = await generate()
        assert result.msg_texts == ["ok"]
        return model.await_args.kwargs["system_prompt"]

    return SimpleNamespace(
        event=event,
        bot_config=bot_config,
        cache=cache,
        reply=reply,
        generate=generate,
        model=model,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot", [{"owner_id": "456"}, {"owner_id": "789", "admin_ids": [456]}]
)
async def test_onebot_group_admin_tools_use_the_current_bots_cached_role(
    runtime, snapshot
):
    event = runtime.event
    runtime.cache.group_metadata = {
        ("bot", "123"): {"onebot_snapshot": snapshot},
        ("bot", "321"): {"onebot_snapshot": {"owner_id": "789", "admin_ids": []}},
        ("other-bot", "321"): {"onebot_snapshot": snapshot},
    }
    for group_id, allowed in [("123", True), ("321", False)]:
        event.get_group_id.return_value = group_id
        prompt = await runtime.reply()
        assert ("ban 禁言" in prompt) is allowed
        assert ("kick 踢人" in prompt) is allowed
        assert "delete 撤回" in prompt

    event.bot.call_action.assert_not_awaited()
    event.is_admin.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_id", "features", "snapshot"),
    [
        ("123", [FeatureKey.DELETE], {"owner_id": "456"}),
        ("", None, {"owner_id": "456"}),
        ("123", None, None),
        ("123", None, {"admin_ids": "4567"}),
    ],
)
async def test_onebot_group_admin_tools_require_enabled_feature_and_known_role(
    runtime, group_id, features, snapshot
):
    event = runtime.event
    event.get_group_id.return_value = group_id
    runtime.bot_config["enabled_interactive_features"] = features
    runtime.cache.group_metadata[("bot", group_id)] = {"onebot_snapshot": snapshot}

    prompt = await runtime.reply()
    assert "ban 禁言" not in prompt and "kick 踢人" not in prompt
    assert "delete 撤回" in prompt
    event.bot.call_action.assert_not_awaited()


@pytest.mark.asyncio
async def test_official_qq_group_ban_follows_feature_config(runtime):
    runtime.bot_config["enabled_interactive_features"] = [FeatureKey.GROUP_ADMIN]
    event = runtime.event
    event.get_platform_name.return_value = "qq_official_webhook"

    prompt = await runtime.reply()
    assert 'ban 禁言（需 duration="秒数"）' in prompt
    assert "kick 踢人" not in prompt
    event.get_group_id.assert_not_called()
    event.bot.call_action.assert_not_awaited()


def test_grouped_instructions_only_include_available_actions_and_arguments():
    full = build_xml_instructions(None)
    assert full.count("<user_op ") == 2 and full.count("<msg_op ") == 1
    assert 'like 点赞名片（需 count="1-50"）' in full
    assert 'react 贴表情（需 emoji_id="表情ID"）' in full
    assert "常用表情 ID" in full and "120字" in full
    for tag in (
        "poke",
        "like",
        "block_user",
        "unblock_user",
        "ban",
        "kick",
        "set_call_name",
        "user_preference",
        "set_avatar",
        "emoji_like",
        "repeat",
        "delete",
    ):
        assert f"<{tag} " not in full

    avatar = build_xml_instructions([FeatureKey.SET_AVATAR])
    assert avatar.count("<user_op ") == 1 and ">纯文本</user_op>" in avatar
    assert "<msg_op " not in avatar and "交流偏好" not in avatar
    assert "<user_op " not in build_xml_instructions([], allow_group_admin=False)
    official = build_xml_instructions(None, is_qq_official=True)
    assert "delete 撤回" in official
    for unavailable in ("poke ", "like ", "kick ", "react ", "repeat ", "常用表情 ID"):
        assert unavailable not in official


@pytest.mark.asyncio
async def test_reply_enforces_the_advertised_actions_for_both_syntaxes(runtime):
    runtime.model.return_value = LLMResponse(
        "assistant",
        completion_text=(
            '<user_op user_id="9" action="ban" duration="60"/><kick user_id="9"/>'
            '<poke user_id="9"/><user_op user_id="9" action="clear_name"/>'
            '<msg_op message_id="8" action="delete"/><message>ok</message>'
        ),
    )
    runtime.bot_config["enabled_interactive_features"] = [
        FeatureKey.GROUP_ADMIN,
        FeatureKey.DELETE,
    ]
    result = await runtime.generate()
    assert (
        not result.ban
        and not result.kick
        and not result.poke
        and not result.set_call_names
    )
    assert result.output_order == [("delete", 0), ("message", 0)]

    runtime.cache.group_metadata[("bot", "123")] = {
        "onebot_snapshot": {"owner_id": "456"}
    }
    result = await runtime.generate()
    assert result.ban == [("session", "9", "60")] and result.kick == [("session", "9")]
    assert not result.poke and not result.set_call_names

    runtime.event.get_platform_name.return_value = "qq_official_webhook"
    result = await runtime.generate()
    assert result.ban == [("session", "9", "60")] and not result.kick
