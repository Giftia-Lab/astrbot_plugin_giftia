"""Select and describe built-in XML interactions for one reply."""

from ..utils.schemas import USER_PREFERENCE_MAX_LENGTH, XML_ACTIONS, FeatureKey

INTERACTION_TAGS = frozenset(XML_ACTIONS)
UNSUPPORTED_QQ_OFFICIAL_FEATURES = {
    FeatureKey.POKE,
    FeatureKey.EMOJI_LIKE,
    FeatureKey.REPEAT,
    FeatureKey.LIKE,
    FeatureKey.LEAVE,
}


def allowed_interaction_tags(
    enabled_features: list[str] | None, *, is_qq_official: bool, allow_group_admin: bool
) -> frozenset[str]:
    """Select the interaction handlers available for one reply.

    Args:
        enabled_features: Bot feature keys, or None for the defaults.
        is_qq_official: Apply official QQ platform restrictions.
        allow_group_admin: Whether this bot can manage the current group.

    Returns:
        Action names shared by the prompt and the reply parser.
    """
    return frozenset(
        name
        for name, spec in XML_ACTIONS.items()
        if (enabled_features is None or spec.feature in enabled_features)
        and (allow_group_admin or spec.feature != FeatureKey.GROUP_ADMIN)
        and not (
            is_qq_official
            and (spec.feature in UNSUPPORTED_QQ_OFFICIAL_FEATURES or name == "kick")
        )
    )


def build_interaction_instructions(allowed: frozenset[str]) -> list[str]:
    """Group available action names by their parameters.

    Args:
        allowed: XML actions authorized for the current reply.

    Returns:
        Templates and short descriptions for nonempty groups.
    """
    lines = []
    for target, requires_text, template in (
        ("user_id", False, '用户操作 `<动作名 user_id="用户ID"/>`'),
        ("user_id", True, '用户资料 `<动作名 user_id="用户ID">纯文本</动作名>`'),
        ("message_id", False, '消息操作 `<动作名 message_id="消息ID"/>`'),
    ):
        actions = []
        for name, spec in XML_ACTIONS.items():
            if (
                name not in allowed
                or spec.target != target
                or spec.requires_text != requires_text
            ):
                continue
            hint = f"{name} {spec.label}"
            if spec.extra:
                key, value = spec.extra
                hint += f'（需 {key}="{value}"）'
            actions.append(hint)
        if not actions:
            continue
        lines.append(f"{template}\n- " + "，".join(actions) + "。")
        if target == "user_id" and not requires_text and "ban" in allowed:
            lines.append("- 群管操作仅在必要且有管理权限时使用。")
        if requires_text and "set_pref" in allowed:
            lines.append(
                "- 仅记录本轮发言者本人明确表达的交流偏好或边界，"
                f"写入后整段最多{USER_PREFERENCE_MAX_LENGTH}字，覆写时保留仍适用的内容。"
            )
        if target == "message_id" and "react" in allowed:
            lines.append(
                "- 常用表情 ID：424 (太对了/赞同), 10068 (问号/抽象), 264 (捂脸/笑哭), 128560 (紧张/恶心/超前), 265 (辣眼睛), 76 (赞), 123 (NO/不赞同), 128557 (大哭), 49 (拥抱/安慰), 66 (爱心)。"
            )
    return lines
