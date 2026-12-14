"""Shared definitions for built-in user and message operations."""

from dataclasses import dataclass

from ..utils.schemas import FeatureKey


@dataclass(frozen=True, slots=True)
class XmlAction:
    tag: str
    feature: str
    label: str
    requires_text: bool = False
    extra: tuple[str, str] | None = None
    legacy_tag: str = ""

    @property
    def dispatch_tag(self) -> str:
        """Return the tag handled by the existing reply decoder."""
        return self.legacy_tag or self.feature


XML_ACTIONS = {
    "poke": XmlAction("user_op", FeatureKey.POKE, "戳一戳"),
    "like": XmlAction("user_op", FeatureKey.LIKE, "点赞名片", extra=("count", "1-50")),
    "block": XmlAction("user_op", FeatureKey.BLOCK_USER, "屏蔽此人在本会话的后续发言"),
    "unblock": XmlAction(
        "user_op", FeatureKey.BLOCK_USER, "取消屏蔽", legacy_tag="unblock_user"
    ),
    "ban": XmlAction(
        "user_op",
        FeatureKey.GROUP_ADMIN,
        "禁言",
        extra=("duration", "秒数"),
        legacy_tag="ban",
    ),
    "kick": XmlAction("user_op", FeatureKey.GROUP_ADMIN, "踢人", legacy_tag="kick"),
    "clear_name": XmlAction("user_op", FeatureKey.SET_CALL_NAME, "清除称呼"),
    "clear_pref": XmlAction("user_op", FeatureKey.USER_PREFERENCE, "清除交流偏好"),
    "set_name": XmlAction(
        "user_op", FeatureKey.SET_CALL_NAME, "设置称呼", requires_text=True
    ),
    "add_pref": XmlAction(
        "user_op", FeatureKey.USER_PREFERENCE, "追加交流偏好", requires_text=True
    ),
    "set_pref": XmlAction(
        "user_op", FeatureKey.USER_PREFERENCE, "覆写完整偏好", requires_text=True
    ),
    "set_avatar": XmlAction(
        "user_op",
        FeatureKey.SET_AVATAR,
        "记录查看头像工具返回的描述",
        requires_text=True,
    ),
    "react": XmlAction(
        "msg_op", FeatureKey.EMOJI_LIKE, "贴表情", extra=("emoji_id", "表情ID")
    ),
    "repeat": XmlAction("msg_op", FeatureKey.REPEAT, "复读近期群友消息"),
    "delete": XmlAction(
        "msg_op", FeatureKey.DELETE, "撤回消息（非管理员仅限2分钟内自身消息）"
    ),
}

INTERACTION_TAGS = frozenset(spec.dispatch_tag for spec in XML_ACTIONS.values())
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
        Dispatch tags shared by the prompt and both XML syntaxes.
    """
    return frozenset(
        spec.dispatch_tag
        for spec in XML_ACTIONS.values()
        if (enabled_features is None or spec.feature in enabled_features)
        and (allow_group_admin or spec.feature != FeatureKey.GROUP_ADMIN)
        and not (
            is_qq_official
            and (
                spec.feature in UNSUPPORTED_QQ_OFFICIAL_FEATURES
                or spec.dispatch_tag == "kick"
            )
        )
    )
