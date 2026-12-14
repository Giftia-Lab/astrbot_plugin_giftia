import ast
import json
import re
from xml.sax.saxutils import escape, unescape

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

from astrbot.api import logger
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot.core.message.components import BaseMessageComponent

from ..database.data_cache import DataCache
from ..utils.anti_drool import clean_llm_completion
from ..utils.emoji_manager import EmojiManager
from ..utils.meme_manager_client import MemeManagerClient
from ..utils.schemas import (
    FLAT_CLOSABLE_TAGS,
    XML_ACTIONS,
    Decision,
    SetCallNameRequest,
    TTSRequest,
    XmlLlmResult,
)
from .xml_actions import INTERACTION_TAGS


class XmlParse:
    def __init__(
        self,
        data_cache: DataCache,
        emoji_manager: EmojiManager,
        sticker_summaries: list[str] | None = None,
        meme_manager_client: MemeManagerClient | None = None,
    ):
        self.data_cache = data_cache
        self.emoji_manager = emoji_manager
        self.meme_manager_client = meme_manager_client
        import random

        self.random = random
        self.sticker_summaries = sticker_summaries or ["图片"]

    _THINK_BLOCK_RE = re.compile(
        r"<\s*think\s*>[\s\S]*?<\s*/\s*think\s*>", re.IGNORECASE
    )
    _LEADING_CLOSE_THINK_RE = re.compile(r"^[\s\S]*?<\s*/\s*think\s*>", re.IGNORECASE)
    _REPORT_BLOCK_RE = re.compile(
        r"<\s*report\b[^>]*>([\s\S]*?)<\s*/\s*report\s*>", re.IGNORECASE
    )
    _OUTER_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_-]*)\s*\n?([\s\S]*?)\n?```$")
    _CDATA_RE = re.compile(r"^\s*<!\[CDATA\[([\s\S]*?)\]\]>\s*$")
    _UNWRAPPED_TAG_BODY_RE = re.compile(
        r"^<\s*(?:tool_call|sub_agent|message|status)\b[\s\S]*</\s*(?:tool_call|sub_agent|message|status)\s*>$",
        re.IGNORECASE,
    )

    @classmethod
    def strip_thinking_blocks(cls, text: str) -> str:
        """Remove closed <think> sections and unwrap an outermost Markdown fence."""
        if not text:
            return ""
        cleaned = cls._THINK_BLOCK_RE.sub("", str(text)).strip()
        if re.search(r"<\s*/\s*think\s*>", cleaned, re.IGNORECASE) and not re.search(
            r"<\s*think\s*>", cleaned, re.IGNORECASE
        ):
            cleaned = cls._LEADING_CLOSE_THINK_RE.sub("", cleaned, count=1).strip()
        fence = cls._OUTER_FENCE_RE.fullmatch(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        return cleaned

    @classmethod
    def decode_subagent_report(cls, raw_text: str) -> str:
        """Extract and validate a worker's final natural-language <report> body."""
        cleaned = cls.strip_thinking_blocks(raw_text)
        if not cleaned:
            raise ValueError("子 Agent 没有返回结果")

        matches = list(cls._REPORT_BLOCK_RE.finditer(cleaned))
        remainder = cls._REPORT_BLOCK_RE.sub("", cleaned).strip()
        if re.search(r"<\s*/?\s*report\b", remainder, re.IGNORECASE):
            raise ValueError("子 Agent 的 <report> 标签未正确闭合")
        if re.search(r"<\s*/?\s*(?:tool_call|sub_agent)\b", remainder, re.IGNORECASE):
            raise ValueError("子 Agent 返回了未执行的控制标签")
        if not matches:
            raise ValueError("子 Agent 汇报缺少 <report>...</report> 包裹")

        bodies: list[str] = []
        for match in matches:
            body = match.group(1)
            cdata = cls._CDATA_RE.fullmatch(body)
            if cdata:
                text = cdata.group(1).strip()
            else:
                text = unescape(body, {"&quot;": '"', "&apos;": "'"}).strip()
            if text:
                if cls._UNWRAPPED_TAG_BODY_RE.fullmatch(text):
                    raise ValueError("子 Agent 在 <report> 中输出了无效控制标签")
                bodies.append(text)

        unique = list(dict.fromkeys(bodies))
        if not unique:
            raise ValueError("子 Agent 返回了空的 <report> 内容")
        if len(unique) > 1:
            raise ValueError("子 Agent 返回了多个冲突的 <report> 标签")
        return unique[0]

    @staticmethod
    def str_to_int_bool(val):
        """将XML属性转为决策整数"""
        if val is None:
            return 2  # 未决策
        v = str(val).lower().strip()
        if v in ["true", "1", "yes", "t"]:
            return 1
        if v in ["false", "0", "no", "f"]:
            return 0
        return 2  # 无法解析的情况

    def decode_decision_xml(self, xml_str: str) -> Decision | None:
        """解码决策XML字符串"""
        if not xml_str:
            return None
        try:
            result = Decision()
            safe_xml = self.preprocess_xml(xml_str)
            soup = BeautifulSoup(safe_xml, "xml")
            decision_node = soup.find("decision")
            if decision_node:
                result.reply_decision = self.str_to_int_bool(decision_node.get("reply"))
                result.use_rag = self.str_to_int_bool(decision_node.get("use_rag"))
                result.rag_query = str(
                    decision_node.get("rag_query", "")
                ) or decision_node.get_text(strip=True)
                raw_meme_tags = decision_node.get("meme_tags")
                if raw_meme_tags:
                    result.meme_tags = str(raw_meme_tags).strip()
            if result.reply_decision == 2 or result.use_rag == 2:
                logger.error(f"决策数据无效: {result}, xml_str: {xml_str[:1000]}")
                return None
            return result
        except Exception as e:
            logger.error(f"解析决策XML失败: {e}, xml_str: {xml_str[:1000]}")
            return None

    @classmethod
    def _decode_interaction(
        cls, node: Tag, session_id: str, result: XmlLlmResult
    ) -> bool:
        """Validate a direct action tag before adding it to the reply."""
        name = node.name
        spec = XML_ACTIONS[name]
        target = cls._attr_str(node, spec.target).strip()
        text = node.get_text().strip()
        if (
            not target
            or bool(text) != spec.requires_text
            or node.find(True) is not None
        ):
            return False

        # Only the current session can supply routing information.
        expected = {spec.target}
        extra = ""
        if spec.extra:
            key, _ = spec.extra
            expected.add(key)
            extra = cls._attr_str(node, key).strip()
            if not extra.isdecimal():
                return False
            if key == "count" and not (len(extra) <= 2 and 1 <= int(extra) <= 50):
                return False
        if node.attrs.keys() != expected:
            return False

        if name in ("block", "unblock"):
            result.user_block_actions.append((f"{name}_user", target))
        elif name in ("set_name", "clear_name"):
            result.set_call_names.append(SetCallNameRequest(user_id=target, name=text))
        elif name in ("add_pref", "set_pref", "clear_pref"):
            result.user_preference_actions.append(
                {
                    "action": "add" if name == "add_pref" else "update",
                    "user_id": target,
                    "content": text,
                }
            )
        elif name == "set_avatar":
            result.set_avatars.append((target, text))
        elif name == "react":
            result.emoji_ids.append((target, extra))
            result.output_order.append(("emoji_like", len(result.emoji_ids) - 1))
        elif name == "repeat":
            result.repeat_message_ids.append(target)
            result.output_order.append((name, len(result.repeat_message_ids) - 1))
        elif name == "delete":
            result.delete_message_ids.append(target)
            result.output_order.append((name, len(result.delete_message_ids) - 1))
        elif name == "like":
            result.likes.append((target, extra))
            result.output_order.append((name, len(result.likes) - 1))
        elif name == "poke":
            result.poke.append((session_id, target))
            result.output_order.append((name, len(result.poke) - 1))
        elif name == "ban":
            result.ban.append((session_id, target, extra))
            result.output_order.append((name, len(result.ban) - 1))
        elif name == "kick":
            result.kick.append((session_id, target))
            result.output_order.append((name, len(result.kick) - 1))
        else:
            return False
        return True

    async def decode_llm_xml(
        self,
        xml_str: str,
        group_or_user_id: str,
        *,
        require_reply_tags: bool = False,
        allowed_interactions: frozenset[str] = INTERACTION_TAGS,
    ) -> XmlLlmResult | None:
        """Decode reply XML with optional rejection of unrecognized output.

        Args:
            xml_str: Raw model completion.
            group_or_user_id: Conversation used to resolve media.
            require_reply_tags: Reject output without recognized reply tags when
                invalid-output fallback is configured.
            allowed_interactions: Action names enabled for this reply.

        Returns:
            Parsed reply, or None on failure or missing required reply tags.
        """
        if not xml_str:
            return None
        try:
            result = XmlLlmResult()
            safe_xml = self.preprocess_xml(xml_str)
            # BeautifulSoup 容错解析
            soup = BeautifulSoup(safe_xml, "xml")
            root = soup.find("root")
            if not root:
                return None

            has_reply_tags = False
            for child in root.find_all(recursive=False):
                tag_name = child.name

                if tag_name in XML_ACTIONS:
                    if (
                        tag_name not in allowed_interactions
                        or not self._decode_interaction(child, group_or_user_id, result)
                    ):
                        continue
                elif tag_name == "status":
                    result.status.memory_pinned = (
                        self._attr_str(child, "pin", "").strip().lower() == "true"
                    )
                    raw_text = child.get_text(strip=True)
                    parsed_data = dict(re.findall(r"(\w+)[:：]\s*([^\n]+)", raw_text))
                    result.status.mood = (
                        parsed_data.get("心情", "").strip().strip("\"'")
                    )
                    result.status.state = (
                        parsed_data.get("状态", "").strip().strip("\"'")
                    )
                    result.status.action = (
                        parsed_data.get("动作", "").strip().strip("\"'")
                    )
                    result.status.energy = (
                        parsed_data.get("能量", "100").strip().strip("\"'")
                    )
                    result.status.memory = (
                        (parsed_data.get("思考") or parsed_data.get("记忆", ""))
                        .strip()
                        .strip("\"'")
                    )

                elif tag_name == "message":
                    sub_chain: list[BaseMessageComponent] = []
                    sub_text: str = ""
                    sub_log: str = ""

                    if child.get("quote"):
                        sub_chain.append(Reply(id=child.get("quote")))

                    for content in child.contents:
                        # 如果是纯文本内容
                        if isinstance(content, NavigableString):
                            text_content = str(content).strip()
                            if text_content:
                                sub_chain.append(Plain(text=text_content))
                                sub_text += text_content
                                sub_log += text_content

                        # 如果是子标签 (<at>, <sticker>, <image>等)
                        elif isinstance(content, Tag):
                            if content.name == "at":
                                user_id = (
                                    self._attr_str(content, "user_id", "")
                                    or self._attr_str(content, "id", "")
                                    or self._attr_str(content, "qq", "")
                                )
                                if user_id:
                                    sub_chain.append(At(qq=user_id))
                                    sub_log += f" @{user_id}"
                                else:
                                    logger.error(
                                        f"At组件缺少user_id/id/qq属性: {content.attrs}, xml_str: {xml_str[:1000]}"
                                    )

                            elif content.name == "sticker":
                                sticker_id = self._attr_str(content, "sticker_id", "")
                                if sticker_id:
                                    img = await self._load_sticker_image(
                                        sticker_id, xml_str
                                    )
                                    if img:
                                        sub_chain.append(img)
                                        result.send_stickers.append(sticker_id)
                                        sub_log += f" [图片:{sticker_id}]"
                                else:
                                    logger.error(
                                        f"Sticker组件缺少sticker_id属性: {content.attrs}, xml_str: {xml_str[:1000]}"
                                    )

                            elif content.name == "image":
                                img_url = (
                                    self._attr_str(content, "url", "")
                                    or self._attr_str(content, "src", "")
                                    or content.get_text(strip=True)
                                )
                                if img_url:
                                    img = self._create_image_component(img_url)
                                    if img:
                                        sub_chain.append(img)
                                        sub_log += f" [图片:{img_url}]"
                                    else:
                                        logger.warning(
                                            f"Image组件URL协议不受支持 (仅支持 http/https/base64): {img_url}"
                                        )
                                else:
                                    logger.error(
                                        f"Image组件缺少url/src属性: {content.attrs}, xml_str: {xml_str[:1000]}"
                                    )

                    result.msg_chains.append(sub_chain)
                    result.msg_texts.append(sub_text)
                    result.msg_logs.append(sub_log)
                    result.output_order.append(("message", len(result.msg_chains) - 1))

                elif tag_name == "tts":
                    text = child.get_text("", strip=True)
                    if text:
                        result.tts_segments.append(
                            TTSRequest(
                                text=text,
                                lang=self._attr_str(child, "lang", "")
                                or self._attr_str(child, "language", ""),
                                emotion=self._attr_str(child, "emotion", ""),
                            )
                        )
                        result.output_order.append(
                            ("tts", len(result.tts_segments) - 1)
                        )

                elif tag_name == "at":
                    user_id = (
                        self._attr_str(child, "user_id", "")
                        or self._attr_str(child, "id", "")
                        or self._attr_str(child, "qq", "")
                    )
                    if user_id:
                        result.msg_chains.append([At(qq=user_id)])
                        result.msg_texts.append("")
                        result.msg_logs.append(f"@{user_id}")
                        result.output_order.append(
                            ("message", len(result.msg_chains) - 1)
                        )

                elif tag_name == "sticker":
                    sticker_id = self._attr_str(child, "sticker_id", "")
                    if sticker_id:
                        before_msg_count = len(result.msg_chains)
                        img = await self._load_sticker_image(sticker_id, xml_str)
                        if img:
                            result.msg_chains.append([img])
                        if len(result.msg_chains) > before_msg_count:
                            result.send_stickers.append(sticker_id)
                            result.msg_texts.append("")
                            result.msg_logs.append(f"[图片:{sticker_id}]")
                            result.output_order.append(
                                ("sticker", len(result.msg_chains) - 1)
                            )

                elif tag_name == "image":
                    img_url = (
                        self._attr_str(child, "url", "")
                        or self._attr_str(child, "src", "")
                        or child.get_text(strip=True)
                    )
                    if img_url:
                        img = self._create_image_component(img_url)
                        if img:
                            result.msg_chains.append([img])
                            result.msg_texts.append("")
                            result.msg_logs.append(f"[图片:{img_url}]")
                            result.output_order.append(
                                ("image", len(result.msg_chains) - 1)
                            )
                        else:
                            logger.warning(
                                f"Image组件URL协议不受支持 (仅支持 http/https/base64): {img_url}"
                            )
                    else:
                        logger.error(
                            f"Image组件缺少url/src属性: {child.attrs}, xml_str: {xml_str[:1000]}"
                        )

                elif tag_name == "leave":
                    result.leave.append(group_or_user_id)

                elif tag_name == "set_status":
                    key = (
                        self._attr_str(child, "key", "")
                        or self._attr_str(child, "name", "")
                    ).strip()
                    value = self._attr_str(child, "value", "").strip()
                    if key:
                        if not value and not child.has_attr("value"):
                            value = child.get_text(strip=True)
                        result.set_custom_status[key] = value
                    else:
                        # 属性键值对模式，如 <set_status 服装="女仆装" 场景="客厅"/>
                        for k, v in child.attrs.items():
                            if k not in ("key", "name", "value") and isinstance(v, str):
                                k_clean = k.strip()
                                if k_clean:
                                    result.set_custom_status[k_clean] = v.strip()
                        # 也支持纯文本形式，如 "服装: 女仆装\n场景: 客厅"
                        text_body = child.get_text(strip=True)
                        if text_body:
                            pairs = re.findall(
                                r"([^\n:：]+)[:：]\s*([^\n]+)", text_body
                            )
                            for k, v in pairs:
                                k_clean = k.strip()
                                v_clean = v.strip().strip("\"'")
                                if k_clean:
                                    result.set_custom_status[k_clean] = v_clean

                elif tag_name == "tool_call":
                    tool_name = self._attr_str(child, "name", "")
                    text = self._attr_str(child, "arguments", "") or child.get_text(
                        strip=True
                    )
                    arg_dict = None
                    if tool_name and text:
                        arg_dict = self.parse_str_json(text)

                    if tool_name and arg_dict is not None:
                        result.tools_to_call.append((tool_name, arg_dict))
                        result.output_order.append(
                            ("tool_call", len(result.tools_to_call) - 1)
                        )
                    else:
                        logger.error(
                            f"Tool call数据不完整或解析失败: {child.attrs}, xml_str: {xml_str[:1000]}"
                        )
                        raise ValueError(f"Malformed tool call in XML: {text}")

                elif tag_name == "sub_agent":
                    task_id = (
                        self._attr_str(child, "task_id", "").strip()
                        or self._attr_str(child, "id", "").strip()
                    )
                    instruction = (
                        child.get_text(strip=True)
                        or self._attr_str(child, "instruction", "").strip()
                    )
                    payload = {"instruction": instruction}
                    if task_id:
                        payload["task_id"] = task_id
                    result.sub_agent_tasks.append(payload)
                    result.output_order.append(
                        ("sub_agent", len(result.sub_agent_tasks) - 1)
                    )

                elif tag_name == "memo":
                    result.memo_actions.append(
                        {
                            "action": self._attr_str(child, "action", "")
                            .strip()
                            .lower(),
                            "memo_id": self._attr_str(child, "id", "").strip(),
                            "duration": self._attr_str(child, "duration", "").strip(),
                            "content": child.get_text(strip=True),
                        }
                    )

                elif tag_name == "add_sticker":
                    media_id = self._attr_str(child, "media_id", "")
                    if media_id:
                        result.add_stickers.append(media_id)
                    else:
                        logger.error(
                            f"Add sticker数据不完整: {child.attrs}, xml_str: {xml_str[:1000]}"
                        )
                else:
                    continue
                has_reply_tags = True

            # Strict validation is opt-in; legacy text-only replies remain silent.
            return result if has_reply_tags or not require_reply_tags else None
        except Exception as e:
            logger.error(f"解析LLM XML失败: {e}, xml_str: {xml_str[:1000]}")
            return None

    def parse_str_json(self, response_text: str) -> dict | None:
        """把AI回复的json字符串解析成字典"""
        clean_text = response_text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()

        match = re.search(r"\{.*\}", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(0)
        else:
            logger.error(f"未找到JSON对象，原始文本: {response_text[:1000]}")
            return None

        try:
            return json.loads(clean_text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(clean_text)
            except Exception as e:
                logger.error(f"解析JSON失败: {e}, clean_text: {clean_text[:1000]}")
                return None

    def close_xml_tags(self, xml_str: str) -> str:
        """Automatically close unclosed sibling XML tags.

        Args:
            xml_str: The raw XML string from the LLM.

        Returns:
            The processed XML string with properly closed tags.
        """
        pattern = (
            r"<\s*(/?)\s*("
            + "|".join(FLAT_CLOSABLE_TAGS)
            + r")(?=[\s/>])[^>]*?(/?)\s*>"
        )
        matches = list(re.finditer(pattern, xml_str))

        # Repair only unmatched openings. Closing a paired container early
        # would promote actions inside a message or profile to top-level actions.
        openings: dict[str, list[int]] = {}
        for index, match in enumerate(matches):
            closing, name, self_closing = match.groups()
            if closing:
                if openings.get(name):
                    openings[name].pop()
            elif not self_closing:
                openings.setdefault(name, []).append(index)

        result = []
        cursor = 0
        for index in sorted(i for stack in openings.values() for i in stack):
            match = matches[index]
            name = match.group(2)
            end = (
                matches[index + 1].start() if index + 1 < len(matches) else len(xml_str)
            )
            result.append(xml_str[cursor : match.start()])
            if name in INTERACTION_TAGS or (
                name == "message" and len(xml_str[match.end() : end].strip()) > 50
            ):
                # Never turn an unfinished action into an executable one.
                result.append("&lt;" + xml_str[match.start() + 1 : end])
            else:
                result.append(xml_str[match.start() : end] + f"</{name}>")
            cursor = end

        result.append(xml_str[cursor:])
        return "".join(result)

    def preprocess_xml(self, xml_raw: str) -> str:
        """全能型 XML 预处理：融合了 escape 的终极安全版本"""
        if not xml_raw:
            return ""

        # 先移除可能包裹整个 XML 的首尾 ```xml ... ``` 标记，避免其内部合法的 XML 标签被 escape_tags_in_code_blocks 误伤
        stripped_raw = xml_raw.strip()
        if stripped_raw.startswith("```") and stripped_raw.endswith("```"):
            first_newline = stripped_raw.find("\n")
            if first_newline != -1:
                stripped_raw = stripped_raw[first_newline + 1 : -3].strip()

        # 进行防流口水清洗（标签修正、JSON修复、哈希表示清洗、重复标签去重等）
        clean_raw = clean_llm_completion(stripped_raw)

        # 兜底清理：移除可能残留的 ``` 代码围栏块（包括 ```xml 等语言标识）
        clean_raw = re.sub(r"```[a-zA-Z0-9_\-]*", "", clean_raw)

        # 自动闭合未闭合的同级标签
        clean_str = self.close_xml_tags(clean_raw)

        # 处理 <think>...</think> 标签内部的xml，进行转义
        pattern_think = re.compile(
            r"(<\s*think\s*>)(.*?)(<\s*/\s*think\s*>)", re.DOTALL | re.IGNORECASE
        )

        def escape_think(match):
            # 使用 escape 自动转义 <, >, &
            return f"{match.group(1)}{escape(match.group(2))}{match.group(3)}"

        clean_str = pattern_think.sub(escape_think, clean_str)

        clean_str = clean_str.strip()
        if clean_str.startswith("<root>") and clean_str.endswith("</root>"):
            clean_str = clean_str[6:-7].strip()

        # 包裹根节点
        return f"<root>{clean_str}</root>"

    @staticmethod
    def _attr_str(tag: Tag, attr_name: str, default: str = "") -> str:
        """安全获取 BeautifulSoup 标签的字符串属性"""
        val = tag.get(attr_name, default)
        # 如果类型检查器认为可能是列表，取第一个值或转为字符串
        if isinstance(val, list):
            return val[0] if val else default
        return val if val is not None else default

    @staticmethod
    def _create_image_component(img_url: str) -> Image | None:
        """根据网络 URL 或 base64 创建普通大图 (原图) 消息组件"""
        if (
            img_url.startswith("http://")
            or img_url.startswith("https://")
            or img_url.startswith("base64://")
        ):
            return Image.fromURL(img_url)
        return None

    async def _load_sticker_image(
        self, sticker_id: str, xml_str: str = ""
    ) -> Image | None:
        """加载表情包图片"""
        if not sticker_id:
            return None

        # 1. 优先尝试从 meme_manager 加载短 ID (如 mm_104, mm:104, 或纯数字)
        is_mm_id = sticker_id.startswith("mm_") or sticker_id.startswith("mm:")
        clean_mm_id = None
        if is_mm_id:
            raw_id = sticker_id[3:]
            if raw_id.isdigit():
                clean_mm_id = int(raw_id)
        elif sticker_id.isdigit() and self.meme_manager_client is not None:
            clean_mm_id = int(sticker_id)

        if clean_mm_id is not None and self.meme_manager_client is not None:
            try:
                comp = self.meme_manager_client.build_meme_component(clean_mm_id)
                if comp:
                    return comp
            except Exception as e:
                logger.error(
                    f"[Giftia] 加载 meme_manager 表情包 {sticker_id} 失败: {e}"
                )

        # 2. 原生 Giftia 表情包加载
        local_path = self.emoji_manager.get_sticker_path(sticker_id)
        img = None
        if local_path:
            img = Image.fromFileSystem(str(local_path))
        else:
            media_caption = await self.data_cache.get_caption_by_hash(sticker_id)
            if media_caption and media_caption.url:
                img = Image.fromURL(media_caption.url)
            else:
                logger.error(f"未找到图片: {sticker_id}, xml_str: {xml_str[:1000]}")
        return img
