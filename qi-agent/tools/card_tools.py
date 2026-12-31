"""Model-facing card output tool for the selected Skill."""

import json
from dataclasses import dataclass
from typing import Dict

from core.card_schema import (
    DEFAULT_MAX_CARD_PAYLOAD_BYTES,
    CardDefinition,
    validate_card_payload,
)
from core.logging_config import get_logger


logger = get_logger("card_tools")

CARD_TERMINATION_INSTRUCTION = (
    "校验成功后会直接结束本轮；不要等待 emit_card 的成功结果后再输出额外正文或发起其他工具调用。"
)
CARD_VALIDATION_FAILURE_INSTRUCTION = (
    "如果校验失败，Agent 会返回错误，可以修正 payload 后重试；"
    "无法生成卡片时，直接用自然语言说明原因或追问缺失参数即可结束本轮。"
)
CARD_STATUS_INSTRUCTION = (
    "status 默认 success；仅当任务部分完成但卡片仍有效时使用 partial；"
    "缺少必填参数或执行失败时不得提交卡片，直接用自然语言回复即可。"
)


@dataclass
class CardCollector:
    definitions: Dict[str, CardDefinition]
    card_id: str
    max_payload_bytes: int = DEFAULT_MAX_CARD_PAYLOAD_BYTES
    pending_card: Dict = None
    pending_status: str = "success"

    def emit(self, card_type: str, payload: Dict, status: str = "success") -> Dict:
        if not isinstance(status, str):
            raise ValueError("status 必须是字符串，只允许 success 或 partial")
        completion_status = status.strip().lower()
        if completion_status not in {"success", "partial"}:
            raise ValueError("status 只允许 success 或 partial")

        definition = self.definitions.get(str(card_type or "").strip())
        if definition is None:
            allowed = ", ".join(sorted(self.definitions)) or "无"
            raise ValueError(f"不支持的卡片类型: {card_type}；允许: {allowed}")

        try:
            normalized_payload = validate_card_payload(
                definition,
                payload,
                max_payload_bytes=self.max_payload_bytes,
            )
        except ValueError as exc:
            logger.warning(
                f"CARD_REJECTED card_type={definition.card_type} "
                f"version={definition.version} error={exc}"
            )
            raise
        payload_bytes = len(
            json.dumps(
                normalized_payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
        self.pending_card = {
            "card_id": self.card_id,
            "type": definition.card_type,
            "version": definition.version,
            "payload": normalized_payload,
        }
        self.pending_status = completion_status
        logger.info(
            f"CARD_STAGED card_id={self.card_id} card_type={definition.card_type} "
            f"version={definition.version} status={completion_status} payload_bytes={payload_bytes}"
        )
        return {
            "status": "staged",
            "card_type": definition.card_type,
            "version": definition.version,
        }

    def clear(self) -> None:
        self.pending_card = None
        self.pending_status = "success"


def _build_emit_card_description(definitions: Dict[str, CardDefinition]) -> str:
    lines = [
        "提交一张由前端渲染的最终参数卡片。字段来自用户输入或本轮已确认的上下文参数。",
        CARD_TERMINATION_INSTRUCTION,
        CARD_VALIDATION_FAILURE_INSTRUCTION,
        CARD_STATUS_INSTRUCTION,
        "当前可用卡片类型：",
    ]
    for card_type in sorted(definitions):
        definition = definitions[card_type]
        required = definition.payload_schema.get("required") or []
        required_text = ", ".join(str(item) for item in required) or "无"
        lines.append(
            f"- {card_type} (v{definition.version}): {definition.description}；"
            f"payload 必填字段: {required_text}；"
            f"payload_schema: {json.dumps(definition.payload_schema, ensure_ascii=False, separators=(',', ':'))}"
        )
    return "\n".join(lines)


def build_card_output_prompt() -> str:
    return (
        "\n\n## 结构化卡片输出\n"
        "- 当前 Skill 提供 `emit_card`。仅当结构化展示比纯文本更清晰时调用，不要求每次都输出卡片。\n"
        "- 如果当前 Skill 场景明确要求直接文本、标签或配置协议，严格按该协议输出，不要调用 `emit_card`。\n"
        "- 卡片字段只能来自用户输入或本轮已确认的上下文参数；缺失字段不得猜测或补造。\n"
        "- 必填字段未知时不得使用空字符串、null 或占位值提交卡片；应改走 Skill 规定的其他终态或追问用户。\n"
        "- 当前卡片是参数卡片：`emit_card` 负责提取并提交参数，不需要业务工具结果作为前置证据；它不能作为业务证据，也不替代业务查询或执行。\n"
        f"- {CARD_TERMINATION_INSTRUCTION}\n"
        f"- {CARD_VALIDATION_FAILURE_INSTRUCTION}\n"
        f"- {CARD_STATUS_INSTRUCTION}\n"
        "- 卡片就是本轮最终内容，不要重复生成同一张卡片。\n"
    )


def register_emit_card_tool(registry, collector: CardCollector) -> None:
    card_types = sorted(collector.definitions)
    registry.register(
        name="emit_card",
        description=_build_emit_card_description(collector.definitions),
        parameters={
            "type": "object",
            "properties": {
                "card_type": {
                    "type": "string",
                    "enum": card_types,
                    "description": "当前 Skill 声明的卡片类型",
                },
                "payload": {
                    "type": "object",
                    "description": "符合对应卡片 payload_schema 的渲染数据",
                },
                "status": {
                    "type": "string",
                    "enum": ["success", "partial"],
                    "default": "success",
                    "description": "卡片对应的任务完成状态",
                },
            },
            "required": ["card_type", "payload"],
            "additionalProperties": False,
            "_enforce_required": True,
        },
        func=collector.emit,
    )
