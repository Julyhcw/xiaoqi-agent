"""AgentLoop 卡片协议处理、校验重试与确定性恢复模块。"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import config
from core.card_result import business_result_card_candidate
from core.loop_constants import (
    SKILL_BUSINESS_EXECUTION_TOOLS,
    SKILL_META_INFO_TOOLS,
    SYSTEM_INFO_TOOLS,
)


class CardHandlerMixin:
    """负责 emit_card 校验重试、正文卡片恢复及可提交卡片判定。"""

    def _has_pending_card(self) -> bool:
        return bool(
            self.card_collector is not None
            and getattr(self.card_collector, "pending_card", None)
        )

    def _successful_emit_card_result(
        self,
        tool_results_log: List[Dict],
    ) -> Optional[Dict]:
        """Return the latest successful card submission from this turn.

        Cards in this application are parameter cards: once ``emit_card`` has
        validated and staged a payload, unrelated tool failures must not turn
        the card into a failed business operation.  We still treat a later
        card validation failure as terminal for the card itself.
        """
        card_results = [
            result for result in (tool_results_log or [])
            if isinstance(result, dict)
            and str(result.get("name") or "").strip() == "emit_card"
        ]
        if not card_results or not self._has_pending_card():
            return None

        latest = card_results[-1]
        if self._is_non_progress_tool_result(latest):
            return None
        if self._tool_result_failure_reason(latest):
            return None

        # A card emitted before a Skill switch must not be reused by the new
        # runtime.  Results without runtime metadata remain compatible with
        # direct/unit-test calls made outside a request context.
        has_runtime_metadata = bool(
            latest.get("skill_runtime_epoch") is not None
            or str(latest.get("skill_name") or "").strip()
        )
        if has_runtime_metadata and not self._tool_result_matches_current_skill_runtime(
            latest,
            require_skill_business_evidence=True,
        ):
            return None

        pending_status = str(
            getattr(self.card_collector, "pending_status", "success") or "success"
        ).strip().lower()
        if pending_status not in {"success", "partial"}:
            return None
        return latest

    def _complete_pending_card_turn(self) -> str:
        status = str(
            getattr(self.card_collector, "pending_status", "success") or "success"
        ).strip().lower()
        if status not in {"success", "partial"}:
            status = "success"
        self._set_terminal_state("", status=status)
        self.logger.info(
            f"{self._log_prefix()}🪪 CARD_TERMINATED user={self.user_id} status={status}"
        )
        return ""

    @staticmethod
    def _parse_content_card_arguments(content: str) -> Optional[Dict]:
        """Parse the strict assistant-content card envelope."""
        if not isinstance(content, str):
            return None
        raw = content.strip()
        if not raw or not raw.startswith("{") or not raw.endswith("}"):
            return None
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate card JSON key")
                result[key] = value
            return result

        try:
            candidate = json.loads(raw, object_pairs_hook=unique_object)
        except (TypeError, ValueError, RecursionError):
            return None
        if not isinstance(candidate, dict):
            return None

        raw_type = candidate.get("type")
        raw_card_type = candidate.get("card_type")
        if raw_type is not None and raw_card_type is not None:
            if not isinstance(raw_type, str) or not isinstance(raw_card_type, str):
                return None
            if raw_type.strip() != raw_card_type.strip():
                return None
        card_type = raw_card_type if raw_card_type is not None else raw_type
        if not isinstance(card_type, str) or not card_type.strip():
            return None

        payload = candidate.get("payload")
        # Some older card producers wrapped the parameter payload in a
        # single-item ``list`` envelope and placed the card type at the top
        # level.  The list may contain display/business fields; only its
        # nested payload is eligible for recovery and it is still validated by
        # the normal emit_card schema below.
        if payload is None:
            legacy_list = candidate.get("list")
            if (
                not isinstance(legacy_list, list)
                or len(legacy_list) != 1
                or not isinstance(legacy_list[0], dict)
            ):
                return None
            legacy_item = legacy_list[0]
            nested_type = legacy_item.get("type")
            nested_card_type = legacy_item.get("card_type")
            if nested_type is not None and nested_card_type is not None:
                if (
                    not isinstance(nested_type, str)
                    or not isinstance(nested_card_type, str)
                    or nested_type.strip() != nested_card_type.strip()
                ):
                    return None
            nested_type = nested_card_type if nested_card_type is not None else nested_type
            if nested_type is not None:
                if not isinstance(nested_type, str) or nested_type.strip() != card_type.strip():
                    return None
            payload = legacy_item.get("payload")
        if not isinstance(payload, dict):
            return None

        status = candidate.get("status", "success")
        if not isinstance(status, str) or status.strip().lower() not in {"success", "partial"}:
            return None
        return {
            "card_type": card_type.strip(),
            "payload": payload,
            "status": status.strip().lower(),
        }

    def _content_card_has_valid_tool_context(
        self,
        arguments: Dict,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict],
    ) -> bool:
        if len(tool_calls_log) != len(tool_results_log):
            return False
        # Runtime execution increments this counter.  Direct callers and
        # replay tests may provide a complete audit pair without that mutable
        # counter, so only enforce it when a non-zero runtime value exists.
        if self._total_tool_calls and self._total_tool_calls != len(tool_calls_log):
            return False

        calls_by_id = {}
        for call in tool_calls_log:
            call_id = call.get("tool_call_id") if isinstance(call, dict) else None
            if not isinstance(call_id, str) or not call_id.strip() or call_id in calls_by_id:
                return False
            calls_by_id[call_id] = call.get("name")

        business_results = []
        for result in tool_results_log:
            call_id = result.get("tool_call_id") if isinstance(result, dict) else None
            if not isinstance(call_id, str) or call_id not in calls_by_id:
                return False
            name = calls_by_id.pop(call_id)
            if (
                not isinstance(name, str)
                or name != result.get("name")
                or (
                    name not in SYSTEM_INFO_TOOLS
                    and self.registry.get(name) is None
                )
                or result.get("truncated")
                or self._is_non_progress_tool_result(result)
                or self._tool_result_failure_reason(result)
            ):
                return False
            if name in SYSTEM_INFO_TOOLS:
                if not self._is_successful_card_date_helper(result):
                    return False
                continue
            if (
                name == "emit_card"
                or (name not in self.skill_schema_tool_names and name not in SKILL_BUSINESS_EXECUTION_TOOLS)
                or result.get("skill_runtime_epoch") is None
                or not self._tool_result_matches_current_skill_runtime(result, require_skill_business_evidence=True)
            ):
                return False
            business_results.append(result)

        if not business_results:
            # Zero calls or successful date helpers only: parameters are for the frontend to use.
            return True

        skill_name = str(self.required_skill_name or self._last_skill_name).strip()
        card_type, payload, reason = business_result_card_candidate(
            skill_name, self.card_collector.definitions, business_results,
        )
        return (
            not reason
            and card_type == arguments["card_type"]
            # Compare JSON values without Python's bool/int coercion.
            and json.dumps(payload, sort_keys=True) == json.dumps(arguments["payload"], sort_keys=True)
        )

    def _is_successful_card_date_helper(self, result: Dict) -> bool:
        payload = self._parse_tool_result_json(result.get("output")) or {}
        try:
            if result["name"] == "resolve_relative_date_range":
                return (
                    payload.get("success") is True
                    and datetime.strptime(payload["start_date"], "%Y-%m-%d")
                    <= datetime.strptime(payload["end_date"], "%Y-%m-%d")
                )
            if result["name"] == "get_current_datetime":
                return (
                    datetime.fromisoformat(payload["datetime"]).date()
                    == datetime.strptime(payload["date"], "%Y-%m-%d").date()
                )
        except (KeyError, TypeError, ValueError):
            return False
        return False

    async def _recover_content_card(
        self,
        content: str,
        *,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict],
    ) -> bool:
        """Recover a parameter card accidentally emitted as assistant content."""
        if not bool(getattr(config, "CARD_CONTENT_RECOVERY_ENABLED", False)):
            return False
        if self._content_card_recovery_count >= 1:
            return False
        if not (self.required_skill_name or self._last_skill_name):
            return False
        if self._total_tool_calls >= self.max_tool_calls:
            return False
        if self.card_collector is None or self._has_pending_card():
            return False
        if not self.registry or self.registry.get("emit_card") is None:
            return False

        arguments = self._parse_content_card_arguments(content)
        if arguments is None:
            return False
        allowed_types = set(getattr(self.card_collector, "definitions", {}) or {})
        skill_name = str(self.required_skill_name or self._last_skill_name).strip()
        if (
            arguments["card_type"] not in allowed_types
            or not arguments["card_type"].lower().startswith(f"{skill_name.lower()}.")
            or not self._content_card_has_valid_tool_context(arguments, tool_calls_log, tool_results_log)
        ):
            return False

        self._content_card_recovery_count += 1
        tool_call_id = f"content-recovery-{time.time_ns()}"
        synthetic_call = SimpleNamespace(
            id=tool_call_id,
            type="function",
            function=SimpleNamespace(
                name="emit_card",
                arguments=json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        call_start = len(tool_calls_log)
        result_start = len(tool_results_log)
        try:
            await self._execute_tool_calls_batch(
                SimpleNamespace(tool_calls=[synthetic_call]),
                tool_calls_log,
                tool_results_log,
            )
        except Exception as exc:
            if self.card_collector is not None:
                self.card_collector.clear()
            self.logger.warning(
                f"{self._log_prefix()}🪪 CARD_CONTENT_RECOVERY_FAILED "
                f"user={self.user_id} skill={self.required_skill_name or self._last_skill_name or ''} "
                f"error={type(exc).__name__}: {exc}"
            )
            return False

        for item in tool_calls_log[call_start:]:
            if isinstance(item, dict):
                item["source"] = "content_recovery"
                item["synthetic"] = True
        for item in tool_results_log[result_start:]:
            if isinstance(item, dict):
                item["source"] = "content_recovery"
                item["synthetic"] = True

        recovered = self._successful_emit_card_result(tool_results_log) is not None
        if not recovered and self.card_collector is not None:
            self.card_collector.clear()
        if recovered:
            self.logger.warning(
                f"{self._log_prefix()}🪪 CARD_CONTENT_RECOVERED "
                f"user={self.user_id} skill={self.required_skill_name or self._last_skill_name or ''} "
                f"card_type={arguments['card_type']} source=content_recovery"
            )
        return recovered

    @staticmethod
    def _card_request_is_explicit(user_text: str) -> bool:
        text = str(user_text or "")
        if "卡片" not in text:
            return False
        if re.search(r"(?:不要|不需要|不用|别|无需|取消).{0,8}卡片", text):
            return False
        if re.search(r"卡片.{0,6}(?:不要|不需要|取消)", text):
            return False
        return True

    def _business_result_card_candidate(
        self,
        tool_results_log: List[Dict],
    ) -> Tuple[Optional[str], Optional[Dict], str]:
        """Find one schema-valid card payload in successful current-Skill results."""
        skill_name = str(
            self.required_skill_name
            or self._last_skill_name
            or (self.route_result or {}).get("matched_skill")
            or ""
        ).strip()
        if not skill_name or self.card_collector is None:
            return None, None, "no_selected_skill_card"

        eligible = [
            result for result in tool_results_log or []
            if isinstance(result, dict)
            and not self._is_non_progress_tool_result(result)
            and self._is_skill_execution_evidence_tool(str(result.get("name") or "").strip())
            and self._tool_result_matches_current_skill_runtime(result, require_skill_business_evidence=True)
            and not self._tool_result_failure_reason(result)
        ]
        return business_result_card_candidate(skill_name, self.card_collector.definitions, eligible)

    def _set_business_result_card_recovery_failure(self, reason: str) -> str:
        response = "查询已完成，但未能生成卡片：查询结果不符合当前卡片结构。"
        self._set_terminal_state(response, status="error", error_type="card_generation_failed")
        self.logger.warning(
            f"{self._log_prefix()}🪪 BUSINESS_RESULT_CARD_RECOVERY_FAILED "
            f"user={self.user_id} skill={self.required_skill_name or self._last_skill_name or ''} "
            f"reason={reason}"
        )
        return response

    async def _recover_business_result_card(
        self,
        *,
        response_text: str,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict],
    ) -> Optional[bool]:
        """Recover an explicitly requested card from this turn's business data.

        ``None`` means the recovery does not apply; ``True`` means emit_card
        succeeded; ``False`` means the request applied but data was invalid,
        ambiguous, or the normal emit_card path rejected it.
        """
        if not bool(getattr(config, "CARD_BUSINESS_RESULT_RECOVERY_ENABLED", False)):
            return None
        if self._business_result_card_recovery_count >= 1:
            return None
        if not self._card_request_is_explicit(self._latest_user_text()):
            return None
        if self.card_collector is None or self._has_pending_card():
            return None
        if not self.registry or self.registry.get("emit_card") is None:
            return None
        if self._looks_like_user_waiting_response(response_text):
            return None

        card_type, payload, reason = self._business_result_card_candidate(tool_results_log)
        if reason == "no_successful_business_result":
            return None

        self._business_result_card_recovery_count += 1
        if reason:
            self._set_business_result_card_recovery_failure(reason)
            return False

        arguments = {
            "card_type": card_type,
            "payload": payload,
            "status": "success",
        }
        synthetic_call = SimpleNamespace(
            id=f"business-result-card-recovery-{time.time_ns()}",
            type="function",
            function=SimpleNamespace(
                name="emit_card",
                arguments=json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        call_start = len(tool_calls_log)
        result_start = len(tool_results_log)
        try:
            await self._execute_tool_calls_batch(
                SimpleNamespace(tool_calls=[synthetic_call]),
                tool_calls_log,
                tool_results_log,
            )
        except Exception as exc:
            if self.card_collector is not None:
                self.card_collector.clear()
            self.logger.warning(
                f"{self._log_prefix()}🪪 BUSINESS_RESULT_CARD_RECOVERY_FAILED "
                f"user={self.user_id} skill={self.required_skill_name or self._last_skill_name or ''} "
                f"reason=emit_card_exception error={type(exc).__name__}: {exc}"
            )
            self._set_business_result_card_recovery_failure("emit_card_exception")
            return False

        for item in tool_calls_log[call_start:]:
            if isinstance(item, dict):
                item["source"] = "business_result_recovery"
                item["synthetic"] = True
        for item in tool_results_log[result_start:]:
            if isinstance(item, dict):
                item["source"] = "business_result_recovery"
                item["synthetic"] = True

        recovered = self._successful_emit_card_result(tool_results_log) is not None
        if not recovered:
            if self.card_collector is not None:
                self.card_collector.clear()
            self._set_business_result_card_recovery_failure("emit_card_validation_failed")
            return False

        self.logger.warning(
            f"{self._log_prefix()}🪪 BUSINESS_RESULT_CARD_RECOVERED "
            f"user={self.user_id} skill={self.required_skill_name or self._last_skill_name or ''} "
            f"card_type={card_type} source=business_result_recovery"
        )
        return True

    def get_committable_card(self, recoverable_error: str = "") -> Optional[Dict]:
        if recoverable_error or not self._has_pending_card():
            return None
        status = str((self.terminal_state or {}).get("status") or "").strip()
        if status not in {"success", "partial"}:
            return None
        return dict(self.card_collector.pending_card)

    @staticmethod
    def _emit_card_retry_max_retries() -> int:
        try:
            return max(0, int(getattr(config, "EMIT_CARD_RETRY_MAX_RETRIES", 2)))
        except (TypeError, ValueError):
            return 2

    @staticmethod
    def _emit_card_argument_failure(result: Dict) -> bool:
        if str((result or {}).get("name") or "").strip() != "emit_card":
            return False
        output = str((result or {}).get("output") or "").strip()
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            retryable_markers = (
                "参数 JSON 无法解析",
                "缺少必填参数",
                "卡片 payload 校验失败",
            )
            return any(marker in output for marker in retryable_markers)
        if not isinstance(parsed, dict):
            return False
        error_type = str(parsed.get("error_type") or "").strip().lower()
        return error_type in {
            "invalid_arguments",
            "missing_required_parameter",
        } and parsed.get("retryable") is not False

    @staticmethod
    def _emit_card_failure_requires_tool_retry(result: Dict) -> bool:
        """Syntax/required-field failures require emit_card; schema errors may have a Skill protocol fallback."""
        output = str((result or {}).get("output") or "").strip()
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            return (
                "参数 JSON 无法解析" in output
                or "缺少必填参数" in output
            )
        if not isinstance(parsed, dict):
            return False
        failure_phase = str(parsed.get("failure_phase") or "").strip().lower()
        error_type = str(parsed.get("error_type") or "").strip().lower()
        return failure_phase == "argument_parse" or error_type == "missing_required_parameter"

    @staticmethod
    def _emit_card_failure_details(result: Dict) -> Dict:
        output = str((result or {}).get("output") or "").strip()
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {"message": output[:500]}
        if not isinstance(parsed, dict):
            return {"message": output[:500]}
        allowed = {
            "error_type",
            "failure_phase",
            "message",
            "details",
            "missing_fields",
            "retry_action",
        }
        return {key: parsed[key] for key in allowed if key in parsed}

    def _append_emit_card_retry(
        self,
        result: Dict,
        retry_count: int,
        *,
        attempted_response: str = "",
        require_tool_call: bool = True,
    ) -> None:
        max_retries = self._emit_card_retry_max_retries()
        details = self._emit_card_failure_details(result)
        self.logger.warning(
            f"{self._log_prefix()}🎴 EMIT_CARD_RETRY_REQUESTED "
            f"user={self.user_id} retry={retry_count}/{max_retries} "
            f"details={json.dumps(details, ensure_ascii=False, separators=(',', ':'))}"
        )
        if str(attempted_response or "").strip():
            self.messages.append({"role": "assistant", "content": str(attempted_response)})
        self.messages.append({
            "role": "user",
            "content": (
                "[系统纠偏][emit_card 专用重试] "
                "上一轮 emit_card 调用失败，卡片尚未提交。\n"
                f"错误信息：{json.dumps(details, ensure_ascii=False, separators=(',', ':'))}\n"
                + (
                    "下一条响应必须只发起一次 emit_card 工具调用，不要输出正文。"
                    if require_tool_call
                    else "优先修正后重新调用 emit_card；如果 Selected Skill 明确要求直接输出其他协议，则遵循该 Skill 协议。"
                )
                + "请重新生成完整的合法 JSON：card_type、payload、status 必须位于同一个根对象内；"
                "不要复制上一轮错误的参数字符串，不要把根对象提前关闭。"
            ),
        })

    def _emit_card_retry_exhausted_response(self, result: Dict) -> str:
        details = self._emit_card_failure_details(result)
        self.logger.warning(
            f"{self._log_prefix()}🎴 EMIT_CARD_RETRY_EXHAUSTED "
            f"user={self.user_id} details={json.dumps(details, ensure_ascii=False, separators=(',', ':'))}"
        )
        response = "卡片参数连续修正失败，未生成卡片。请稍后重试。"
        self._set_terminal_state(response, status="error", error_type="emit_card_retry_exhausted")
        return response
