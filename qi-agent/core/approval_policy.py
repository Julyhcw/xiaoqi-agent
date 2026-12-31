"""Dynamic approval policy for guarded skill_exec_command execution."""
from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config


VALID_ACTIONS = {"skip", "require_approval"}


class ApprovalPolicyError(ValueError):
    """Raised when a dynamic approval policy is invalid."""


@dataclass(frozen=True)
class PolicyEvaluation:
    required: bool
    reason: str
    action: str = "skip"
    rule_id: str = ""


@dataclass(frozen=True)
class _PolicyEntry:
    rule_id: str
    action: str


@dataclass(frozen=True)
class _CompiledPolicy:
    raw: Dict[str, Any]
    enabled: bool
    default_action: str
    user_specific_exact: Dict[Tuple[str, str, str], _PolicyEntry]
    user_specific_group: Dict[Tuple[str, str], _PolicyEntry]
    wildcard_exact: Dict[Tuple[str, str], _PolicyEntry]
    wildcard_group: Dict[str, _PolicyEntry]


# Logical role names may be Chinese or other Unicode labels; only path/control
# characters and the special traversal names are forbidden.
_ROLE_NAME_RE = re.compile(r"^(?!\.{1,2}$)[^/\\\x00]{1,64}$")


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _clean_key(value: Any) -> str:
    return _clean_text(value).lower()


def _policy_path() -> Path:
    configured = _clean_text(getattr(config, "SKILL_EXEC_APPROVAL_POLICY_FILE", ""))
    if configured:
        return Path(configured)
    return Path(getattr(config, "USER_SPACE_BASE", ".")) / ".system" / "approval" / "skill_exec_policy.json"


def _normalize_string_list(value: Any, field: str) -> List[str]:
    if not isinstance(value, list):
        raise ApprovalPolicyError(f"{field} must be a list")
    result = [_clean_text(item) for item in value if _clean_text(item)]
    if not result:
        raise ApprovalPolicyError(f"{field} must not be empty")
    return result


def _validate_skill_routing(value: Any) -> Dict[str, Any]:
    """Validate the role-to-Skill-scope section kept beside approval rules."""
    if value is None:
        return {
            "enabled": False,
            "roles": {},
            "private_skill_users": [],
        }
    if not isinstance(value, dict):
        raise ApprovalPolicyError("policy.skill_routing must be an object")

    enabled = bool(value.get("enabled", True))
    raw_roles = value.get("roles") or {}
    if not isinstance(raw_roles, dict):
        raise ApprovalPolicyError("policy.skill_routing.roles must be an object")
    roles: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_role in raw_roles.items():
        role_name = _clean_text(raw_name)
        if not role_name or not _ROLE_NAME_RE.fullmatch(role_name):
            raise ApprovalPolicyError(
                f"invalid skill routing role name: {role_name or '<empty>'}"
            )
        if not isinstance(raw_role, dict):
            raise ApprovalPolicyError(f"skill_routing.roles.{role_name} must be an object")
        shared_path = _clean_text(raw_role.get("shared_skills_path"))
        if not shared_path:
            raise ApprovalPolicyError(
                f"skill_routing.roles.{role_name}.shared_skills_path is required"
            )
        path = Path(shared_path).expanduser()
        if not path.is_absolute():
            raise ApprovalPolicyError(
                f"skill_routing.roles.{role_name}.shared_skills_path must be absolute"
            )
        roles[role_name] = {
            "shared_skills_path": str(path),
            "enabled": bool(raw_role.get("enabled", True)),
        }

    raw_private_users = value.get("private_skill_users") or []
    if not isinstance(raw_private_users, list):
        raise ApprovalPolicyError("policy.skill_routing.private_skill_users must be a list")
    private_users = []
    seen_users = set()
    for raw_user in raw_private_users:
        user_id = _clean_text(raw_user)
        if not user_id:
            raise ApprovalPolicyError(
                "policy.skill_routing.private_skill_users must not contain empty user ids"
            )
        if user_id not in seen_users:
            private_users.append(user_id)
            seen_users.add(user_id)

    return {
        "enabled": enabled,
        "roles": roles,
        "private_skill_users": private_users,
    }


def _validate_command(command: Any, rule_id: str, index: int) -> Dict[str, str]:
    if not isinstance(command, dict):
        raise ApprovalPolicyError(f"rule {rule_id} commands[{index}] must be an object")
    group = _clean_key(command.get("group"))
    subcommand = _clean_key(command.get("subcommand") or "*")
    if not group:
        raise ApprovalPolicyError(f"rule {rule_id} commands[{index}].group is required")
    return {"group": group, "subcommand": subcommand or "*"}


def validate_policy(policy: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(policy, dict):
        raise ApprovalPolicyError("policy must be an object")

    version = policy.get("version", 1)
    if version != 1:
        raise ApprovalPolicyError("policy.version must be 1")

    enabled = bool(policy.get("enabled", True))
    default_action = _clean_key(policy.get("default_action") or "skip")
    if default_action not in VALID_ACTIONS:
        raise ApprovalPolicyError("policy.default_action must be skip or require_approval")

    raw_groups = policy.get("user_groups") or {}
    if not isinstance(raw_groups, dict):
        raise ApprovalPolicyError("policy.user_groups must be an object")
    user_groups: Dict[str, List[str]] = {}
    for raw_name, raw_users in raw_groups.items():
        group_name = _clean_text(raw_name)
        if not group_name:
            raise ApprovalPolicyError("user group name must not be empty")
        user_groups[group_name] = _normalize_string_list(raw_users, f"user_groups.{group_name}")

    raw_rules = policy.get("rules") or []
    if not isinstance(raw_rules, list):
        raise ApprovalPolicyError("policy.rules must be a list")

    normalized_rules = []
    seen_ids = set()
    for index, raw_rule in enumerate(raw_rules):
        if not isinstance(raw_rule, dict):
            raise ApprovalPolicyError(f"rules[{index}] must be an object")
        rule_id = _clean_text(raw_rule.get("id"))
        if not rule_id:
            raise ApprovalPolicyError(f"rules[{index}].id is required")
        if rule_id in seen_ids:
            raise ApprovalPolicyError(f"duplicate rule id: {rule_id}")
        seen_ids.add(rule_id)

        action = _clean_key(raw_rule.get("action") or "require_approval")
        if action not in VALID_ACTIONS:
            raise ApprovalPolicyError(f"rule {rule_id} action must be skip or require_approval")

        user_refs = _normalize_string_list(raw_rule.get("user_refs") or [], f"rule {rule_id}.user_refs")
        for ref in user_refs:
            if ref.startswith("@") and ref[1:] not in user_groups:
                raise ApprovalPolicyError(f"rule {rule_id} references missing user group: {ref}")

        raw_commands = raw_rule.get("commands") or []
        if not isinstance(raw_commands, list) or not raw_commands:
            raise ApprovalPolicyError(f"rule {rule_id}.commands must be a non-empty list")
        commands = [
            _validate_command(command, rule_id, command_index)
            for command_index, command in enumerate(raw_commands)
        ]

        normalized_rule = {
            "id": rule_id,
            "enabled": bool(raw_rule.get("enabled", True)),
            "user_refs": user_refs,
            "commands": commands,
            "action": action,
        }
        description = _clean_text(raw_rule.get("description"))
        if description:
            normalized_rule["description"] = description
        normalized_rules.append(normalized_rule)

    return {
        "version": 1,
        "enabled": enabled,
        "default_action": default_action,
        "user_groups": user_groups,
        "rules": normalized_rules,
        "skill_routing": _validate_skill_routing(policy.get("skill_routing")),
    }


def _compile_policy(policy: Dict[str, Any]) -> _CompiledPolicy:
    normalized = validate_policy(policy)
    user_groups = normalized["user_groups"]
    user_specific_exact: Dict[Tuple[str, str, str], _PolicyEntry] = {}
    user_specific_group: Dict[Tuple[str, str], _PolicyEntry] = {}
    wildcard_exact: Dict[Tuple[str, str], _PolicyEntry] = {}
    wildcard_group: Dict[str, _PolicyEntry] = {}

    for rule in normalized["rules"]:
        if not rule.get("enabled", True):
            continue

        users = set()
        user_wildcard = False
        for ref in rule["user_refs"]:
            if ref == "*":
                user_wildcard = True
                continue
            if ref.startswith("@"):
                users.update(user_groups.get(ref[1:], []))
            else:
                users.add(ref)

        entry = _PolicyEntry(rule_id=rule["id"], action=rule["action"])
        for command in rule["commands"]:
            group = _clean_key(command.get("group"))
            subcommand = _clean_key(command.get("subcommand") or "*")
            if user_wildcard:
                if subcommand == "*":
                    wildcard_group[group] = entry
                else:
                    wildcard_exact[(group, subcommand)] = entry
            for user in users:
                user_key = _clean_text(user)
                if subcommand == "*":
                    user_specific_group[(user_key, group)] = entry
                else:
                    user_specific_exact[(user_key, group, subcommand)] = entry

    return _CompiledPolicy(
        raw=normalized,
        enabled=bool(normalized["enabled"]),
        default_action=normalized["default_action"],
        user_specific_exact=user_specific_exact,
        user_specific_group=user_specific_group,
        wildcard_exact=wildcard_exact,
        wildcard_group=wildcard_group,
    )


class ApprovalPolicyProvider:
    def __init__(self):
        self._compiled: Optional[_CompiledPolicy] = None
        self._mtime_ns: int = 0
        self._size: int = -1
        self._loaded_at: float = 0
        self._next_check_at: float = 0
        self._last_error: str = ""

    @property
    def path(self) -> Path:
        return _policy_path()

    def _reload_interval(self) -> float:
        return max(float(getattr(config, "SKILL_EXEC_APPROVAL_POLICY_RELOAD_INTERVAL_SECONDS", 2) or 0), 0)

    @staticmethod
    def _lock_path(path: Path) -> Path:
        return Path(f"{path}.lock")

    @contextlib.contextmanager
    def _locked(self, path: Path):
        lock_path = self._lock_path(path)
        deadline = time.monotonic() + 5
        while True:
            try:
                os.mkdir(lock_path)
                break
            except FileExistsError:
                with contextlib.suppress(FileNotFoundError, OSError):
                    if time.time() - lock_path.stat().st_mtime > 5:
                        os.rmdir(lock_path)
                        continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"approval policy lock timeout: {lock_path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.rmdir(lock_path)

    def _load_from_disk(self, path: Path) -> None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            self._compiled = None
            self._mtime_ns = 0
            self._size = -1
            self._loaded_at = time.time()
            self._last_error = ""
            return

        if stat.st_mtime_ns == self._mtime_ns and stat.st_size == self._size:
            return

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            compiled = _compile_policy(raw)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            return

        self._compiled = compiled
        self._mtime_ns = stat.st_mtime_ns
        self._size = stat.st_size
        self._loaded_at = time.time()
        self._last_error = ""

    def load(self, *, force: bool = False) -> Optional[_CompiledPolicy]:
        now = time.monotonic()
        if not force and now < self._next_check_at:
            return self._compiled
        self._next_check_at = now + self._reload_interval()
        self._load_from_disk(self.path)
        return self._compiled

    def evaluate(self, *, user_id: str, group: str, subcommand: str) -> Optional[PolicyEvaluation]:
        compiled = self.load()
        if compiled is None:
            return None

        group_key = _clean_key(group)
        subcommand_key = _clean_key(subcommand or "*")
        if not group_key:
            return PolicyEvaluation(False, "dynamic_policy_missing_lanke_command")
        if not compiled.enabled:
            return PolicyEvaluation(False, "dynamic_policy_disabled")

        user_key = _clean_text(user_id)
        command_label = f"{group_key}/{subcommand_key or '*'}"
        entry = (
            compiled.user_specific_exact.get((user_key, group_key, subcommand_key))
            or compiled.user_specific_group.get((user_key, group_key))
            or compiled.wildcard_exact.get((group_key, subcommand_key))
            or compiled.wildcard_group.get(group_key)
        )
        if entry is None:
            required = compiled.default_action == "require_approval"
            return PolicyEvaluation(required, f"dynamic_policy_default_{compiled.default_action}:{command_label}", compiled.default_action)

        required = entry.action == "require_approval"
        return PolicyEvaluation(required, f"matched_dynamic_policy:{entry.rule_id}:{command_label}", entry.action, entry.rule_id)

    def resolve_skill_scope(self, *, user_id: str, role: str = "") -> Dict[str, Any]:
        """Resolve the effective Skill root for one request.

        A missing role always means the existing per-user directory.  A role
        is allowed to select a shared directory only when it is declared in
        ``skill_routing.roles``; users in ``private_skill_users`` stay on their
        automatically derived personal directory even when a role is passed.
        """
        compiled = self.load()
        requested_role = _clean_text(role)
        user_key = _clean_text(user_id)
        if not requested_role:
            return {
                "ok": True,
                "requested_role": "",
                "effective_role": "",
                "effective_scope": "user_private",
                "shared_skills_path": "",
                "role_override_reason": "role_missing",
            }
        if not _ROLE_NAME_RE.fullmatch(requested_role):
            return {
                "ok": False,
                "error_type": "invalid_skill_role",
                "error": f"Skill 角色名称无效: {requested_role}",
                "requested_role": requested_role,
            }
        if self._last_error:
            return {
                "ok": False,
                "error_type": "skill_routing_policy_invalid",
                "error": "Skill 角色路由策略无效",
                "requested_role": requested_role,
            }
        if compiled is None:
            return {
                "ok": False,
                "error_type": "skill_routing_unconfigured",
                "error": "未配置 Skill 角色路由策略",
                "requested_role": requested_role,
            }

        routing = compiled.raw.get("skill_routing") or {}
        if user_key in set(routing.get("private_skill_users") or []):
            return {
                "ok": True,
                "requested_role": requested_role,
                "effective_role": requested_role,
                "effective_scope": "user_private",
                "shared_skills_path": "",
                "role_override_reason": "private_skill_user",
            }
        if not routing.get("enabled", False):
            return {
                "ok": False,
                "error_type": "skill_routing_disabled",
                "error": "Skill 角色路由未启用",
                "requested_role": requested_role,
            }
        roles = routing.get("roles") or {}
        role_config = roles.get(requested_role)
        if role_config is None:
            role_config = next(
                (value for key, value in roles.items() if _clean_key(key) == _clean_key(requested_role)),
                None,
            )
        if not isinstance(role_config, dict):
            return {
                "ok": False,
                "error_type": "unknown_skill_role",
                "error": f"未配置 Skill 角色: {requested_role}",
                "requested_role": requested_role,
            }
        if not role_config.get("enabled", True):
            return {
                "ok": False,
                "error_type": "skill_role_disabled",
                "error": f"Skill 角色已禁用: {requested_role}",
                "requested_role": requested_role,
            }
        shared_path = str(role_config.get("shared_skills_path") or "").strip()
        try:
            canonical_path = Path(shared_path).expanduser().resolve()
            user_base = Path(
                getattr(config, "USER_SPACE_BASE", ".") or "."
            ).expanduser().resolve()
            if canonical_path == user_base or user_base in canonical_path.parents:
                return {
                    "ok": False,
                    "error_type": "skill_role_path_forbidden",
                    "error": f"Skill 角色共享目录不能位于用户空间内: {requested_role}",
                    "requested_role": requested_role,
                }
            shared_path = str(canonical_path)
        except Exception:
            return {
                "ok": False,
                "error_type": "skill_role_path_invalid",
                "error": f"Skill 角色共享目录无效: {requested_role}",
                "requested_role": requested_role,
            }
        return {
            "ok": True,
            "requested_role": requested_role,
            "effective_role": requested_role,
            "effective_scope": "role_shared",
            "shared_skills_path": shared_path,
            "role_override_reason": "role_shared",
        }

    def write_policy(self, policy: Dict[str, Any]) -> Dict[str, Any]:
        compiled = _compile_policy(policy)
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(path):
            tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
            tmp_path.write_text(json.dumps(compiled.raw, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, path)

        stat = path.stat()
        self._compiled = compiled
        self._mtime_ns = stat.st_mtime_ns
        self._size = stat.st_size
        self._loaded_at = time.time()
        self._last_error = ""
        self._next_check_at = time.monotonic() + self._reload_interval()
        return self.snapshot()

    def snapshot(self, *, force: bool = False) -> Dict[str, Any]:
        self.load(force=force)
        return {
            "policy": self._compiled.raw if self._compiled is not None else None,
            "path": str(self.path),
            "loaded_at": self._loaded_at,
            "mtime_ns": self._mtime_ns,
            "size": self._size,
            "last_error": self._last_error,
        }


_approval_policy_provider: Optional[ApprovalPolicyProvider] = None


def get_approval_policy_provider() -> ApprovalPolicyProvider:
    global _approval_policy_provider
    if _approval_policy_provider is None:
        _approval_policy_provider = ApprovalPolicyProvider()
    return _approval_policy_provider


def reset_approval_policy_provider() -> None:
    global _approval_policy_provider
    _approval_policy_provider = None
