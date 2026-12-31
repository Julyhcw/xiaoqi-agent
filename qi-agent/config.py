"""
配置管理
"""
import importlib.util
import json
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 项目根目录
BASE_DIR = Path(__file__).parent

# 模型配置写在 llm_models.py 的 CONFIGS 里。用哪一段由环境变量 LLM_MODELS_ENV 决定，
# 和 .env、.env.test、.env.prod 里的其他配置同一条加载路径，不设默认值。
LLM_MODELS_FILE = BASE_DIR / (os.getenv("LLM_MODELS_FILE", "").strip() or "llm_models.py")
LLM_MODELS_ENV = os.getenv("LLM_MODELS_ENV", "").strip()
_LLM_ENDPOINT_KEYS = ("base_url", "api_key")
_LLM_NON_REQUEST_KEYS = (*_LLM_ENDPOINT_KEYS, "thinking_params", "non_thinking_params")


def _load_llm_models_file(path: Path) -> tuple:
    if not path.is_file():
        return "", {}
    spec = importlib.util.spec_from_file_location("llm_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configs = getattr(module, "CONFIGS", None)
    if not isinstance(configs, dict):
        raise ValueError(f"{path} 必须定义 CONFIGS，键为 dev、test、prod")
    env_name = LLM_MODELS_ENV
    if not env_name:
        raise ValueError(
            "未设置 LLM_MODELS_ENV。在 .env 中写 dev，在 .env.test 中写 test，在 .env.prod 中写 prod"
        )
    if env_name not in configs:
        raise ValueError(
            f"{path} 没有环境 {env_name!r}，现有环境：{', '.join(map(str, configs))}"
        )
    selected = configs[env_name]
    if not isinstance(selected, dict):
        raise ValueError(f"{path} 的 CONFIGS[{env_name!r}] 必须是字典")
    models = selected.get("models", {})
    if not isinstance(models, dict):
        raise ValueError(f"{path} 的 CONFIGS[{env_name!r}]['models'] 必须是以模型名为键的字典")
    default_model = str(selected.get("default_model") or "")
    return default_model, {str(name): dict(item) for name, item in models.items()}


MODEL, LLM_MODELS = _load_llm_models_file(LLM_MODELS_FILE)


def llm_endpoint(model: str) -> tuple:
    """返回 (api_key, base_url)。模型没配置时用默认模型的地址。"""
    item = LLM_MODELS.get(model or "") or LLM_MODELS.get(MODEL, {})
    return item.get("api_key", ""), item.get("base_url", "")


def llm_model_request(model: str) -> dict:
    """返回该模型的 OpenAI 请求参数（去掉 base_url、api_key 及模式参数元数据）。"""
    item = LLM_MODELS.get(model or "", {})
    return {k: v for k, v in item.items() if k not in _LLM_NON_REQUEST_KEYS}


def llm_model_mode_params(model: str, enable_thinking: bool) -> dict:
    """返回该模型在思考 / 非思考模式下的专属采样参数覆盖；未配置时返回空字典。"""
    item = LLM_MODELS.get(model or "", {})
    key = "thinking_params" if enable_thinking else "non_thinking_params"
    params = item.get(key)
    return dict(params) if isinstance(params, dict) else {}


def llm_model_enable_thinking(model: str):
    """模型配置里的思考开关；没写时返回 None。"""
    extra_body = llm_model_request(model).get("extra_body") or {}
    if "enable_thinking" in extra_body:
        return extra_body["enable_thinking"]
    return (extra_body.get("chat_template_kwargs") or {}).get("enable_thinking")


SKILL_EXPERIENCE_ENABLED = os.getenv("SKILL_EXPERIENCE_ENABLED", "true").lower() == "true"
EMIT_CARD_RETRY_MAX_RETRIES = max(
    0, int(os.getenv("EMIT_CARD_RETRY_MAX_RETRIES", "2"))
)
SKILL_RECOMMENDATIONS_ENABLED = os.getenv(
    "SKILL_RECOMMENDATIONS_ENABLED", "false"
).strip().lower() in {"1", "true", "yes", "on"}
SKILL_RECOMMENDATIONS_TIMEOUT_SECONDS = max(
    0.1, float(os.getenv("SKILL_RECOMMENDATIONS_TIMEOUT_SECONDS", "30"))
)
SKILL_RECOMMENDATIONS_MAX_ITEMS = max(
    1, min(3, int(os.getenv("SKILL_RECOMMENDATIONS_MAX_ITEMS", "3")))
)
SKILL_RECOMMENDATIONS_MAX_CONCURRENT = max(
    1, int(os.getenv("SKILL_RECOMMENDATIONS_MAX_CONCURRENT", "10"))
)
# skill_exec_command 命中 approval 规则时是否要求前端确认；默认关闭，避免影响现有部署。
SKILL_EXEC_APPROVAL_ENABLED = os.getenv("SKILL_EXEC_APPROVAL_ENABLED", "false").lower() == "true"
# 单次确认最长等待时间；超时后不执行命令并返回工具错误。
SKILL_EXEC_APPROVAL_TIMEOUT_SECONDS = float(os.getenv("SKILL_EXEC_APPROVAL_TIMEOUT_SECONDS", "300"))
# 确认链路异常或缺失 session_id 时是否拒绝执行；true 优先安全，false 优先兼容。
SKILL_EXEC_APPROVAL_FAIL_CLOSED = os.getenv("SKILL_EXEC_APPROVAL_FAIL_CLOSED", "true").lower() == "true"
# approval 状态存储：memory/no-redis 用进程内存；nas 用用户 NAS 空间文件锁，适合多节点。
SKILL_EXEC_APPROVAL_STORE = os.getenv("SKILL_EXEC_APPROVAL_STORE", "memory").strip().lower()
SKILL_EXEC_APPROVAL_NAS_SUBDIR = os.getenv("SKILL_EXEC_APPROVAL_NAS_SUBDIR", ".system/approvals").strip() or ".system/approvals"
SKILL_EXEC_APPROVAL_NAS_LOCK_TIMEOUT_SECONDS = float(os.getenv("SKILL_EXEC_APPROVAL_NAS_LOCK_TIMEOUT_SECONDS", "5"))
SKILL_EXEC_APPROVAL_NAS_TTL_BUFFER_SECONDS = float(os.getenv("SKILL_EXEC_APPROVAL_NAS_TTL_BUFFER_SECONDS", "60"))
# 单个进程扫描同一用户审批目录时，执行过期文件删除的最小间隔。
SKILL_EXEC_APPROVAL_NAS_CLEANUP_INTERVAL_SECONDS = float(
    os.getenv("SKILL_EXEC_APPROVAL_NAS_CLEANUP_INTERVAL_SECONDS", "60")
)
SKILL_EXEC_APPROVAL_POLL_INTERVAL_SECONDS = float(os.getenv("SKILL_EXEC_APPROVAL_POLL_INTERVAL_SECONDS", "0.5"))
SKILL_EXEC_APPROVAL_POLICY_FILE = os.getenv("SKILL_EXEC_APPROVAL_POLICY_FILE", "").strip()
SKILL_EXEC_APPROVAL_POLICY_RELOAD_INTERVAL_SECONDS = float(
    os.getenv("SKILL_EXEC_APPROVAL_POLICY_RELOAD_INTERVAL_SECONDS", "2")
)
# 工作流内部仍保存 run_id/version；默认不要求用户回传流程确认码。
WORKFLOW_REQUIRE_CONFIRMATION_TOKEN = os.getenv(
    "WORKFLOW_REQUIRE_CONFIRMATION_TOKEN", "false"
).strip().lower() in {"1", "true", "yes", "on"}
# 工作流单轮执行软锁超时时间（秒）。进程异常中止时自动释放，避免卡死整个会话 30 分钟。
WORKFLOW_TURN_LOCK_TTL_SECONDS = max(
    30,
    int(os.getenv("WORKFLOW_TURN_LOCK_TTL_SECONDS", "180")),
)
# 无 Redis 多节点会话执行租约（共享 NAS mkdir 原子锁 + 后台心跳续期）。
SESSION_CROSS_NODE_LEASE_ENABLED = os.getenv("SESSION_CROSS_NODE_LEASE_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SESSION_LEASE_TTL_SECONDS = max(
    15.0,
    float(os.getenv("SESSION_LEASE_TTL_SECONDS", "60")),
)
SESSION_LEASE_WAIT_TIMEOUT_SECONDS = max(
    0.5,
    float(os.getenv("SESSION_LEASE_WAIT_TIMEOUT_SECONDS", "15")),
)
SESSION_LEASE_POLL_INTERVAL_SECONDS = max(
    0.05,
    float(os.getenv("SESSION_LEASE_POLL_INTERVAL_SECONDS", "0.25")),
)


def _csv_env_set(name: str, default: str = "") -> set:
    return {
        item.strip().lower()
        for item in os.getenv(name, default).split(",")
        if item.strip()
    }


# 需要前端确认的 lanke 命令组。只匹配 `lanke` 后第一个业务 token，例如 intent-customer；为空表示不拦截任何 lanke。
SKILL_EXEC_APPROVAL_LANKE_COMMAND_GROUPS = _csv_env_set("SKILL_EXEC_APPROVAL_LANKE_COMMAND_GROUPS")

# 名单内 Skill 不触发运行时“未调用工具”纠偏。适用于写作/总结/纯 prompt 类 Skill。
SKILL_TOOL_RETRY_DISABLED_SKILLS = _csv_env_set("SKILL_TOOL_RETRY_DISABLED_SKILLS")

# 名单内 Skill 在 skill_exec_command 成功后直接返回 CLI 原始输出，不再调用 LLM 总结。
SKILL_RAW_CLI_OUTPUT_SKILLS = _csv_env_set("SKILL_RAW_CLI_OUTPUT_SKILLS")

# 名单内 Skill 在 skill_exec_command 成功后，要求模型完整保留 CLI 结果关键内容和格式。
SKILL_CLI_RESULT_PRESERVE_SKILLS = _csv_env_set("SKILL_CLI_RESULT_PRESERVE_SKILLS")


# 内部 LLM 任务画像。主聊天流程不传 task_type，按 request.enable_thinking 和 llm_models.py 里的模型配置走。
# 这些画像只给 grounding 裁判、摘要、记忆整理等内部辅助任务使用，避免小任务默认开启 thinking 增加延迟和 token。
_DEFAULT_LLM_TASK_PROFILES = {
    "grounding_judge": {
        "enable_thinking": False,
        "temperature": 0,
        "timeout_seconds": 30,
    },
    # 完成裁判在业务 Skill 的收尾路径上，必须短、无思考、无 SDK 重试画像。
    # 外层 Completion Gate 还会用更短的 asyncio 超时兜底。
    "completion_gate_judge": {
        "enable_thinking": False,
        "temperature": 0,
        "timeout_seconds": 5,
        # OpenAI SDK 默认会重试；完成裁判在请求收尾路径上，不能把一次
        # 5 秒请求放大成多次重试后的长尾。
        "max_retries": 0,
    },
    "history_summary": {
        "enable_thinking": False,
        "temperature": 0.3,
    },
    "message_classifier": {
        "enable_thinking": False,
        "temperature": 0,
        "timeout_seconds": 30,
    },
    "active_task_classifier": {
        "enable_thinking": False,
        "temperature": 0,
        "timeout_seconds": 30,
    },
    "image_context_summary": {
        "enable_thinking": False,
        "temperature": 0.2,
    },
    "file_context_summary": {
        "enable_thinking": False,
        "temperature": 0.2,
    },
    "pending_skill_action_judge": {
        "enable_thinking": False,
        "temperature": 0,
    },
    "memory_cleanup": {
        "enable_thinking": False,
        "temperature": 0.2,
    },
    "recommendation": {
        "enable_thinking": False,
        "temperature": 0,
        "max_retries": 0,
        "max_tokens": 256,
    },
    # 工作流内部结构化 JSON 裁判（规划、确认、选择、参数出处校验、完成状态分类）：
    # 默认关闭深度思考、零温度、短超时，避免多跳串行调用拖慢响应或思考截断 JSON。
    "workflow_judge": {
        "enable_thinking": False,
        "temperature": 0,
        "timeout_seconds": 30,
    },
    # 工作流最终汇报总结：默认关闭深度思考，保证输出预算留给业务明细汇总。
    "workflow_report": {
        "enable_thinking": False,
        "temperature": 0,
    },
    # 工作流节点 ReAct 工具执行：零温度保持参数提取稳定。
    "workflow": {
        "temperature": 0,
    },
}


def _load_llm_task_profiles_json() -> dict:
    """读取 LLM_TASK_PROFILES_JSON，用于覆盖或扩展默认内部任务画像。"""
    raw = os.getenv("LLM_TASK_PROFILES_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _merge_llm_task_profiles() -> dict:
    profiles = {
        name: dict(profile)
        for name, profile in _DEFAULT_LLM_TASK_PROFILES.items()
        if isinstance(profile, dict)
    }
    for name, profile in _load_llm_task_profiles_json().items():
        if not isinstance(profile, dict):
            continue
        base = profiles.get(str(name), {})
        merged = dict(base)
        merged.update(profile)
        if str(name) == "recommendation":
            try:
                recommendation_max_tokens = int(merged.get("max_tokens", 256))
            except (TypeError, ValueError):
                recommendation_max_tokens = 256
            merged["max_tokens"] = max(1, min(256, recommendation_max_tokens))
        profiles[str(name)] = merged
    return profiles


# 可配置字段包括 model、enable_thinking、preserve_thinking、thinking_token_budget、
# temperature、timeout_seconds、connect_timeout_seconds、pool_timeout_seconds、
# write_timeout_seconds、read_timeout_seconds、max_retries、top_p、top_k、min_p、
# presence_penalty、repetition_penalty、max_tokens。兼容字段 timeout_seconds 只覆盖 read。
LLM_TASK_PROFILES = _merge_llm_task_profiles()


def get_llm_task_profile(task_type: str) -> dict:
    """按 task_type 返回内部 LLM 调用画像；未知 task_type 返回空配置。"""
    if not task_type:
        return {}
    profile = LLM_TASK_PROFILES.get(str(task_type), {})
    return dict(profile) if isinstance(profile, dict) else {}

# 服务配置
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7703"))

# 用户空间配置 - 支持跨平台（macOS: ~/users, Linux: /home/hcw/users）
_USER_SPACE_DEFAULT = "/home/hcw/users" if os.path.exists("/home/hcw") else str(Path.home() / "users")
USER_SPACE_BASE = os.getenv("USER_SPACE_BASE", _USER_SPACE_DEFAULT)

# GLOBAL_SKILLS_PATH 已废弃。角色共享 Skill 目录统一由
# SKILL_EXEC_APPROVAL_POLICY_FILE 的 skill_routing.roles 配置决定。
GLOBAL_SKILLS_PATH = ""

# 日志配置
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
LOG_DIR = os.getenv("LOG_DIR", "/tmp/react-agent-logs")
LLM_DUMP_ENABLED = os.getenv("LLM_DUMP_ENABLED", "false").lower() == "true"
# 请求链路默认只保留阶段汇总；临时排障时可打开全部阶段开始/完成日志。
DETAILED_FLOW_LOG_ENABLED = os.getenv("DETAILED_FLOW_LOG_ENABLED", "false").lower() == "true"
# Session/NAS 子阶段超过该耗时时输出 WARN，并附带阶段拆分。
STORAGE_SLOW_LOG_THRESHOLD_MS = max(0, int(os.getenv("STORAGE_SLOW_LOG_THRESHOLD_MS", "1000")))
# 存储阶段持续超过该时间仍未完成时输出一次“仍未完成”告警。
STORAGE_IN_PROGRESS_WARN_MS = max(0, int(os.getenv("STORAGE_IN_PROGRESS_WARN_MS", "5000")))
# 并发信号量等待超过该时间时输出慢等待告警。
CONCURRENCY_SLOW_WAIT_THRESHOLD_MS = max(
    0,
    int(os.getenv("CONCURRENCY_SLOW_WAIT_THRESHOLD_MS", "1000")),
)

# 会话配置
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "20"))  # 最大历史消息数
# 超过 MAX_HISTORY 即触发增量结构化压缩，彻底消除原 20~40 条之间的静默遗忘黑洞。
HISTORY_SUMMARY_THRESHOLD = int(os.getenv("HISTORY_SUMMARY_THRESHOLD", str(MAX_HISTORY)))
HISTORY_SUMMARY_MIN_DELTA = int(os.getenv("HISTORY_SUMMARY_MIN_DELTA", "6"))  # 被截部分增长超过此数量才重新生成摘要
LLM_HISTORY_INCLUDE_TOOL_TRACE = os.getenv("LLM_HISTORY_INCLUDE_TOOL_TRACE", "false").lower() == "true"
LLM_HISTORY_INCLUDE_EXECUTION_FACTS = os.getenv(
    "LLM_HISTORY_INCLUDE_EXECUTION_FACTS",
    "true",
).lower() == "true"
LLM_HISTORY_INCLUDED_TOOL_NAMES = _csv_env_set("LLM_HISTORY_INCLUDED_TOOL_NAMES", "skill_exec_command")
LLM_HISTORY_MAX_TOOL_CALLS_PER_ASSISTANT_MESSAGE = int(
    os.getenv("LLM_HISTORY_MAX_TOOL_CALLS_PER_ASSISTANT_MESSAGE", "8")
)

# 并发配置
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "100"))  # 全局最大并发
MAX_CONCURRENT_PER_USER = int(os.getenv("MAX_CONCURRENT_PER_USER", "5"))   # 每用户最大并发
MAX_CONCURRENT_PER_SESSION = int(os.getenv("MAX_CONCURRENT_PER_SESSION", "1"))  # 每会话最大并发
MAX_SKILL_SWITCHES_PER_TURN = int(os.getenv("MAX_SKILL_SWITCHES_PER_TURN", "3"))  # 单轮最多成功切换/串联 Skill 次数
# 轮内 switch_skill 采用 Append-Only 注入（SKILL.md 随 tool 结果返回，不篡改 system_prompt 以保住前缀 KV Cache）。
SKILL_SWITCH_APPEND_ONLY_ENABLED = os.getenv(
    "SKILL_SWITCH_APPEND_ONLY_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}

# 可从 Session 重建的非关键 NAS 写入：有界、按 key 合并、少量 worker。
NONCRITICAL_IO_QUEUE_MAX_KEYS = int(os.getenv("NONCRITICAL_IO_QUEUE_MAX_KEYS", "1000"))
NONCRITICAL_IO_MAX_ITEMS_PER_KEY = int(os.getenv("NONCRITICAL_IO_MAX_ITEMS_PER_KEY", "100"))
NONCRITICAL_IO_WORKERS = int(os.getenv("NONCRITICAL_IO_WORKERS", "2"))
NONCRITICAL_IO_FLUSH_INTERVAL_SECONDS = float(os.getenv("NONCRITICAL_IO_FLUSH_INTERVAL_SECONDS", "1.0"))
NONCRITICAL_IO_DRAIN_TIMEOUT_SECONDS = float(os.getenv("NONCRITICAL_IO_DRAIN_TIMEOUT_SECONDS", "10.0"))
FILE_IO_WORKERS = max(1, int(os.getenv("FILE_IO_WORKERS", "8")))

# SkillManager 全局缓存。每个用户一个 manager，需限制长期运行时的常驻用户数。
SKILL_MANAGER_CACHE_MAX_USERS = int(os.getenv("SKILL_MANAGER_CACHE_MAX_USERS", "500"))
SKILL_MANAGER_CACHE_TTL_SECONDS = int(os.getenv("SKILL_MANAGER_CACHE_TTL_SECONDS", "3600"))
SKILL_DISCOVERY_SIGNATURE_TTL_SECONDS = float(
    os.getenv("SKILL_DISCOVERY_SIGNATURE_TTL_SECONDS", "30")
)

# 超时配置
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "90"))  # 兼容旧配置，作为非流式 read 默认值
# 非流式模型请求使用四阶段超时；read 默认继承旧 LLM_TIMEOUT_SECONDS，避免截短模型生成。
LLM_CONNECT_TIMEOUT_SECONDS = float(os.getenv("LLM_CONNECT_TIMEOUT_SECONDS", "5"))
LLM_POOL_TIMEOUT_SECONDS = float(os.getenv("LLM_POOL_TIMEOUT_SECONDS", "5"))
LLM_WRITE_TIMEOUT_SECONDS = float(os.getenv("LLM_WRITE_TIMEOUT_SECONDS", "10"))
LLM_READ_TIMEOUT_SECONDS = float(os.getenv("LLM_READ_TIMEOUT_SECONDS", str(LLM_TIMEOUT_SECONDS)))
# 流式主链路使用独立超时和重试预算，避免 SDK 默认重试形成 90/180/270 秒长尾。
LLM_STREAM_SDK_MAX_RETRIES = int(os.getenv("LLM_STREAM_SDK_MAX_RETRIES", "0"))
LLM_STREAM_CONNECT_TIMEOUT_SECONDS = float(os.getenv("LLM_STREAM_CONNECT_TIMEOUT_SECONDS", "5"))
LLM_STREAM_POOL_TIMEOUT_SECONDS = float(os.getenv("LLM_STREAM_POOL_TIMEOUT_SECONDS", "5"))
LLM_STREAM_WRITE_TIMEOUT_SECONDS = float(os.getenv("LLM_STREAM_WRITE_TIMEOUT_SECONDS", "10"))
LLM_STREAM_READ_TIMEOUT_SECONDS = float(os.getenv("LLM_STREAM_READ_TIMEOUT_SECONDS", "30"))
LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS = float(
    os.getenv("LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS", "60")
)
LLM_STREAM_APP_MAX_RETRIES = int(os.getenv("LLM_STREAM_APP_MAX_RETRIES", "1"))
LLM_STREAM_RETRY_MIN_REMAINING_SECONDS = float(
    os.getenv("LLM_STREAM_RETRY_MIN_REMAINING_SECONDS", "15")
)
LLM_STREAM_RETRY_DELAY_SECONDS = float(os.getenv("LLM_STREAM_RETRY_DELAY_SECONDS", "0.5"))
# 工具调用成功返回后，进入整理回复轮时自动关闭深度思考以降低尾延迟（用户显式指定 enable_thinking 时仍以用户为准）。
LLM_POST_TOOL_DISABLE_THINKING = os.getenv(
    "LLM_POST_TOOL_DISABLE_THINKING", "false"
).strip().lower() in {"1", "true", "yes", "on"}
LLM_BUSY_MESSAGE = os.getenv("LLM_BUSY_MESSAGE", "模型资源繁忙，请稍后再试")  # 模型超时/无响应时返回的话术
TOOL_EXECUTION_TIMEOUT_SECONDS = int(os.getenv("TOOL_EXECUTION_TIMEOUT_SECONDS", "150"))  # 单个工具总执行超时
MAX_COMMAND_TIMEOUT_SECONDS = int(os.getenv("MAX_COMMAND_TIMEOUT_SECONDS", "120"))  # 命令/Skill 脚本最大允许超时
STREAM_CANCEL_POLL_SECONDS = float(os.getenv("STREAM_CANCEL_POLL_SECONDS", "0.5"))  # 本节点取消事件/取消收件箱检查间隔
STREAM_CANCEL_FALLBACK_POLL_SECONDS = float(
    os.getenv("STREAM_CANCEL_FALLBACK_POLL_SECONDS", "60")
)  # 旧版 NAS marker 的进程级低频兜底扫描间隔
FRONTEND_CONTEXT_EVENT_MAX_EVENTS = int(os.getenv("FRONTEND_CONTEXT_EVENT_MAX_EVENTS", "20"))  # 每个会话保留的前端上下文事件数
FRONTEND_CONTEXT_EVENT_MAX_CHARS = int(os.getenv("FRONTEND_CONTEXT_EVENT_MAX_CHARS", "8000"))  # 单条前端上下文最大字符数
TOOL_RESULT_INLINE_MAX_CHARS = int(os.getenv("TOOL_RESULT_INLINE_MAX_CHARS", "80000"))  # 工具结果超过该字符数后写入 artifact
TOOL_RESULT_PREVIEW_CHARS = int(os.getenv("TOOL_RESULT_PREVIEW_CHARS", "8000"))  # 大工具结果返回给模型/前端的预览字符数
TOOL_RESULT_ARTIFACT_MAX_BYTES = int(os.getenv("TOOL_RESULT_ARTIFACT_MAX_BYTES", str(10 * 1024 * 1024)))  # 单个 artifact 最大写入字节数
CARD_PAYLOAD_MAX_BYTES = int(os.getenv("CARD_PAYLOAD_MAX_BYTES", str(64 * 1024)))  # 单张卡片 payload 最大序列化字节数
# 兼容部分模型将参数卡片 JSON 写入正文但未发起 emit_card 工具调用。
# 默认开启；异常时可通过环境变量显式设为 false 快速关闭。
CARD_CONTENT_RECOVERY_ENABLED = os.getenv(
    "CARD_CONTENT_RECOVERY_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}
# Recover an explicitly requested card from the selected Skill's successful
# business-tool result when the model still returns a blank response.
CARD_BUSINESS_RESULT_RECOVERY_ENABLED = os.getenv(
    "CARD_BUSINESS_RESULT_RECOVERY_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}
# 上下文字符预算是 token 预算的保守近似；默认按 64k 上下文模型档位设置（~128K 字符），128k+ 模型可通过 env 调大。
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", "128000"))  # 单次 LLM 请求上下文字符预算（粗略）
CONTEXT_SYSTEM_MAX_CHARS = int(os.getenv("CONTEXT_SYSTEM_MAX_CHARS", "60000"))  # system prompt 最大字符数
CONTEXT_HISTORY_MAX_CHARS = int(os.getenv("CONTEXT_HISTORY_MAX_CHARS", "50000"))  # 跨轮历史消息最大字符数（不含本轮工具轨迹）
CONTEXT_TOOL_RESULT_MAX_CHARS = int(os.getenv("CONTEXT_TOOL_RESULT_MAX_CHARS", "80000"))  # 单条 tool 结果最大字符数
CONTEXT_USER_INPUT_MAX_CHARS = int(os.getenv("CONTEXT_USER_INPUT_MAX_CHARS", "40000"))  # 当前用户输入最大字符数
# 本轮超总预算时优先折叠更早的工具输出（Observation Masking），保留最近 N 条工具结果原文。
CONTEXT_OBSERVATION_MASK_KEEP_RECENT = max(1, int(os.getenv("CONTEXT_OBSERVATION_MASK_KEEP_RECENT", "2")))
CONTEXT_OBSERVATION_MASK_MIN_CHARS = max(200, int(os.getenv("CONTEXT_OBSERVATION_MASK_MIN_CHARS", "800")))
CONTEXT_USER_IMAGE_MAX_COUNT = int(os.getenv("CONTEXT_USER_IMAGE_MAX_COUNT", "9"))  # 当前用户输入最多保留图片数，0 表示不保留图片
CONTEXT_IMAGE_PART_CHAR_COST = int(os.getenv("CONTEXT_IMAGE_PART_CHAR_COST", "512"))  # 图片内容块在字符预算中的估算成本，不按 base64 长度计
CONTEXT_IMAGE_PART_TOKEN_COST = int(os.getenv("CONTEXT_IMAGE_PART_TOKEN_COST", "256"))  # 图片内容块在 Token 预算中的估算成本
# 可选 Token 预算（>0 时生效；0 表示按字符预算自动推导，兼容现有配置）
CONTEXT_MAX_TOKENS = int(os.getenv("CONTEXT_MAX_TOKENS", "0"))
CONTEXT_SYSTEM_MAX_TOKENS = int(os.getenv("CONTEXT_SYSTEM_MAX_TOKENS", "0"))
CONTEXT_HISTORY_MAX_TOKENS = int(os.getenv("CONTEXT_HISTORY_MAX_TOKENS", "0"))
CONTEXT_TOOL_RESULT_MAX_TOKENS = int(os.getenv("CONTEXT_TOOL_RESULT_MAX_TOKENS", "0"))
CONTEXT_USER_INPUT_MAX_TOKENS = int(os.getenv("CONTEXT_USER_INPUT_MAX_TOKENS", "0"))
GROUNDING_POLICY = os.getenv("GROUNDING_POLICY", "business_grounded").strip().lower()  # off / business_grounded / strict
# 是否启用 grounding 二次裁判。仅当现有规则准备触发兜底/拦截时才额外调用一次非思考 LLM。
GROUNDING_JUDGE_ENABLED = os.getenv("GROUNDING_JUDGE_ENABLED", "true").lower() == "true"
# grounding 裁判的外层等待超时时间；LLM task profile 中的 timeout_seconds 是传给模型客户端的请求超时。
GROUNDING_JUDGE_TIMEOUT_SECONDS = float(os.getenv("GROUNDING_JUDGE_TIMEOUT_SECONDS", "8"))
# 裁判可查看的候选回答最大字符数，避免长回复导致裁判 prompt 膨胀。
GROUNDING_JUDGE_MAX_RESPONSE_CHARS = int(os.getenv("GROUNDING_JUDGE_MAX_RESPONSE_CHARS", "1200"))
# 裁判可查看的路由/工具上下文最大字符数；只传摘要/预览/artifact 信息，不传完整大工具结果。
GROUNDING_JUDGE_MAX_CONTEXT_CHARS = int(os.getenv("GROUNDING_JUDGE_MAX_CONTEXT_CHARS", "3000"))
# 裁判始终接收全量工具统计；该值只限制附带的工具结果明细样例数量。
JUDGE_TOOL_DETAIL_MAX_ITEMS = int(os.getenv("JUDGE_TOOL_DETAIL_MAX_ITEMS", "8"))
# 裁判失败时是否安全兜底：true 表示超时、异常、非法 JSON 时沿用原规则，优先防幻觉。
GROUNDING_JUDGE_FAIL_CLOSED = os.getenv("GROUNDING_JUDGE_FAIL_CLOSED", "true").lower() == "true"
# 工具失败后的虚假终态最多允许几轮内部纠偏；独立于全局 Agent iteration/tool-call 预算。
FAILED_TOOL_REACT_MAX_RETRIES = int(os.getenv("FAILED_TOOL_REACT_MAX_RETRIES", "1"))
# Completion Gate：业务 Skill 已有真实工具结果后，模型的终止候选必须经过完成校验，
# 防止“接下来继续处理”这类正文被当作最终答案。observe 仅记录，enforce 才阻止终止。
COMPLETION_GATE_ENABLED = os.getenv("COMPLETION_GATE_ENABLED", "true").lower() == "true"
COMPLETION_GATE_MODE = os.getenv("COMPLETION_GATE_MODE", "enforce").strip().lower()
if COMPLETION_GATE_MODE not in {"observe", "enforce"}:
    COMPLETION_GATE_MODE = "enforce"
COMPLETION_GATE_MAX_CONTINUES = int(os.getenv("COMPLETION_GATE_MAX_CONTINUES", "2"))
COMPLETION_GATE_TIMEOUT_SECONDS = float(os.getenv("COMPLETION_GATE_TIMEOUT_SECONDS", "5"))
COMPLETION_GATE_MAX_RESPONSE_CHARS = int(os.getenv("COMPLETION_GATE_MAX_RESPONSE_CHARS", "1600"))
COMPLETION_GATE_MAX_CONTEXT_CHARS = int(os.getenv("COMPLETION_GATE_MAX_CONTEXT_CHARS", "4000"))
COMPLETION_GATE_FAIL_CLOSED = os.getenv("COMPLETION_GATE_FAIL_CLOSED", "true").lower() == "true"
IMAGE_CONTEXT_SUMMARY_ENABLED = os.getenv("IMAGE_CONTEXT_SUMMARY_ENABLED", "true").lower() == "true"
IMAGE_CONTEXT_SUMMARY_MAX_IMAGES = int(os.getenv("IMAGE_CONTEXT_SUMMARY_MAX_IMAGES", "6"))
IMAGE_CONTEXT_SUMMARY_MAX_CONTEXTS = int(os.getenv("IMAGE_CONTEXT_SUMMARY_MAX_CONTEXTS", "5"))
IMAGE_CONTEXT_SUMMARY_MAX_CHARS = int(os.getenv("IMAGE_CONTEXT_SUMMARY_MAX_CHARS", "2000"))
IMAGE_CONTEXT_SUMMARY_TIMEOUT_SECONDS = int(os.getenv("IMAGE_CONTEXT_SUMMARY_TIMEOUT_SECONDS", "45"))
FILE_CONTEXT_SUMMARY_ENABLED = os.getenv("FILE_CONTEXT_SUMMARY_ENABLED", "true").lower() == "true"
FILE_CONTEXT_SUMMARY_MAX_FILES = int(os.getenv("FILE_CONTEXT_SUMMARY_MAX_FILES", "5"))
FILE_CONTEXT_SUMMARY_MAX_CONTEXTS = int(os.getenv("FILE_CONTEXT_SUMMARY_MAX_CONTEXTS", "5"))
FILE_CONTEXT_SUMMARY_MAX_CHARS = int(os.getenv("FILE_CONTEXT_SUMMARY_MAX_CHARS", "3000"))
FILE_CONTEXT_SUMMARY_PARSE_MAX_CHARS = int(os.getenv("FILE_CONTEXT_SUMMARY_PARSE_MAX_CHARS", "12000"))
FILE_CONTEXT_SUMMARY_TIMEOUT_SECONDS = int(os.getenv("FILE_CONTEXT_SUMMARY_TIMEOUT_SECONDS", "45"))
DOCUMENT_UPLOAD_MAX_BYTES = int(os.getenv("DOCUMENT_UPLOAD_MAX_BYTES", str(20 * 1024 * 1024)))  # 单个上传文档最大字节数
DOCUMENT_UPLOAD_TOTAL_MAX_BYTES = int(os.getenv("DOCUMENT_UPLOAD_TOTAL_MAX_BYTES", str(50 * 1024 * 1024)))  # 单轮上传文档总大小限制
DOCUMENT_UPLOAD_MAX_FILES = int(os.getenv("DOCUMENT_UPLOAD_MAX_FILES", "8"))  # 单轮最多上传文档数
DOCUMENT_PARSE_MAX_CHARS = int(os.getenv("DOCUMENT_PARSE_MAX_CHARS", "0"))  # 文档解析正文字符上限，0 表示不限
STREAM_HEARTBEAT_SECONDS = int(os.getenv("STREAM_HEARTBEAT_SECONDS", "15"))  # SSE 无事件时心跳间隔
STREAM_AUTO_DIRECT_ENABLED = os.getenv("STREAM_AUTO_DIRECT_ENABLED", "true").lower() == "true"  # 简短寒暄流式请求是否自动走无工具
STREAM_AUTO_DIRECT_MAX_CHARS = int(os.getenv("STREAM_AUTO_DIRECT_MAX_CHARS", "24"))  # 自动无工具流式的最大文本长度
STREAM_DIRECT_MODES = {
    mode.strip()
    for mode in os.getenv("STREAM_DIRECT_MODES", "direct,no_tools").split(",")
    if mode.strip()
}  # 这些 mode 在流式接口中强制禁用工具
TOOL_WATCHDOG_INTERVAL_SECONDS = int(os.getenv("TOOL_WATCHDOG_INTERVAL_SECONDS", "30"))  # 工具卡住检测扫描间隔
TOOL_STUCK_THRESHOLD_SECONDS = int(
    os.getenv("TOOL_STUCK_THRESHOLD_SECONDS", str(TOOL_EXECUTION_TIMEOUT_SECONDS + 30))
)  # 工具运行超过该时间仍未结束时记录 stuck 日志
STREAM_STATUS_EVENTS_ENABLED = os.getenv("STREAM_STATUS_EVENTS_ENABLED", "true").lower() == "true"  # SSE 是否输出 status 阶段事件

# 文件型长期记忆（QwenPaw 风格）：Markdown 是真实数据源，检索结果按工具结果注入上下文。
MEMORY_TOOLS_ENABLED = os.getenv("MEMORY_TOOLS_ENABLED", "false").lower() == "true"
MEMORY_AUTO_SEARCH_ENABLED = os.getenv("MEMORY_AUTO_SEARCH_ENABLED", "true").lower() == "true"
MEMORY_AUTO_SEARCH_MAX_RESULTS = int(os.getenv("MEMORY_AUTO_SEARCH_MAX_RESULTS", "2"))
MEMORY_AUTO_SEARCH_MIN_SCORE = float(os.getenv("MEMORY_AUTO_SEARCH_MIN_SCORE", "0.2"))
MEMORY_SEARCH_MAX_RESULTS = int(os.getenv("MEMORY_SEARCH_MAX_RESULTS", "5"))
MEMORY_DAILY_LOG_RETENTION_DAYS = int(os.getenv("MEMORY_DAILY_LOG_RETENTION_DAYS", "30"))

# CORS 配置
# 允许跨域访问的源列表，用逗号分隔，设为 * 允许所有源（仅开发环境使用）
CORS_ORIGINS_STR = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [origin.strip() for origin in CORS_ORIGINS_STR.split(",") if origin.strip()]

# 固定专家 Subagent 目录包配置（目录为空或不存在时零开销，不注册委派工具）。
SUBAGENTS_ENABLED = os.getenv("SUBAGENTS_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SUBAGENTS_DIR = os.getenv("SUBAGENTS_DIR", "").strip()

# Skill 意图确认冷却：刚问过一次候选技能后，短时间内不重复拦截追问。
SKILL_CLARIFICATION_COOLDOWN_SECONDS = int(os.getenv("SKILL_CLARIFICATION_COOLDOWN_SECONDS", "120"))

# Phoenix 可观测性追踪
PHOENIX_ENABLED = os.getenv("PHOENIX_ENABLED", "false").lower() == "true"
PHOENIX_PORT = int(os.getenv("PHOENIX_PORT", "8803"))

# 模型安全检查配置
SAFETY_CHECK_ENABLED = os.getenv("SAFETY_CHECK_ENABLED", "false").lower() == "true"
SAFETY_CHECK_URL = os.getenv("SAFETY_CHECK_URL", "")
SAFETY_CHECK_API_KEY = os.getenv("SAFETY_CHECK_API_KEY", "")
SAFETY_CHECK_SCENE = os.getenv("SAFETY_CHECK_SCENE", "")
SAFETY_CHECK_CONNECT_TIMEOUT_SECONDS = float(os.getenv("SAFETY_CHECK_CONNECT_TIMEOUT_SECONDS", "5"))
SAFETY_CHECK_POOL_TIMEOUT_SECONDS = float(os.getenv("SAFETY_CHECK_POOL_TIMEOUT_SECONDS", "5"))
SAFETY_CHECK_WRITE_TIMEOUT_SECONDS = float(os.getenv("SAFETY_CHECK_WRITE_TIMEOUT_SECONDS", "5"))
SAFETY_CHECK_READ_TIMEOUT_SECONDS = float(os.getenv("SAFETY_CHECK_READ_TIMEOUT_SECONDS", "5"))

# 标准问答库。ripgrep 直接扫描问答库原文，不建向量索引。
QA_SEARCH_ENABLED = os.getenv("QA_SEARCH_ENABLED", "true").lower() == "true"
QA_LIBRARY_PATH = "/app/qa-library/知识库/问答库.md"
QA_DEFAULT_LIMIT = int(os.getenv("QA_DEFAULT_LIMIT", "3"))
QA_MAX_RESULTS = int(os.getenv("QA_MAX_RESULTS", "5"))
QA_RG_TIMEOUT_SECONDS = int(os.getenv("QA_RG_TIMEOUT_SECONDS", "120"))

# 通用 HTTP 工具。工具入参 timeout 仍兼容，传入时仅覆盖 read 阶段。
HTTP_REQUEST_CONNECT_TIMEOUT_SECONDS = float(os.getenv("HTTP_REQUEST_CONNECT_TIMEOUT_SECONDS", "5"))
HTTP_REQUEST_POOL_TIMEOUT_SECONDS = float(os.getenv("HTTP_REQUEST_POOL_TIMEOUT_SECONDS", "5"))
HTTP_REQUEST_WRITE_TIMEOUT_SECONDS = float(os.getenv("HTTP_REQUEST_WRITE_TIMEOUT_SECONDS", "10"))
HTTP_REQUEST_READ_TIMEOUT_SECONDS = float(os.getenv("HTTP_REQUEST_READ_TIMEOUT_SECONDS", "30"))

# 语音桌面助手模式（小智 ESP32 等语音硬件场景）：
# 开启后使用精简口语化 Prompt，停用与语音无关的业务/文件/卡片工具，降低首字延迟。
VOICE_ASSISTANT_MODE = os.getenv("VOICE_ASSISTANT_MODE", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# 联网搜索工具配置（同时支持博查 Bocha 与 Tavily，auto 自动选择已配置 Key 的引擎并支持失败降级）
WEB_SEARCH_ENABLED = os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "auto").strip().lower()
WEB_SEARCH_TIMEOUT_SECONDS = max(1.0, float(os.getenv("WEB_SEARCH_TIMEOUT_SECONDS", "6")))
WEB_SEARCH_MAX_RESULTS = max(1, min(8, int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))))
WEB_SEARCH_SNIPPET_MAX_CHARS = max(80, int(os.getenv("WEB_SEARCH_SNIPPET_MAX_CHARS", "260")))
BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "").strip()
BOCHA_API_URL = os.getenv("BOCHA_API_URL", "https://api.bochaai.com/v1/web-search").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_API_URL = os.getenv("TAVILY_API_URL", "https://api.tavily.com/search").strip()

# OpenAI 兼容接口（供外部 OpenAI SDK 调用 /v1/chat/completions）
OPENAI_COMPAT_API_KEY = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
OPENAI_COMPAT_DEFAULT_USER_ID = (
    os.getenv("OPENAI_COMPAT_DEFAULT_USER_ID", "xiaoqi_default").strip() or "xiaoqi_default"
)
OPENAI_COMPAT_STRIP_MARKDOWN = os.getenv("OPENAI_COMPAT_STRIP_MARKDOWN", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# 内置 ESP32 语音硬件直连网关配置（OTA + WebSocket + SileroVAD + 阿里云百炼 ASR/TTS）
VOICE_PUBLIC_WS_URL = os.getenv("VOICE_PUBLIC_WS_URL", "").strip()
VOICE_TIMEZONE_OFFSET_HOURS = int(os.getenv("VOICE_TIMEZONE_OFFSET_HOURS", "8"))
VOICE_IDLE_TIMEOUT_SECONDS = max(15, int(os.getenv("VOICE_IDLE_TIMEOUT_SECONDS", "45")))
VOICE_ASSISTANT_NAME = os.getenv("VOICE_ASSISTANT_NAME", "小柒").strip() or "小柒"
VOICE_WAKEUP_GREETING = os.getenv("VOICE_WAKEUP_GREETING", "我在呢！").strip() or "我在呢！"
VOICE_GOODBYE_ENABLED = os.getenv("VOICE_GOODBYE_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
VOICE_VAD_MODEL_PATH = os.getenv("VOICE_VAD_MODEL_PATH", str(BASE_DIR / "assets" / "silero_vad.onnx")).strip()
VOICE_VAD_THRESHOLD = float(os.getenv("VOICE_VAD_THRESHOLD", "0.55"))
VOICE_VAD_THRESHOLD_LOW = float(os.getenv("VOICE_VAD_THRESHOLD_LOW", "0.35"))
VOICE_VAD_MIN_SILENCE_MS = max(200, int(os.getenv("VOICE_VAD_MIN_SILENCE_MS", "400")))
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
VOICE_ASR_MODEL = os.getenv("VOICE_ASR_MODEL", "paraformer-realtime-v2").strip() or "paraformer-realtime-v2"
VOICE_ASR_FALLBACK_MODEL = (
    os.getenv("VOICE_ASR_FALLBACK_MODEL", "qwen3-asr-flash").strip() or "qwen3-asr-flash"
)
VOICE_TTS_MODEL = os.getenv("VOICE_TTS_MODEL", "cosyvoice-v2").strip() or "cosyvoice-v2"
VOICE_TTS_VOICE = os.getenv("VOICE_TTS_VOICE", "longxiaochun_v2").strip() or "longxiaochun_v2"
VOICE_TTS_SAMPLE_RATE = int(os.getenv("VOICE_TTS_SAMPLE_RATE", "16000"))
VOICE_TTS_VOLUME = max(0, min(100, int(os.getenv("VOICE_TTS_VOLUME", "50"))))
VOICE_TTS_RATE = float(os.getenv("VOICE_TTS_RATE", "1.0"))
VOICE_TTS_PRE_BUFFER_FRAMES = max(1, int(os.getenv("VOICE_TTS_PRE_BUFFER_FRAMES", "3")))
VOICE_LLM_MODEL = os.getenv("VOICE_LLM_MODEL", "").strip()

# 语音助手扩展工具配置（天气/IP 定位、新闻、音乐/网易云 API）
VOICE_DEFAULT_CITY = os.getenv("VOICE_DEFAULT_CITY", "").strip()
VOICE_WEATHER_TIMEOUT_SECONDS = max(2.0, float(os.getenv("VOICE_WEATHER_TIMEOUT_SECONDS", "6")))
VOICE_NEWS_TIMEOUT_SECONDS = max(2.0, float(os.getenv("VOICE_NEWS_TIMEOUT_SECONDS", "6")))
VOICE_MUSIC_DIR = os.getenv("VOICE_MUSIC_DIR", str(BASE_DIR / "music")).strip()
NETEASE_MUSIC_API_URL = os.getenv("NETEASE_MUSIC_API_URL", "http://netease-api:3000").strip().rstrip("/")
NETEASE_MUSIC_COOKIE = os.getenv("NETEASE_MUSIC_COOKIE", "").strip()
VOICE_MUSIC_MAX_SECONDS = max(30, int(os.getenv("VOICE_MUSIC_MAX_SECONDS", "300")))
VOICE_MUSIC_VOLUME = max(0.1, min(1.5, float(os.getenv("VOICE_MUSIC_VOLUME", "0.45"))))


# ============================================
# Prompts 配置
# ============================================
def load_prompts() -> dict:
    """加载 prompts.yaml 配置文件"""
    prompts_path = BASE_DIR / "prompts.yaml"
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompts 配置文件不存在：{prompts_path}")
    
    with open(prompts_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# 全局 prompts 配置（懒加载）
_prompts_cache = None


def get_prompts() -> dict:
    """获取 prompts 配置（带缓存）"""
    global _prompts_cache
    if _prompts_cache is None:
        _prompts_cache = load_prompts()
    return _prompts_cache


def reload_prompts() -> dict:
    """重新加载 prompts 配置（用于热重载）"""
    global _prompts_cache
    _prompts_cache = load_prompts()
    return _prompts_cache
