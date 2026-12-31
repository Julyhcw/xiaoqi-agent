"""
日志配置 - 使用 loguru
"""
import sys
import os
import re
import socket
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


def _sanitize_log_instance_id(value: str) -> str:
    """将实例标识转换为可安全用于日志文件名的片段。"""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "").strip())
    return cleaned.strip("._-")[:80]


def _resolve_log_instance_id() -> str:
    """优先使用部署注入的实例标识，容器环境默认回退到 hostname。"""
    for env_name in ("LOG_INSTANCE_ID", "POD_NAME", "HOSTNAME"):
        instance_id = _sanitize_log_instance_id(os.getenv(env_name, ""))
        if instance_id:
            return instance_id

    instance_id = _sanitize_log_instance_id(socket.gethostname())
    return instance_id or f"pid-{os.getpid()}"

# 移除默认的 stderr 处理器
logger.remove()

# 日志目录（通过环境变量 LOG_DIR 配置，默认 /tmp/react-agent-logs）
log_dir = Path(os.getenv("LOG_DIR", "/tmp/react-agent-logs"))
log_dir.mkdir(parents=True, exist_ok=True)
log_instance_id = _resolve_log_instance_id()
log_process_id = os.getpid()

# 日志文件格式
log_file = log_dir / f"react-agent-{log_instance_id}-{{time:YYYY-MM-DD}}.log"

# 添加控制台输出（彩色，简洁格式）
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)

# 添加文件输出（详细格式，包含所有信息）
logger.add(
    log_file,
    format=(
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        f"instance={log_instance_id} pid={log_process_id} | "
        "{name}:{function}:{line} | {extra} - {message}"
    ),
    level="DEBUG",
    rotation="00:00",  # 每天轮转
    encoding="utf-8"
)

# 添加请求日志文件（专门记录请求/响应）
request_log_file = log_dir / f"requests-{log_instance_id}-{{time:YYYY-MM-DD}}.log"
logger.add(
    request_log_file,
    format=(
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
        f"instance={log_instance_id} pid={log_process_id} | "
        "{message}"
    ),
    level="INFO",
    rotation="00:00",
    encoding="utf-8"
)


def get_logger(name: str = "react-agent"):
    """获取命名日志器"""
    return logger.bind(name=name)


# 导出配置好的 logger
__all__ = ["logger", "get_logger", "log_dir", "log_instance_id"]
