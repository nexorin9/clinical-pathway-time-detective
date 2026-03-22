"""
配置管理模块
支持从环境变量和 .env 文件加载配置
"""

import os
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


# ============================================================================
# 自定义异常类
# ============================================================================


class ClinicalPathwayError(Exception):
    """临床路径时间侦探基础异常类"""

    def __init__(self, message: str, details: Optional[str] = None):
        self.message = message
        self.details = details
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.details:
            return f"{self.message}: {self.details}"
        return self.message


class DataLoadError(ClinicalPathwayError):
    """数据加载异常"""

    pass


class PathwayError(ClinicalPathwayError):
    """临床路径解析/加载异常"""

    pass


class LLMError(ClinicalPathwayError):
    """LLM 调用异常"""

    pass


class ConformanceError(ClinicalPathwayError):
    """合规性检查异常"""

    pass


class ReportError(ClinicalPathwayError):
    """报告生成异常"""

    pass


def _load_dotenv() -> None:
    """加载 .env 文件到环境变量"""
    # 查找项目根目录的 .env 文件
    current = Path(__file__).resolve().parent
    project_root = current.parent

    env_file = project_root / ".env"
    if env_file.exists():
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        key = key.strip()
                        value = value.strip()
                        # 只设置未存在的环境变量
                        if key and value and os.environ.get(key) is None:
                            os.environ[key] = value
        except Exception:
            pass  # 忽略 .env 读取错误


# 尝试加载 .env 文件
_load_dotenv()


@dataclass
class LLMConfig:
    """LLM 配置"""
    provider: str = "mock"  # anthropic/openai/mock
    model: str = "claude-sonnet-4-20250514"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 500


@dataclass
class LogConfig:
    """日志配置"""
    level: str = "INFO"  # DEBUG/INFO/WARNING/ERROR
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class Config:
    """全局配置"""
    llm: LLMConfig = None  # type: ignore
    log: LogConfig = None  # type: ignore

    def __post_init__(self) -> None:
        if self.llm is None:
            self.llm = LLMConfig()
        if self.log is None:
            self.log = LogConfig()


# 全局配置实例
_config: Optional[Config] = None


def get_config() -> Config:
    """获取全局配置实例（单例模式）"""
    global _config
    if _config is None:
        _config = _load_config()
    return _config


def _load_config() -> Config:
    """加载配置"""
    # LLM 配置
    llm_provider = os.environ.get("DEFAULT_LLM_PROVIDER", "mock")
    llm_model = os.environ.get("DEFAULT_LLM_MODEL", "claude-sonnet-4-20250514")
    llm_api_key = (
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    llm_api_base = os.environ.get("LLM_API_BASE")
    llm_temperature = float(os.environ.get("LLM_TEMPERATURE", "0.7"))
    llm_max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "500"))

    llm_config = LLMConfig(
        provider=llm_provider,
        model=llm_model,
        api_key=llm_api_key,
        api_base=llm_api_base,
        temperature=llm_temperature,
        max_tokens=llm_max_tokens,
    )

    # 日志配置
    log_level = os.environ.get("LOG_LEVEL", "INFO")
    log_config = LogConfig(level=log_level)

    return Config(llm=llm_config, log=log_config)


def setup_logging(
    level: Optional[str] = None,
    log_to_file: bool = True,
) -> logging.Logger:
    """
    配置日志记录

    Args:
        level: 日志级别（可选，默认从配置读取）
        log_to_file: 是否写入日志文件

    Returns:
        配置好的 logger
    """
    config = get_config()
    log_level = level or config.log.level

    # 转换字符串级别为 logging 常量
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    # 获取项目根目录
    current = Path(__file__).resolve().parent
    project_root = current.parent
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 日志文件路径
    log_file = logs_dir / "clinical_pathway.log"

    # 配置根 logger
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_to_file:
        # 文件处理器 - 写入所有级别日志
        file_handler = logging.FileHandler(
            log_file,
            mode="a",
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # 文件记录所有级别
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )

    logger = logging.getLogger("clinical_pathway")
    logger.setLevel(numeric_level)

    return logger


def reload_config() -> Config:
    """重新加载配置"""
    global _config
    _config = _load_config()
    return _config
