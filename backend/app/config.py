"""配置加载模块。

设计决策:LLM 连接信息集中在一个 YAML 配置文件(见 config.example.yaml),
包含 endpoint / model / api_key 三个必备字段(题目要求),并支持
环境变量覆盖 api_key,避免把密钥写进 Git 仓库。

三种 provider(openai / ollama / llamacpp)统一走 OpenAI 兼容协议,
因此配置层只暴露统一的 base_url,业务代码无需感知 provider 差异。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# 不同 provider 的默认端点,用户在配置文件里只填 provider 也能跑
PROVIDER_DEFAULT_ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "llamacpp": "http://localhost:8080/v1",
}


@dataclass
class LLMConfig:
    provider: str = "openai"
    endpoint: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout: int = 60

    @property
    def base_url(self) -> str:
        """归一化端点:去掉末尾斜杠与 /chat/completions 后缀。

        用户在配置文件里填带不带后缀都行,统一交给 openai SDK 的 base_url。
        """
        url = self.endpoint.rstrip("/")
        if url.endswith("/chat/completions"):
            url = url[: -len("/chat/completions")]
        return url


@dataclass
class AgentConfig:
    max_iterations: int = 8
    history_limit: int = 20


@dataclass
class StorageConfig:
    db_path: str = "./data/schedule.db"


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def load_config(config_path: str | None = None) -> AppConfig:
    """加载配置文件。路径优先级:参数 > 环境变量 > ./config.yaml。"""
    path = Path(
        config_path
        or os.environ.get("SCHEDULE_AGENT_CONFIG", "./config.yaml")
    )
    raw: dict = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    llm_raw = raw.get("llm", {})
    # 环境变量优先于配置文件:容器部署时用 env 注入,避免把密钥打进镜像
    provider = os.environ.get("LLM_PROVIDER") or llm_raw.get("provider", "openai")
    endpoint = (
        os.environ.get("LLM_ENDPOINT")
        or llm_raw.get("endpoint")
        or PROVIDER_DEFAULT_ENDPOINTS.get(provider, PROVIDER_DEFAULT_ENDPOINTS["openai"])
    )
    api_key = os.environ.get("LLM_API_KEY") or llm_raw.get("api_key", "")
    # ollama / llamacpp 本地服务通常不校验 key;openai 未配 key 时也填占位符,
    # 让服务能启动——真正的鉴权失败会在请求阶段被 agent 的降级处理捕获并提示用户
    if not api_key:
        api_key = f"{provider}-placeholder"
    model = os.environ.get("LLM_MODEL") or llm_raw.get("model", "gpt-4o-mini")

    cfg = AppConfig(
        llm=LLMConfig(
            provider=provider,
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            temperature=float(llm_raw.get("temperature", 0.3)),
            max_tokens=int(llm_raw.get("max_tokens", 2048)),
            timeout=int(llm_raw.get("timeout", 60)),
        ),
        agent=AgentConfig(
            max_iterations=int(raw.get("agent", {}).get("max_iterations", 8)),
            history_limit=int(raw.get("agent", {}).get("history_limit", 20)),
        ),
        storage=StorageConfig(
            db_path=raw.get("storage", {}).get("db_path", "./data/schedule.db")
        ),
        server=ServerConfig(
            host=raw.get("server", {}).get("host", "0.0.0.0"),
            port=int(raw.get("server", {}).get("port", 8000)),
        ),
    )
    return cfg
