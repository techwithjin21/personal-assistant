"""pytest 共享 fixtures。"""

from __future__ import annotations

import pytest

from app.config import AppConfig, StorageConfig
from app.storage import ScheduleStore
from app.tools import make_dispatcher


@pytest.fixture()
def store(tmp_path) -> ScheduleStore:
    """每个测试用例一个独立的临时 SQLite 库,互不影响。"""
    return ScheduleStore(str(tmp_path / "test.db"))


@pytest.fixture()
def dispatch(store):
    """工具分发函数(与线上 agent.py 用的是同一套 make_dispatcher)。"""
    return make_dispatcher(store)


@pytest.fixture()
def config(tmp_path) -> AppConfig:
    """指向临时数据库的配置,避免测试污染真实数据。"""
    cfg = AppConfig()
    cfg.storage = StorageConfig(db_path=str(tmp_path / "test.db"))
    cfg.llm.api_key = "test-key"
    return cfg
