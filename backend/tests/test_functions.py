"""函数功能测试(单元测试)。

对应 task_spec.pdf 的验证点:
- 2.1 添加日程:字段完整入库(标题/时间/地点/参与人)
- 2.2 查询日程:关键词模糊匹配、时间段过滤、按开始时间排序
- 2.3 删除日程:按 id 删除,返回被删内容
- 2.4 修改日程:部分字段更新,未传字段保持原值
- 6.3 冲突处理:add_schedule 默认拒绝重叠写入,force=true 才放行
- 6.5 交互模式:对话历史按 session 隔离、可清空
- 5.2 配置规范:endpoint 归一化、环境变量覆盖

全部不依赖 LLM,直接测存储层 / 工具分发层 / 配置层。
"""

from __future__ import annotations

import os
from datetime import datetime

import pytest

from app.agent import build_system_prompt
from app.config import LLMConfig, load_config


# ---------------------------------------------------------------------------
# 存储层:ScheduleStore
# ---------------------------------------------------------------------------


class TestStorageAdd:
    """对应 2.1 添加日程。"""

    def test_add_with_all_fields(self, store):
        item = store.add(
            title="与老王开会",
            start_time="2026-09-05 15:00",
            end_time="2026-09-05 16:00",
            location="会议室A",
            participants="老王",
            note="带上季度报表",
        )
        assert item["id"]
        assert item["title"] == "与老王开会"
        assert item["start_time"] == "2026-09-05 15:00"
        assert item["location"] == "会议室A"
        assert item["participants"] == "老王"
        # 落库后可按 id 取回
        assert store.get(item["id"])["note"] == "带上季度报表"

    def test_add_minimal_fields(self, store):
        """用户只说时间+事项时,可选字段允许为空(不编造)。"""
        item = store.add(title="写周报", start_time="2026-09-06 10:00")
        assert item["end_time"] is None
        assert item["location"] is None
        assert item["participants"] is None

    def test_add_generates_unique_ids(self, store):
        a = store.add(title="A", start_time="2026-09-05 09:00")
        b = store.add(title="B", start_time="2026-09-05 09:00")
        assert a["id"] != b["id"]


class TestStorageQuery:
    """对应 2.2 查询日程。"""

    @pytest.fixture()
    def seeded(self, store):
        store.add(title="与老王开会", start_time="2026-09-05 15:00",
                  location="会议室A", participants="老王")
        store.add(title="与小李吃晚饭", start_time="2026-09-05 19:00",
                  participants="小李")
        store.add(title="写周报", start_time="2026-09-06 10:00")
        return store

    def test_query_all_ordered_by_start_time(self, seeded):
        items = seeded.query()
        assert [i["title"] for i in items] == ["与老王开会", "与小李吃晚饭", "写周报"]

    def test_query_by_keyword_matches_title(self, seeded):
        items = seeded.query(keyword="老王")
        assert len(items) == 1
        assert items[0]["title"] == "与老王开会"

    def test_query_by_keyword_matches_participants(self, seeded):
        """“我和谁有约”类查询:参与人字段也要被关键词覆盖。"""
        items = seeded.query(keyword="小李")
        assert [i["title"] for i in items] == ["与小李吃晚饭"]

    def test_query_by_keyword_matches_location(self, seeded):
        items = seeded.query(keyword="会议室A")
        assert len(items) == 1

    def test_query_by_time_range(self, seeded):
        """“我今天有什么安排”:限定单日时间段。"""
        items = seeded.query(start="2026-09-05", end="2026-09-05 23:59")
        assert len(items) == 2
        items = seeded.query(start="2026-09-06", end="2026-09-06 23:59")
        assert [i["title"] for i in items] == ["写周报"]

    def test_query_no_match_returns_empty(self, seeded):
        assert seeded.query(keyword="不存在的人") == []


class TestStorageUpdateDelete:
    """对应 2.4 修改日程 / 2.3 删除日程。"""

    def test_update_partial_fields_keep_others(self, store):
        """“把和老王吃饭的地点改成海底捞”:只改地点,时间等保持不变。"""
        item = store.add(title="与老王吃饭", start_time="2026-09-05 19:00",
                         participants="老王")
        updated = store.update(item["id"], location="海底捞")
        assert updated["location"] == "海底捞"
        assert updated["start_time"] == "2026-09-05 19:00"
        assert updated["title"] == "与老王吃饭"

    def test_update_time(self, store):
        """“把周报的时间从上午10点挪到下午2点”。"""
        item = store.add(title="写周报", start_time="2026-09-06 10:00")
        updated = store.update(item["id"], start_time="2026-09-06 14:00")
        assert updated["start_time"] == "2026-09-06 14:00"

    def test_update_nonexistent_returns_none(self, store):
        assert store.update("no-such-id", title="x") is None

    def test_delete_returns_deleted_item(self, store):
        item = store.add(title="与老王开会", start_time="2026-09-05 15:00")
        deleted = store.delete(item["id"])
        assert deleted["title"] == "与老王开会"
        assert store.get(item["id"]) is None

    def test_delete_nonexistent_returns_none(self, store):
        assert store.delete("no-such-id") is None


class TestFindOverlapping:
    """对应 6.3 冲突处理:重叠检测是确定性代码逻辑。

    重叠判定采用闭区间语义:两个时间段只要有任一共同时间点即视为重叠
    (一条的结束时刻 = 另一条的开始时刻,也算重叠,宁多报不漏报,
    是否接受冲突由 LLM + 用户决策,见 tools.py)。
    """

    def test_exact_same_slot_overlaps(self, store):
        """任务书 6.3 的原场景:A、B 占据完全相同的时间槽。"""
        store.add(title="做A", start_time="2026-09-05 15:00")
        overlaps = store.find_overlapping("2026-09-05 15:00", None)
        assert len(overlaps) == 1
        assert overlaps[0]["title"] == "做A"

    def test_point_inside_interval_overlaps(self, store):
        store.add(title="做C", start_time="2026-09-05 19:00",
                  end_time="2026-09-05 20:00")
        overlaps = store.find_overlapping("2026-09-05 19:30", None)
        assert len(overlaps) == 1

    def test_interval_encloses_point_overlaps(self, store):
        store.add(title="做A", start_time="2026-09-05 15:00")
        overlaps = store.find_overlapping("2026-09-05 14:00", "2026-09-05 16:00")
        assert len(overlaps) == 1

    def test_touching_boundary_counts_as_overlap(self, store):
        """结束时刻与开始时刻相接视为重叠(闭区间语义)。"""
        store.add(title="做A", start_time="2026-09-05 15:00",
                  end_time="2026-09-05 16:00")
        overlaps = store.find_overlapping("2026-09-05 16:00", None)
        assert len(overlaps) == 1

    def test_disjoint_no_overlap(self, store):
        store.add(title="做A", start_time="2026-09-05 15:00")
        assert store.find_overlapping("2026-09-05 19:00", None) == []

    def test_empty_db_no_overlap(self, store):
        assert store.find_overlapping("2026-09-05 15:00", None) == []


class TestHistory:
    """对应 6.5 交互模式:多轮对话状态管理。"""

    def test_history_roundtrip_in_order(self, store):
        store.append_message("s1", "user", "明天下午3点开会")
        store.append_message("s1", "assistant", "已添加")
        store.append_message("s1", "user", "我明天有什么安排")
        history = store.get_history("s1")
        assert [m["role"] for m in history] == ["user", "assistant", "user"]
        assert history[0]["content"] == "明天下午3点开会"

    def test_history_isolated_by_session(self, store):
        store.append_message("s1", "user", "会话一的消息")
        store.append_message("s2", "user", "会话二的消息")
        assert len(store.get_history("s1")) == 1
        assert store.get_history("s1")[0]["content"] == "会话一的消息"

    def test_history_limit_keeps_latest(self, store):
        for i in range(25):
            store.append_message("s1", "user", f"消息{i}")
        history = store.get_history("s1", limit=20)
        assert len(history) == 20
        assert history[-1]["content"] == "消息24"  # 保留最近的

    def test_clear_history(self, store):
        store.append_message("s1", "user", "消息")
        store.clear_history("s1")
        assert store.get_history("s1") == []


# ---------------------------------------------------------------------------
# 工具分发层:make_dispatcher(LLM 通过 Function Calling 触达的那一层)
# ---------------------------------------------------------------------------


class TestToolAdd:
    def test_add_success_returns_natural_text(self, dispatch):
        """对应 4.2:工具结果要携带关键信息,供 LLM 组织自然语言回复。"""
        result = dispatch("add_schedule", {
            "title": "与老王开会",
            "start_time": "2026-09-05 15:00",
            "time_source": "明天下午3点",
            "location": "会议室A",
            "participants": "老王",
        })
        assert "添加成功" in result
        assert "2026-09-05 15:00" in result
        assert "会议室A" in result
        assert "id=" in result  # 必须带 id,后续修改/删除靠它定位

    def test_add_conflict_rejected_without_force(self, store, dispatch):
        """对应 6.3:未确认冲突时拒绝写入,并返回冲突详情。"""
        dispatch("add_schedule", {"title": "做A", "start_time": "2026-09-05 15:00",
                                  "time_source": "9月5日下午3点"})
        result = dispatch("add_schedule", {"title": "做B", "start_time": "2026-09-05 15:00",
                                           "time_source": "9月5日下午3点"})
        assert "冲突" in result
        assert "做A" in result
        assert "force=true" in result  # 明确告知 LLM 确认后的重试方式
        # 未写入第二条
        assert [i["title"] for i in store.query()] == ["做A"]

    def test_add_conflict_allowed_with_force(self, store, dispatch):
        """用户确认后 force=true,允许重叠写入。"""
        dispatch("add_schedule", {"title": "做A", "start_time": "2026-09-05 15:00",
                                  "time_source": "9月5日下午3点"})
        result = dispatch("add_schedule", {
            "title": "做B", "start_time": "2026-09-05 15:00", "force": True,
            "time_source": "9月5日下午3点",
        })
        assert "添加成功" in result
        assert len(store.query()) == 2

    def test_add_no_conflict_writes_directly(self, store, dispatch):
        dispatch("add_schedule", {"title": "做A", "start_time": "2026-09-05 15:00",
                                  "time_source": "9月5日下午3点"})
        result = dispatch("add_schedule", {"title": "做C", "start_time": "2026-09-05 19:00",
                                           "time_source": "9月5日晚上7点"})
        assert "添加成功" in result

    def test_add_missing_required_arg_returns_error_not_crash(self, dispatch):
        """工具执行失败不中断对话,以文本回喂给 LLM(对应注意事项 4)。"""
        result = dispatch("add_schedule", {"title": "只有标题"})
        assert "没有提供日程的开始时间，请向用户询问确认。" in result

    def test_add_missing_time_source_rejects_fabricated_time(self, dispatch):
        """防编造时间:start_time 有值但没有用户原话引用时,拒绝执行让 LLM 追问。"""
        result = dispatch("add_schedule", {"title": "开会", "start_time": "2026-09-05 15:00"})
        assert "time_source" in result
        assert "不要编造" in result

    def test_add_invalid_time_format_returns_guidance(self, dispatch):
        """时间格式不规范(存储层靠字符串比较判重叠)时,拒绝执行并提示换算。"""
        result = dispatch("add_schedule", {
            "title": "开会", "start_time": "明天下午3点", "time_source": "明天下午3点",
        })
        assert "时间格式不正确" in result


class TestToolQuery:
    def test_query_empty_db(self, dispatch):
        result = dispatch("query_schedules", {})
        assert "没有找到" in result

    def test_query_returns_candidates_with_ids(self, dispatch):
        dispatch("add_schedule", {"title": "与老王开会", "start_time": "2026-09-05 15:00",
                                  "time_source": "明天下午3点"})
        result = dispatch("query_schedules", {"keyword": "老王"})
        assert "共找到 1 条" in result
        assert "id=" in result


class TestToolUpdateDelete:
    def test_update_success(self, dispatch, store):
        item = store.add(title="与老王开会", start_time="2026-09-05 15:00",
                         location="会议室A")
        result = dispatch("update_schedule", {
            "id": item["id"], "start_time": "2026-09-06 10:00",
        })
        assert "更新成功" in result
        assert "2026-09-06 10:00" in result
        assert "会议室A" in result  # 未修改的字段保留

    def test_update_nonexistent_id(self, dispatch):
        result = dispatch("update_schedule", {"id": "no-such-id", "title": "x"})
        assert "更新失败" in result
        assert "no-such-id" in result

    def test_delete_success(self, dispatch, store):
        item = store.add(title="与老王开会", start_time="2026-09-05 15:00")
        result = dispatch("delete_schedule", {"id": item["id"]})
        assert "删除成功" in result
        assert "与老王开会" in result
        assert store.query() == []

    def test_delete_nonexistent_id(self, dispatch):
        result = dispatch("delete_schedule", {"id": "no-such-id"})
        assert "删除失败" in result

    def test_unknown_tool(self, dispatch):
        result = dispatch("hack_system", {})
        assert "未知工具" in result


# ---------------------------------------------------------------------------
# System Prompt 与配置层
# ---------------------------------------------------------------------------


class TestSystemPrompt:
    """对应 6.1:System Prompt 要把当前时间注入给 LLM 做相对时间换算。"""

    def test_contains_current_time_and_weekday(self):
        prompt = build_system_prompt(datetime(2026, 9, 4, 10, 30))  # 周五
        assert "2026-09-04 10:30" in prompt
        assert "周五" in prompt

    def test_contains_core_behavior_rules(self):
        prompt = build_system_prompt(datetime(2026, 9, 4, 10, 30))
        # 先查后改、主动消歧、冲突确认——任务书点名的三类 Agentic 行为
        assert "query_schedules" in prompt
        assert "消歧" in prompt
        assert "force=true" in prompt


class TestConfig:
    """对应 5.2:配置规范。"""

    def test_base_url_strips_chat_completions_suffix(self):
        cfg = LLMConfig(endpoint="https://api.openai.com/v1/chat/completions")
        assert cfg.base_url == "https://api.openai.com/v1"

    def test_base_url_strips_trailing_slash(self):
        cfg = LLMConfig(endpoint="http://localhost:11434/v1/")
        assert cfg.base_url == "http://localhost:11434/v1"

    def test_load_config_from_yaml(self, tmp_path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            "llm:\n  provider: openai\n  model: gpt-4o-mini\n"
            "  api_key: sk-test\n",
            encoding="utf-8",
        )
        cfg = load_config(str(cfg_file))
        assert cfg.llm.provider == "openai"
        assert cfg.llm.model == "gpt-4o-mini"
        assert cfg.llm.api_key == "sk-test"
        assert cfg.llm.base_url == "https://api.openai.com/v1"

    def test_env_overrides_yaml(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("llm:\n  model: gpt-4o-mini\n  api_key: sk-yaml\n",
                            encoding="utf-8")
        monkeypatch.setenv("LLM_API_KEY", "sk-env")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")
        cfg = load_config(str(cfg_file))
        assert cfg.llm.api_key == "sk-env"
        assert cfg.llm.model == "gpt-4o"

    def test_missing_api_key_gets_placeholder(self, tmp_path, monkeypatch):
        """未配 key 也要能启动服务,鉴权失败由 agent 降级处理。"""
        for var in ("LLM_API_KEY", "LLM_PROVIDER", "LLM_ENDPOINT", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        cfg = load_config(str(tmp_path / "not-exist.yaml"))
        assert cfg.llm.api_key  # 非空占位符,OpenAI SDK 要求

    def test_provider_default_endpoint(self, tmp_path, monkeypatch):
        for var in ("LLM_API_KEY", "LLM_PROVIDER", "LLM_ENDPOINT", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("llm:\n  provider: ollama\n", encoding="utf-8")
        cfg = load_config(str(cfg_file))
        assert cfg.llm.endpoint == "http://localhost:11434/v1"
