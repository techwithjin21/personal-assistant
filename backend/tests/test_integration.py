"""集成测试:HTTP API → Agent 推理循环 → 工具 → SQLite 全链路。

不依赖真实 LLM:用一个"脚本化 FakeLLM"替换 OpenAI client,
按预排剧本返回 tool_calls / 文本,从而可以精确复现 task_spec.pdf
第九节示例场景的完整多轮对话,并验证:

- 示例场景五轮对话(添加 → 查询 → 修改 → 查询 → 删除)端到端状态正确
- 多步推理:LLM 先 query 再 delete,Agent 循环正确回喂工具结果
- 冲突确认流:检测冲突 → 用户确认 → force=true 写入
- 降级机制:LLM 超时 / 报错时接口仍返回 200 + 友好提示(注意事项 4)
- 多轮上下文:历史消息随请求传给 LLM(6.5)
- 安全网:LLM 一直要求调工具时,迭代上限兜底
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APITimeoutError

from app import main
from app.agent import ScheduleAgent
from app.config import AppConfig, StorageConfig
from app.storage import ScheduleStore


# ---------------------------------------------------------------------------
# 脚本化 FakeLLM:模拟 OpenAI client 的 chat.completions.create
# ---------------------------------------------------------------------------


def _tc(name: str, args: dict, call_id: str = "call_1"):
    """构造一个 tool_call 对象(结构与 openai SDK 返回一致)。"""
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=name, arguments=json.dumps(args, ensure_ascii=False)
        ),
    )


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        d = {"role": "assistant"}
        if self.content is not None:
            d["content"] = self.content
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name,
                              "arguments": c.function.arguments}}
                for c in self.tool_calls
            ]
        return d


class FakeCompletions:
    """按剧本逐次弹出响应;剧本元素可以是 FakeMessage 或 Exception。"""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []  # 记录每次请求,供断言(如:历史是否带入)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(choices=[SimpleNamespace(message=nxt)])


def make_agent(tmp_path, script) -> tuple[ScheduleAgent, FakeCompletions, ScheduleStore]:
    """装配一个接入 FakeLLM 的 Agent,并替换 main 模块的全局依赖。"""
    cfg = AppConfig()
    cfg.storage = StorageConfig(db_path=str(tmp_path / "it.db"))
    cfg.llm.api_key = "test-key"
    store = ScheduleStore(cfg.storage.db_path)
    agent = ScheduleAgent(cfg, store)
    completions = FakeCompletions(script)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    main.agent = agent
    main.store = store
    return agent, completions, store


@pytest.fixture()
def client():
    return TestClient(main.app)


def chat_with_confirm(client, message: str, session: str) -> dict:
    """发起对话;若返回了待确认卡片,模拟用户点「确认执行」并合并两段结果。

    返回的 dict 与单次 /api/chat 响应同构:reply 为确认后的最终回复,
    tool_trace 为挂起前 + 确认后的完整轨迹。
    """
    resp = client.post("/api/chat", json={"message": message, "session_id": session})
    assert resp.status_code == 200
    body = resp.json()
    if body.get("pending_action"):
        pending = body["pending_action"]
        resp2 = client.post("/api/chat/confirm", json={
            "action_id": pending["action_id"],
            "session_id": session,
            "approved": True,
        })
        assert resp2.status_code == 200
        body2 = resp2.json()
        return {
            "reply": body2["reply"],
            # 确认响应的 tool_trace 是同一 list 的延续,已包含挂起前的轨迹
            "tool_trace": body2["tool_trace"],
            "pending_action": body2.get("pending_action"),
        }
    return body


# ---------------------------------------------------------------------------
# 基础接口
# ---------------------------------------------------------------------------


class TestBasicEndpoints:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_list_schedules_empty(self, client, tmp_path):
        make_agent(tmp_path, [])
        resp = client.get("/api/schedules")
        assert resp.status_code == 200
        assert resp.json() == {"items": []}

    def test_chat_returns_session_id(self, client, tmp_path):
        make_agent(tmp_path, [FakeMessage(content="你好,我是日程助手。")])
        resp = client.post("/api/chat", json={"message": "你好"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["reply"] == "你好,我是日程助手。"
        assert body["session_id"]
        assert body["tool_trace"] == []

    def test_chat_empty_message_rejected(self, client, tmp_path):
        make_agent(tmp_path, [])
        resp = client.post("/api/chat", json={"message": ""})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 任务书第九节示例场景:五轮对话全链路
# ---------------------------------------------------------------------------


class TestSpecExampleScenario:
    """复现 task_spec.pdf 第九节示例场景(基准时间 2026-09-04):

    1. "明天下午3点我和老王在会议室A开会"     → 添加 2026-09-05 15:00
    2. "我明天还有什么安排"                   → 查询并复述
    3. "把和老王的会改到后天上午10点"          → 先查后改 2026-09-06 10:00
    4. "我后天有什么安排"                     → 查到修改后的时间
    5. "删掉后天那个会"                       → 先查后删

    LLM 的每一步决策由剧本模拟,测试验证的是:
    Agent 循环正确执行工具、数据库状态正确演进、历史在多轮间累积。
    """

    def test_full_five_turn_scenario(self, client, tmp_path):
        script = [
            # 轮1:add → 最终回复
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "与老王开会", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点",
                "location": "会议室A", "participants": "老王",
            })]),
            FakeMessage(content="已添加日程:2026-09-05 15:00,与老王在会议室A开会。"),
            # 轮2:query → 最终回复
            FakeMessage(tool_calls=[_tc("query_schedules", {
                "start": "2026-09-05", "end": "2026-09-05 23:59",
            })]),
            FakeMessage(content="您明天还有1个安排:15:00 与老王在会议室A开会。"),
            # 轮3:query → update → 最终回复(多步推理:先定位再修改)
            FakeMessage(tool_calls=[_tc("query_schedules", {"keyword": "老王"})]),
            FakeMessage(tool_calls=[_tc("update_schedule", {
                "id": "PLACEHOLDER",  # 剧本不知道真实 id,用占位符,测试里替换
                "start_time": "2026-09-06 10:00",
            })]),
            FakeMessage(content="已将'与老王开会'修改为 2026-09-06 10:00,地点仍为会议室A。"),
            # 轮4:query → 最终回复
            FakeMessage(tool_calls=[_tc("query_schedules", {
                "start": "2026-09-06", "end": "2026-09-06 23:59",
            })]),
            FakeMessage(content="您后天有1个安排:10:00 与老王在会议室A开会。"),
            # 轮5:query → delete → 最终回复
            FakeMessage(tool_calls=[_tc("query_schedules", {
                "start": "2026-09-06", "end": "2026-09-06 23:59",
            })]),
            FakeMessage(tool_calls=[_tc("delete_schedule", {"id": "PLACEHOLDER"})]),
            FakeMessage(content="已删除日程:2026-09-06 10:00 与老王在会议室A开会。"),
        ]
        _, completions, store = make_agent(tmp_path, script)
        session = "spec-scenario"

        def chat(message: str) -> dict:
            # 写操作会先挂起弹确认卡片,helper 自动模拟用户确认
            return chat_with_confirm(client, message, session)

        # 轮1:添加
        r1 = chat("明天下午3点我和老王在会议室A开会")
        assert "已添加" in r1["reply"]
        real_id = store.query()[0]["id"]

        # 把剧本里的占位 id 换成真实 id(等价于 LLM 从 query 结果中读到 id)
        for step in script:
            if isinstance(step, FakeMessage) and step.tool_calls:
                for call in step.tool_calls:
                    args = json.loads(call.function.arguments)
                    if args.get("id") == "PLACEHOLDER":
                        args["id"] = real_id
                        call.function.arguments = json.dumps(args, ensure_ascii=False)

        # 轮2:查询
        r2 = chat("我明天还有什么安排")
        assert "1个安排" in r2["reply"]
        assert r2["tool_trace"][0]["tool"] == "query_schedules"

        # 轮3:修改(先查后改,两步工具调用)
        r3 = chat("把和老王的会改到后天上午10点")
        tools = [t["tool"] for t in r3["tool_trace"]]
        assert tools == ["query_schedules", "update_schedule"]
        assert store.get(real_id)["start_time"] == "2026-09-06 10:00"
        assert store.get(real_id)["location"] == "会议室A"  # 未改字段保留

        # 轮4:查询修改后的结果
        r4 = chat("我后天有什么安排")
        assert "10:00" in r4["reply"]

        # 轮5:删除
        r5 = chat("删掉后天那个会")
        tools = [t["tool"] for t in r5["tool_trace"]]
        assert tools == ["query_schedules", "delete_schedule"]
        assert store.query() == []

        # 多轮上下文累积:5 轮对话 = 10 条历史
        assert len(store.get_history(session)) == 10
        # 验证历史确实带进了最后一次 LLM 请求
        last_messages = completions.requests[-1]["messages"]
        roles = [m["role"] for m in last_messages]
        assert roles[0] == "system"
        assert "user" in roles and "assistant" in roles


# ---------------------------------------------------------------------------
# 冲突确认流(对应 6.3)
# ---------------------------------------------------------------------------


class TestConflictFlow:
    def test_conflict_then_confirm(self, client, tmp_path):
        """用户:做A → 做B(同槽,被拒) → "仍然添加" → force=true 写入。"""
        script = [
            # 轮1:添加 A
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "做A", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点",
            })]),
            FakeMessage(content="已添加日程:2026-09-05 15:00 做A。"),
            # 轮2:添加 B,工具返回冲突,LLM 直接向用户说明
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "做B", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点",
            })]),
            FakeMessage(content="15:00 已有安排'做A'。要仍然添加、换时间还是取消?"),
            # 轮3:用户确认,LLM 以 force=true 重试
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "做B", "start_time": "2026-09-05 15:00", "force": True,
                "time_source": "明天下午3点",
            })]),
            FakeMessage(content="好的,已添加:2026-09-05 15:00 做B(与'做A'时间重叠)。"),
        ]
        _, _, store = make_agent(tmp_path, script)
        session = "conflict-flow"

        def chat(msg):
            return chat_with_confirm(client, msg, session)

        r1 = chat("明天下午3点我要做A")
        assert "已添加" in r1["reply"]

        r2 = chat("明天下午3点我要做B")
        # 工具拒绝了写入,trace 里有冲突详情;B 未入库
        assert "冲突" in r2["tool_trace"][0]["result"]
        assert [i["title"] for i in store.query()] == ["做A"]
        assert "仍然添加" in r2["reply"] or "换时间" in r2["reply"]

        r3 = chat("仍然添加")
        assert r3["tool_trace"][0]["args"].get("force") is True
        assert len(store.query()) == 2


# ---------------------------------------------------------------------------
# 写操作确认卡片(human-in-the-loop)
# ---------------------------------------------------------------------------


class TestConfirmCard:
    def test_write_tool_suspended_until_confirmed(self, client, tmp_path):
        """add 调用先挂起返回卡片;用户确认前数据库不写入、历史不落库。"""
        script = [
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "与老王开会", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点",
            })]),
            FakeMessage(content="已添加。"),
        ]
        _, _, store = make_agent(tmp_path, script)
        resp = client.post("/api/chat",
                           json={"message": "明天下午3点开会", "session_id": "card"})
        body = resp.json()
        assert body["reply"] == ""
        assert body["pending_action"]["tool"] == "add_schedule"
        assert body["pending_action"]["args"]["title"] == "与老王开会"
        assert body["pending_action"]["user_message"] == "明天下午3点开会"
        assert store.query() == []  # 未确认,未写入
        assert store.get_history("card") == []

        # 用户点「确认执行」→ 真正写入
        resp2 = client.post("/api/chat/confirm", json={
            "action_id": body["pending_action"]["action_id"],
            "session_id": "card", "approved": True,
        })
        assert resp2.status_code == 200
        assert "已添加" in resp2.json()["reply"]
        assert len(store.query()) == 1
        assert len(store.get_history("card")) == 2

    def test_cancel_keeps_store_untouched_and_feeds_back(self, client, tmp_path):
        """用户选「返回修改」:不执行写入,取消信息回喂 LLM,历史正常落库。"""
        script = [
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "做A", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点",
            })]),
            FakeMessage(content="好的,已取消,请重新告诉我你的安排。"),
        ]
        _, completions, store = make_agent(tmp_path, script)
        body = client.post("/api/chat",
                           json={"message": "明天下午3点做A", "session_id": "card2"}).json()
        action_id = body["pending_action"]["action_id"]
        resp = client.post("/api/chat/confirm",
                           json={"action_id": action_id, "session_id": "card2",
                                 "approved": False})
        body2 = resp.json()
        assert "取消" in body2["reply"]
        assert store.query() == []  # 未写入
        assert len(store.get_history("card2")) == 2
        # 取消信息作为 tool 消息回喂给了 LLM 的恢复请求
        resume = completions.requests[1]["messages"]
        tool_msg = [m for m in resume if m.get("role") == "tool"][0]
        assert "未执行" in tool_msg["content"]

    def test_stale_action_id_returns_friendly_reply(self, client, tmp_path):
        """不存在的 action_id:返回友好提示,不崩溃。"""
        make_agent(tmp_path, [])
        resp = client.post("/api/chat/confirm",
                           json={"action_id": "no-such-id", "approved": True})
        assert resp.status_code == 200
        assert "过期" in resp.json()["reply"]

    def test_new_message_expires_pending_card(self, client, tmp_path):
        """用户不理卡片直接发新消息,旧卡片过期,点击后不会执行写入。"""
        script = [
            FakeMessage(tool_calls=[_tc("delete_schedule", {"id": "x"})]),
            FakeMessage(content="好的。"),
        ]
        _, _, store = make_agent(tmp_path, script)
        body = client.post("/api/chat",
                           json={"message": "删掉那个会", "session_id": "card3"}).json()
        assert body["pending_action"]["tool"] == "delete_schedule"
        # 用户无视卡片,直接又发了一条消息
        client.post("/api/chat", json={"message": "算了", "session_id": "card3"})
        # 此时再点旧卡片 → 已过期,不执行
        resp = client.post("/api/chat/confirm", json={
            "action_id": body["pending_action"]["action_id"],
            "session_id": "card3", "approved": True,
        })
        assert "过期" in resp.json()["reply"]

    def test_force_write_skips_card(self, client, tmp_path):
        """force=true 的 add(用户已在对话中确认过冲突)不弹卡片直接执行。"""
        script = [
            FakeMessage(tool_calls=[_tc("add_schedule", {
                "title": "做B", "start_time": "2026-09-05 15:00",
                "time_source": "明天下午3点", "force": True,
            })]),
            FakeMessage(content="已添加。"),
        ]
        _, _, store = make_agent(tmp_path, script)
        body = client.post("/api/chat",
                           json={"message": "仍然添加", "session_id": "card4"}).json()
        assert body["pending_action"] is None
        assert "已添加" in body["reply"]
        assert len(store.query()) == 1


# ---------------------------------------------------------------------------
# 降级机制(对应注意事项 4:LLM 调用失败或超时)
# ---------------------------------------------------------------------------


class TestDegradation:
    def test_llm_timeout_returns_friendly_message(self, client, tmp_path):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        make_agent(tmp_path, [APITimeoutError(request=request)])
        resp = client.post("/api/chat", json={"message": "明天有什么安排"})
        assert resp.status_code == 200  # 不崩溃
        assert "超时" in resp.json()["reply"] or "连接" in resp.json()["reply"]

    def test_llm_connection_error_returns_friendly_message(self, client, tmp_path):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        make_agent(tmp_path, [APIConnectionError(request=request)])
        resp = client.post("/api/chat", json={"message": "你好"})
        assert resp.status_code == 200
        assert "抱歉" in resp.json()["reply"]

    def test_tool_error_fed_back_to_llm(self, client, tmp_path):
        """工具执行出错以文本回喂,LLM 决定如何向用户解释。"""
        script = [
            FakeMessage(tool_calls=[_tc("add_schedule", {"title": "缺时间"})]),
            FakeMessage(content="抱歉,我还需要知道具体时间才能添加。"),
        ]
        _, completions, _ = make_agent(tmp_path, script)
        # 写操作先挂起;用户确认执行后工具报错(缺开始时间)
        resp = client.post("/api/chat", json={"message": "帮我加个日程"})
        body = resp.json()
        assert body["pending_action"]["tool"] == "add_schedule"
        resp2 = client.post("/api/chat/confirm", json={
            "action_id": body["pending_action"]["action_id"], "approved": True,
        })
        body2 = resp2.json()
        assert "没有提供日程的开始时间，请向用户询问确认。" in body2["tool_trace"][0]["result"]
        # 错误结果确实作为 tool 消息回喂给了 LLM 的恢复请求
        second_request = completions.requests[1]["messages"]
        tool_msgs = [m for m in second_request if m.get("role") == "tool"]
        assert tool_msgs and "没有提供日程的开始时间，请向用户询问确认。" in tool_msgs[0]["content"]


# ---------------------------------------------------------------------------
# 安全网与其他 API 行为
# ---------------------------------------------------------------------------


class TestSafeguards:
    def test_max_iterations_guard(self, client, tmp_path):
        """LLM 一直要求调工具时,迭代上限兜底,不会死循环。"""
        script = [FakeMessage(tool_calls=[_tc("query_schedules", {})])] * 20
        _, _, _ = make_agent(tmp_path, script)
        resp = client.post("/api/chat", json={"message": "查一下"})
        assert resp.status_code == 200
        assert "中止" in resp.json()["reply"] or "步骤过多" in resp.json()["reply"]

    def test_system_prompt_carries_current_time(self, client, tmp_path):
        from datetime import datetime
        _, completions, _ = make_agent(tmp_path, [FakeMessage(content="好")])
        client.post("/api/chat", json={"message": "现在几点"})
        system = completions.requests[0]["messages"][0]
        assert system["role"] == "system"
        today = datetime.now().strftime("%Y-%m-%d")
        assert today in system["content"]

    def test_clear_history(self, client, tmp_path):
        _, _, store = make_agent(tmp_path, [FakeMessage(content="已添加")])
        client.post("/api/chat",
                    json={"message": "你好", "session_id": "s-clear"})
        assert len(store.get_history("s-clear")) == 2
        resp = client.delete("/api/history/s-clear")
        assert resp.status_code == 200
        assert store.get_history("s-clear") == []
