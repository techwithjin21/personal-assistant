"""Agent 核心:LLM 推理循环。

========== 设计决策(与 DESIGN.md 对应) ==========

1. LLM 是推理引擎,不是分类器。
   系统不做"意图分类 → 实体抽取 → 规则执行"的流水线,而是把工具
   (Function Calling)交给 LLM,由它自主决定:
   - 这一轮该做什么(直接回答 / 查日程 / 添加 / 修改 / 删除);
   - 修改、删除前如何定位目标(先 query 拿候选,再自行判断选哪条 id);
   - 信息不足时直接向用户追问(依靠对话历史,而不是硬编码状态机)。

2. 目标匹配策略:候选集 + LLM 推理。
   存储层只做时间段/关键词粗过滤;把候选日程列表(带 id)交回给 LLM,
   由它结合用户表述语义判断"指的是哪一条",再调用 update/delete。
   这比 embedding 简单可控、可解释,也演示了 LLM 的多步推理。
   匹配不唯一时主动反问。

3. 循环式 Agent(ReAct 风格):
   LLM 请求 → 若返回 tool_calls 则执行并把结果回喂 → 再次请求,
   直到 LLM 给出最终自然语言回复或达到迭代上限。

4. 降级策略:LLM 调用失败/超时时不崩溃,返回友好错误提示,
   让前端能继续对话;工具执行失败也以文本形式回喂给 LLM,
   由它决定重试还是向用户解释。
"""

from __future__ import annotations

import json
from datetime import datetime

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .config import AppConfig
from .storage import ScheduleStore
from .tools import TOOL_SCHEMAS, make_dispatcher

WEEKDAYS_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# 需要做 time_source 回溯校验的工具:传了 start_time 就必须能对上用户原话
TIME_SOURCE_TOOLS = {"add_schedule", "update_schedule"}


def build_system_prompt(now: datetime) -> str:
    """System Prompt:把"当前时间"和 Agent 的行为准则注入给 LLM。

    中文相对时间("明天下午3点""下周五")的解析不做代码实现,
    而是把当前时间告诉 LLM、由它换算成绝对时间——这正是
    "LLM 作为推理引擎"的体现之一。
    """
    date_str = now.strftime("%Y-%m-%d %H:%M")
    weekday = WEEKDAYS_CN[now.weekday()]
    return f"""你是一个日程管理 Agent,通过调用工具帮用户管理日程。

【当前时间】{date_str}({weekday})。用户说"明天""下周"等相对时间时,你必须基于当前时间换算成绝对日期再调用工具。

【行为准则】
1. 添加日程前:开始时间必须来自用户原话,并把表达时间的原文片段原样填入 `time_source` 字段。如果用户没给开始时间,禁止编造或"建议"一个时间,一定要先用自然语言向用户追问;如果没有结束时间,可以不填 `end_time`;没给地点、参与人就留空,不要编造。修改日程时间同理:调用 `update_schedule` 修改 `start_time` 时,必须同时提供用户原话中新时间的 `time_source` 片段。
2. 修改或删除日程前:必须先调用 `query_schedules` 找到目标,再根据语义判断用户指的是哪一条,最后才调用 `update_schedule` / `delete_schedule`。禁止凭空编造日程 id。
3. 信息不足时(比如没有具体时间信息、不确定哪条记录最符合):不要瞎猜,直接用自然语言向用户追问缺失的信息。可以参考以下的例子：
   3.1 用户输入“记录一下明天下午和老王的聚餐”，其中没有具体时间信息，要询问用户明天下午和老王的聚餐是几点钟；
   3.2 用户输入“取消明天的会议”，其中没有提到明天几点的会议或者和谁的会议，所以要先查询明天所有的会议安排然后再向用户确认。
4. 主动消歧:修改或删除时如果查询结果有多条候选,而用户的表述无法唯一确定是哪一条,就把候选列成编号列表问用户选哪一条,禁止擅自替用户决定;用户回复编号或描述后再执行操作。
5. 冲突处理:添加日程时如果工具返回"检测到时间冲突",必须把冲突详情告诉用户并询问怎么办(仍然添加 / 换时间 / 取消)。只有用户明确表示仍然要添加,才允许再次调用 `add_schedule` 并传 force=true;在此之前禁止强行写入。如果用户想换时间,可以结合现有日程主动建议一个空闲时段。
6. 回复用简洁自然的中文。操作成功后,复述关键信息(时间、事项、地点)让用户确认系统做对了。
7. 你只负责日程管理。用户闲聊可以简短回应,但不要执行与日程无关的操作。
8. 如果工具返回了错误,先尝试理解原因并自行纠正重试一次;仍失败则如实告知用户。"""

class ScheduleAgent:
    def __init__(self, config: AppConfig, store: ScheduleStore):
        self.config = config
        self.store = store
        self.dispatch_tool = make_dispatcher(store)
        self.client = OpenAI(
            base_url=config.llm.base_url,
            api_key=config.llm.api_key,
            timeout=config.llm.timeout,
        )


    def chat(self, session_id: str, user_message: str) -> dict:
        """处理一轮用户输入,返回 {"reply": str, "tool_trace": [...]}。"""
        now = datetime.now()
        messages: list[dict] = [
            {"role": "system", "content": build_system_prompt(now)}
        ]
        # 多轮上下文:历史消息原样带入,LLM 自己利用上下文做指代消解
        messages.extend(self.store.get_history(session_id, self.config.agent.history_limit))
        messages.append({"role": "user", "content": user_message})

        tool_trace: list[dict] = []
        reply = ""
        for _ in range(self.config.agent.max_iterations):
            try:
                # ollama 的思考型模型(如 qwen3.5)默认开启思考;Agent 多轮工具循环
                # 不需要思考轨迹,reasoning_effort="none" 可直接关闭,降低延迟
                extra_kwargs: dict = {}
                if self.config.llm.provider == "ollama":
                    extra_kwargs["extra_body"] = {"reasoning_effort": "none"}
                resp = self.client.chat.completions.create(
                    model=self.config.llm.model,
                    messages=messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=self.config.llm.temperature,
                    max_tokens=self.config.llm.max_tokens,
                    **extra_kwargs,
                )
            except (APITimeoutError, APIConnectionError) as exc:
                reply = (
                    "抱歉,大模型服务暂时连接不上或响应超时,请稍后再试。"
                    f"(详情:{type(exc).__name__})"
                )
                break
            except APIStatusError as exc:
                reply = (
                    f"抱歉,大模型服务返回错误(HTTP {exc.status_code})。"
                    "请检查 LLM 配置:本地运行看 config.yaml,"
                    "Docker 运行检查环境变量 LLM_PROVIDER / LLM_ENDPOINT / LLM_MODEL / LLM_API_KEY。"
                )
                break

            msg = resp.choices[0].message
            # 把 assistant 消息(含 tool_calls)加入上下文,维持循环语义
            messages.append(msg.model_dump(exclude_none=True))

            if msg.tool_calls:
                for call in msg.tool_calls:
                    name = call.function.name
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = self.dispatch_tool(name, args)
                    tool_trace.append({"tool": name, "args": args, "result": result})
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": result}
                    )
                continue  # 工具执行完,回到 LLM 继续推理

            reply = msg.content or ""
            break
        else:
            # 达到迭代上限仍未给出最终回复
            reply = reply or "抱歉,这次请求的处理步骤过多,我已中止。请换个说法再试一次。"

        if reply:
            self.store.append_message(session_id, "user", user_message)
            self.store.append_message(session_id, "assistant", reply)
        return {"reply": reply, "tool_trace": tool_trace}
