"""Agent 可用工具集(Function Calling)。

设计决策:用 OpenAI Function Calling 而非"让 LLM 输出文本指令再解析"——
- 工具调用的参数结构由 schema 约束,减少解析失败;
- LLM 可以在一轮里自主决定"先查后改"等多步操作(多步推理),
  这是题目要求的 Agentic 行为的核心载体。

工具层只做薄封装:把 LLM 给出的参数转给存储层,并把结果以
LLM 易读的文本返回。业务判断(选哪条日程、如何回复)全部留给 LLM。
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .storage import ScheduleStore

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "add_schedule",
            "description": (
                "添加一条新日程。当用户表达了要安排某件事且时间信息足够时调用。"
                "如果新日程与已有日程时间重叠,本工具会拒绝直接写入并返回冲突详情,"
                "此时必须向用户说明冲突、征求确认;只有用户明确表示仍然要添加,"
                "才能再次调用并传 force=true。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "日程标题,概括要做什么"},
                    "start_time": {"type": "string", "description": "开始时间,格式 YYYY-MM-DD HH:MM"},
                    "end_time": {"type": "string", "description": "结束时间,格式 YYYY-MM-DD HH:MM;用户未提及可不填"},
                    "location": {"type": "string", "description": "地点;用户未提及可不填"},
                    "participants": {"type": "string", "description": "参与人,多人用逗号分隔;用户未提及可不填"},
                    "note": {"type": "string", "description": "备注;用户未提及可不填"},
                    "force": {
                        "type": "boolean",
                        "description": "是否强制添加。仅当用户明确确认过冲突仍然要添加时才能传 true,否则不要传。",
                        "default": False,
                    },
                },
                "required": ["title", "start_time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_schedules",
            "description": (
                "查询日程列表。当用户询问有什么安排,或需要先找到某条日程再修改/删除时调用。"
                "可按时间段和关键词过滤;不确定条件时就少传参数,先拿到候选列表再由你判断。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "时间段起点(含),格式 YYYY-MM-DD 或 YYYY-MM-DD HH:MM"},
                    "end": {"type": "string", "description": "时间段终点(含),格式同上"},
                    "keyword": {"type": "string", "description": "关键词,匹配标题/地点/参与人/备注"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_schedule",
            "description": (
                "修改一条已存在的日程。调用前必须先用 query_schedules 找到目标日程的 id。"
                "只传需要修改的字段,未传的字段保持原值。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "目标日程的 id(从 query_schedules 结果中获得)"},
                    "title": {"type": "string"},
                    "start_time": {"type": "string", "description": "格式 YYYY-MM-DD HH:MM"},
                    "end_time": {"type": "string", "description": "格式 YYYY-MM-DD HH:MM"},
                    "location": {"type": "string"},
                    "participants": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_schedule",
            "description": "删除一条日程。调用前必须先用 query_schedules 找到目标日程的 id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "目标日程的 id(从 query_schedules 结果中获得)"},
                },
                "required": ["id"],
            },
        },
    },
]


def make_dispatcher(store: ScheduleStore) -> Callable[[str, dict[str, Any]], str]:
    """生成工具分发函数。返回给 LLM 的结果统一为文本(JSON 字符串)。"""

    def _fmt(item: dict[str, Any]) -> str:
        parts = [f"{item['start_time']}", item["title"]]
        if item.get("end_time"):
            parts[0] += f" ~ {item['end_time']}"
        if item.get("location"):
            parts.append(f"地点:{item['location']}")
        if item.get("participants"):
            parts.append(f"参与人:{item['participants']}")
        if item.get("note"):
            parts.append(f"备注:{item['note']}")
        return f"[id={item['id']}] " + ", ".join(parts)

    def dispatch(name: str, args: dict[str, Any]) -> str:
        try:
            if name == "add_schedule":
                args = dict(args)
                force = bool(args.pop("force", False))

                if not force:
                    # 开始时间点必须
                    if not args.get("start_time", ""):
                        return "没有提供日程的开始时间，请向用户询问确认。"

                    # 冲突检测(代码做确定性重叠判断;是否接受冲突交给 LLM + 用户决策)
                    overlaps = store.find_overlapping(
                        args["start_time"], args.get("end_time")
                    )
                    if overlaps:
                        lines = [
                            "检测到时间冲突,未添加。冲突的已有日程:",
                            *[_fmt(o) for o in overlaps],
                            (
                                "请向用户说明冲突情况,询问是仍然添加(确认后以 force=true 重试)、"
                                "换一个时间,还是取消。"
                            ),
                        ]
                        return "\n".join(lines)
                item = store.add(**args)
                return "添加成功:" + _fmt(item)
            if name == "query_schedules":
                items = store.query(
                    start=args.get("start"),
                    end=args.get("end"),
                    keyword=args.get("keyword"),
                )
                if not items:
                    return "没有找到符合条件的日程。"
                lines = [f"共找到 {len(items)} 条日程:"]
                lines += [_fmt(i) for i in items]
                return "\n".join(lines)
            if name == "update_schedule":
                args = dict(args)
                schedule_id = args.pop("id")
                item = store.update(schedule_id, **args)
                if item is None:
                    return f"更新失败:不存在 id 为 {schedule_id} 的日程。"
                return "更新成功,当前内容:" + _fmt(item)
            if name == "delete_schedule":
                item = store.delete(args["id"])
                if item is None:
                    return f"删除失败:不存在 id 为 {args['id']} 的日程。"
                return "删除成功:" + _fmt(item)
            return f"未知工具:{name}"
        except Exception as exc:  # 工具失败不中断对话,让 LLM 决定如何补救/解释
            return f"工具执行出错:{exc}"

    return dispatch
