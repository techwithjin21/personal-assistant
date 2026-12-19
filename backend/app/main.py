"""FastAPI 入口。

路由设计:
- POST /api/chat          对话接口(Agent 推理入口)
- GET  /api/schedules     日程列表(前端左侧面板直接展示,不经过 LLM)
- DELETE /api/history     清空某会话的对话历史
- GET  /health            健康检查
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .agent import ScheduleAgent
from .config import load_config
from .storage import ScheduleStore

config = load_config()
store = ScheduleStore(config.storage.db_path)
agent = ScheduleAgent(config, store)

app = FastAPI(title="Personal Assistant", version="0.1.0")

# 开发期允许 Next.js dev server 跨域;生产可收紧
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    tool_trace: list[dict]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": config.llm.provider, "model": config.llm.model}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> dict:
    session_id = req.session_id or uuid.uuid4().hex[:12]
    result = agent.chat(session_id, req.message)
    return {
        "reply": result["reply"],
        "session_id": session_id,
        "tool_trace": result["tool_trace"],
    }


@app.get("/api/schedules")
def list_schedules() -> dict:
    return {"items": store.query()}


@app.delete("/api/history/{session_id}")
def clear_history(session_id: str) -> dict:
    store.clear_history(session_id)
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.server.host, port=config.server.port, reload=True)
