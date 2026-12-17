"""日程存储层(SQLite)。

设计决策:选 SQLite 而非内存/PostgreSQL——
- 比内存存储持久,重启不丢数据,演示时可预置数据;
- 比 PostgreSQL 零依赖,单文件即可运行,符合"3 天内可跑起来"的约束;
- 单用户本地演示场景无并发写压力,SQLite 足够。

时间统一以 ISO 8601 字符串("2026-09-05 15:00")存 TEXT 列,
字符串比较即时间比较,省去时区处理的复杂度(本地演示假设单一时区)。
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class ScheduleStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schedules (
                    id           TEXT PRIMARY KEY,
                    title        TEXT NOT NULL,
                    start_time   TEXT NOT NULL,          -- "YYYY-MM-DD HH:MM"
                    end_time     TEXT,                   -- 可空,未指定时视为时间点日程
                    location     TEXT,
                    participants TEXT,                   -- 参与人,逗号分隔
                    note         TEXT,
                    created_at   TEXT NOT NULL,
                    updated_at   TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_schedules_start ON schedules(start_time)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role       TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)"
            )

    # ---------- 日程 CRUD ----------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {k: row[k] for k in row.keys()}

    def add(self, title: str, start_time: str, end_time: str | None = None,
            location: str | None = None, participants: str | None = None,
            note: str | None = None) -> dict[str, Any]:
        item = {
            "id": _new_id(),
            "title": title,
            "start_time": start_time,
            "end_time": end_time,
            "location": location,
            "participants": participants,
            "note": note,
            "created_at": _now(),
            "updated_at": _now(),
        }
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO schedules
                   (id, title, start_time, end_time, location, participants, note, created_at, updated_at)
                   VALUES (:id, :title, :start_time, :end_time, :location, :participants, :note, :created_at, :updated_at)""",
                item,
            )
        return item

    def get(self, schedule_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM schedules WHERE id = ?", (schedule_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def query(self, start: str | None = None, end: str | None = None,
              keyword: str | None = None) -> list[dict[str, Any]]:
        """按时间段 + 关键词模糊检索,按开始时间升序。

        设计决策:存储层只做"粗过滤"(时间段 + LIKE 关键词),
        精确语义匹配(如"和谁的会")交给 LLM 在候选集上推理,见 agent.py。
        """
        sql = "SELECT * FROM schedules WHERE 1=1"
        params: list[Any] = []
        if start:
            sql += " AND start_time >= ?"
            params.append(start)
        if end:
            sql += " AND start_time <= ?"
            params.append(end)
        if keyword:
            like = f"%{keyword}%"
            sql += " AND (title LIKE ? OR location LIKE ? OR participants LIKE ? OR note LIKE ?)"
            params.extend([like, like, like, like])
        sql += " ORDER BY start_time ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update(self, schedule_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"title", "start_time", "end_time", "location", "participants", "note"}
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return self.get(schedule_id)
        updates["updated_at"] = _now()
        set_clause = ", ".join(f"{k} = :{k}" for k in updates)
        updates["_id"] = schedule_id
        with self._connect() as conn:
            conn.execute(
                f"UPDATE schedules SET {set_clause} WHERE id = :_id", updates
            )
        return self.get(schedule_id)

    def delete(self, schedule_id: str) -> dict[str, Any] | None:
        item = self.get(schedule_id)
        if item is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))
        return item

    def find_overlapping(self, start_time: str, end_time: str | None) -> list[dict[str, Any]]:
        """查找与给定时间段重叠的日程(供后续冲突检测使用,Phase 1 暂未启用)。"""
        eff_end = end_time or start_time
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM schedules
                   WHERE start_time <= ? AND COALESCE(end_time, start_time) >= ?
                   ORDER BY start_time ASC""",
                (eff_end, start_time),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ---------- 对话历史 ----------

    def append_message(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, _now()),
            )

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        """取最近 limit 条历史,按时间正序返回。"""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_history(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
