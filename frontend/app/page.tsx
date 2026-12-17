"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ChatResult, Schedule, ToolTrace, fetchSchedules, sendChat } from "@/lib/api";

interface Message {
  role: "user" | "agent";
  content: string;
  toolTrace?: ToolTrace[];
}

/** 按日期把日程分组,方便左侧面板展示 */
function groupByDay(schedules: Schedule[]): [string, Schedule[]][] {
  const groups = new Map<string, Schedule[]>();
  for (const s of schedules) {
    const day = s.start_time.slice(0, 10);
    if (!groups.has(day)) groups.set(day, []);
    groups.get(day)!.push(s);
  }
  return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
}

function formatTimeRange(s: Schedule): string {
  const start = s.start_time.slice(11, 16);
  if (!s.end_time) return start;
  const sameDay = s.end_time.slice(0, 10) === s.start_time.slice(0, 10);
  const end = sameDay ? s.end_time.slice(11, 16) : s.end_time.slice(5, 16);
  return `${start} ~ ${end}`;
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [schedules, setSchedules] = useState<Schedule[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const refreshSchedules = useCallback(async () => {
    try {
      setSchedules(await fetchSchedules());
    } catch {
      // 后端未启动时静默失败,面板保持空态
    }
  }, []);

  useEffect(() => {
    refreshSchedules();
  }, [refreshSchedules]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setLoading(true);
    try {
      const result: ChatResult = await sendChat(text, sessionId);
      setSessionId(result.session_id);
      setMessages((prev) => [
        ...prev,
        { role: "agent", content: result.reply, toolTrace: result.tool_trace },
      ]);
      // Agent 可能改动了日程,刷新左侧列表
      refreshSchedules();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "agent",
          content: `出错了:${err instanceof Error ? err.message : "未知错误"}。请确认后端已启动。`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  const groups = groupByDay(schedules);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <h1>我的日程</h1>
          <p>共 {schedules.length} 条安排</p>
        </div>
        <div className="schedule-list">
          {groups.length === 0 && (
            <div className="schedule-empty">
              还没有日程
              <br />
              试着对 Agent 说「明天下午3点开会」
            </div>
          )}
          {groups.map(([day, items]) => (
            <div className="schedule-day" key={day}>
              <div className="schedule-day-title">{day}</div>
              {items.map((s) => (
                <div className="schedule-card" key={s.id}>
                  <div className="time">{formatTimeRange(s)}</div>
                  <div className="title">{s.title}</div>
                  {(s.location || s.participants) && (
                    <div className="meta">
                      {s.location && <span>📍 {s.location}</span>}
                      {s.participants && <span>👤 {s.participants}</span>}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ))}
        </div>
      </aside>

      <main className="chat">
        <div className="chat-messages">
          {messages.length === 0 && (
            <div className="chat-welcome">
              <h2>日程助手</h2>
              <p>用自然语言管理你的日程,例如:</p>
              <ul>
                <li>明天下午3点我和老王在会议室A开会</li>
                <li>我今天有什么安排</li>
                <li>把和老王的会改到后天上午10点</li>
                <li>删掉明天下午那个会</li>
              </ul>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`message-row ${m.role}`}>
              <div className="bubble">
                {m.content}
                {m.toolTrace && m.toolTrace.length > 0 && (
                  <details className="tool-trace">
                    <summary>查看 Agent 的 {m.toolTrace.length} 步工具调用</summary>
                    {m.toolTrace.map((t, j) => (
                      <pre key={j}>
                        {`→ ${t.tool}(${JSON.stringify(t.args)})\n${t.result}`}
                      </pre>
                    ))}
                  </details>
                )}
              </div>
            </div>
          ))}
          {loading && (
            <div className="message-row agent">
              <div className="bubble typing">思考中…</div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input">
          <form onSubmit={handleSubmit}>
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="输入你的日程安排,回车发送…"
              autoFocus
            />
            <button type="submit" disabled={loading || !input.trim()}>
              发送
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}
