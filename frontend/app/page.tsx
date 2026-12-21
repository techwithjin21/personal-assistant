"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { ChatResult, PendingAction, Schedule, ToolTrace, confirmAction, fetchSchedules, sendChat } from "@/lib/api";

interface ConfirmCard {
  action: PendingAction;
  status: "pending" | "approved" | "cancelled" | "expired";
}

interface Message {
  role: "user" | "agent";
  content: string;
  toolTrace?: ToolTrace[];
  confirmCard?: ConfirmCard;
}

/** 按日期把日程分组 */
function groupByDay(schedules: Schedule[]): Map<string, Schedule[]> {
  const groups = new Map<string, Schedule[]>();
  for (const s of schedules) {
    const day = s.start_time.slice(0, 10);
    if (!groups.has(day)) groups.set(day, []);
    groups.get(day)!.push(s);
  }
  return groups;
}

function formatTimeRange(s: Schedule): string {
  const start = s.start_time.slice(11, 16);
  if (!s.end_time) return start;
  const sameDay = s.end_time.slice(0, 10) === s.start_time.slice(0, 10);
  const end = sameDay ? s.end_time.slice(11, 16) : s.end_time.slice(5, 16);
  return `${start} ~ ${end}`;
}

const WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"];

/** 月历视图:可翻月的网格日历,事件以小色块展示 */
function CalendarPanel({ byDay }: { byDay: Map<string, Schedule[]> }) {
  const today = new Date();
  const todayStr = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;
  const [cursor, setCursor] = useState({ year: today.getFullYear(), month: today.getMonth() });

  const weeks = useMemo(() => {
    const { year, month } = cursor;
    const first = new Date(year, month, 1);
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    // 周一为一周起点:把 JS 的周日(0)映射到末尾
    const leadBlanks = (first.getDay() + 6) % 7;
    const cells: (string | null)[] = [
      ...Array<string | null>(leadBlanks).fill(null),
      ...Array.from({ length: daysInMonth }, (_, i) => {
        const d = i + 1;
        return `${year}-${String(month + 1).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
      }),
    ];
    // 补齐最后一行
    while (cells.length % 7 !== 0) cells.push(null);
    const rows: (string | null)[][] = [];
    for (let i = 0; i < cells.length; i += 7) rows.push(cells.slice(i, i + 7));
    return rows;
  }, [cursor]);

  function shiftMonth(delta: number) {
    setCursor((c) => {
      const d = new Date(c.year, c.month + delta, 1);
      return { year: d.getFullYear(), month: d.getMonth() };
    });
  }

  const monthLabel = `${cursor.year} 年 ${cursor.month + 1} 月`;

  return (
    <div className="calendar">
      <div className="calendar-nav">
        <button onClick={() => shiftMonth(-1)} aria-label="上个月">‹</button>
        <span>{monthLabel}</span>
        <button onClick={() => shiftMonth(1)} aria-label="下个月">›</button>
      </div>
      <div className="calendar-weekdays">
        {WEEKDAYS.map((w) => (
          <div key={w}>{w}</div>
        ))}
      </div>
      {weeks.map((week, i) => (
        <div className="calendar-row" key={i}>
          {week.map((day, j) => {
            const events = day ? byDay.get(day) ?? [] : [];
            return (
              <div
                key={j}
                className={`calendar-cell ${day ? "" : "empty"} ${day === todayStr ? "today" : ""}`}
              >
                {day && <div className="calendar-daynum">{Number(day.slice(8))}</div>}
                {events.slice(0, 2).map((s) => (
                  <div className="calendar-event" key={s.id} title={`${formatTimeRange(s)} ${s.title}`}>
                    {s.start_time.slice(11, 16)} {s.title}
                  </div>
                ))}
                {events.length > 2 && (
                  <div className="calendar-more">+{events.length - 2} 条</div>
                )}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

function ScheduleList({ groups }: { groups: [string, Schedule[]][] }) {
  return (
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
  );
}

const TOOL_LABELS: Record<string, string> = {
  add_schedule: "添加日程",
  update_schedule: "修改日程",
  delete_schedule: "删除日程",
};

const FIELD_LABELS: [string, string][] = [
  ["title", "标题"],
  ["start_time", "开始时间"],
  ["end_time", "结束时间"],
  ["location", "地点"],
  ["participants", "参与人"],
  ["note", "备注"],
];

const CARD_STATUS_TEXT: Record<ConfirmCard["status"], string | null> = {
  pending: null,
  approved: "已确认执行",
  cancelled: "已返回修改",
  expired: "已过期",
};

/** 写操作确认卡片:Agent 挂起等待用户确认;点「返回修改」取消并把原话回填输入框 */
function ConfirmCardView({
  card,
  schedules,
  busy,
  onDecide,
}: {
  card: ConfirmCard;
  schedules: Schedule[];
  busy: boolean;
  onDecide: (action: PendingAction, approved: boolean) => void;
}) {
  const { action, status } = card;
  const label = TOOL_LABELS[action.tool] ?? action.tool;

  const rows: [string, string][] = [];
  const targetId = typeof action.args.id === "string" ? action.args.id : null;
  if (targetId) {
    const target = schedules.find((s) => s.id === targetId);
    rows.push([
      "目标日程",
      target ? `${formatTimeRange(target)} ${target.title}` : `id: ${targetId}`,
    ]);
  }
  for (const [key, fieldLabel] of FIELD_LABELS) {
    const value = action.args[key];
    if (typeof value === "string" && value) rows.push([fieldLabel, value]);
  }

  return (
    <div className={`confirm-card status-${status}`}>
      <div className="confirm-head">
        <span className="confirm-op">{label}</span>
        {CARD_STATUS_TEXT[status] && (
          <span className="confirm-badge">{CARD_STATUS_TEXT[status]}</span>
        )}
      </div>
      <div className="confirm-fields">
        {rows.map(([k, v]) => (
          <div className="confirm-row" key={k}>
            <span className="k">{k}</span>
            <span className="v">{v}</span>
          </div>
        ))}
      </div>
      {status === "pending" ? (
        <div className="confirm-actions">
          <button className="primary" disabled={busy} onClick={() => onDecide(action, true)}>
            确认执行
          </button>
          <button className="ghost" disabled={busy} onClick={() => onDecide(action, false)}>
            返回修改
          </button>
        </div>
      ) : (
        <div className="confirm-hint">
          {status === "cancelled" ? "操作已取消,可在下方重新输入" : null}
        </div>
      )}
    </div>
  );
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [schedules, setSchedules] = useState<Schedule[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [view, setView] = useState<"list" | "calendar">("list");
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
    // 用户发来新输入,说明之前挂起的确认卡片不再有效
    setMessages((prev) => [
      ...prev.map((m) =>
        m.confirmCard?.status === "pending"
          ? { ...m, confirmCard: { ...m.confirmCard, status: "expired" as const } }
          : m
      ),
      { role: "user", content: text },
    ]);
    setLoading(true);
    try {
      const result: ChatResult = await sendChat(text, sessionId);
      setSessionId(result.session_id);
      setMessages((prev) => [
        ...prev,
        {
          role: "agent",
          content: result.reply,
          toolTrace: result.tool_trace,
          confirmCard: result.pending_action
            ? { action: result.pending_action, status: "pending" as const }
            : undefined,
        },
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

  /** 用户在确认卡片上做出选择:确认执行 / 返回修改 */
  async function handleDecide(action: PendingAction, approved: boolean) {
    if (loading) return;
    setLoading(true);
    try {
      const result: ChatResult = await confirmAction(
        action.action_id,
        action.session_id,
        approved
      );
      setSessionId(result.session_id);
      // 更新对应卡片的状态,再追加 Agent 的后续回复(可能又带新卡片)
      setMessages((prev) => [
        ...prev.map((m) =>
          m.confirmCard?.action.action_id === action.action_id
            ? {
                ...m,
                confirmCard: {
                  ...m.confirmCard,
                  status: approved ? ("approved" as const) : ("cancelled" as const),
                },
              }
            : m
        ),
        {
          role: "agent",
          content: result.reply,
          toolTrace: result.tool_trace,
          confirmCard: result.pending_action
            ? { action: result.pending_action, status: "pending" as const }
            : undefined,
        },
      ]);
      // 返回修改:把用户原话回填输入框,方便直接编辑后重新发送
      if (!approved && action.user_message) setInput(action.user_message);
      refreshSchedules();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "agent",
          content: `出错了:${err instanceof Error ? err.message : "未知错误"}。请稍后重试。`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  const byDay = useMemo(() => groupByDay(schedules), [schedules]);
  const groups = useMemo(
    () => [...byDay.entries()].sort(([a], [b]) => a.localeCompare(b)),
    [byDay]
  );

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-title-row">
            <h1>我的日程</h1>
            <div className="view-toggle">
              <button
                className={view === "list" ? "active" : ""}
                onClick={() => setView("list")}
              >
                列表
              </button>
              <button
                className={view === "calendar" ? "active" : ""}
                onClick={() => setView("calendar")}
              >
                日历
              </button>
            </div>
          </div>
          <p>共 {schedules.length} 条安排</p>
        </div>
        {view === "list" ? (
          <ScheduleList groups={groups} />
        ) : (
          <CalendarPanel byDay={byDay} />
        )}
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
                {m.role === "agent" ? (
                  <div className="bubble-md">
                    <ReactMarkdown>{m.content}</ReactMarkdown>
                  </div>
                ) : (
                  m.content
                )}
                {m.confirmCard && (
                  <ConfirmCardView
                    card={m.confirmCard}
                    schedules={schedules}
                    busy={loading}
                    onDecide={handleDecide}
                  />
                )}
                {m.toolTrace && m.toolTrace.length > 0 && (
                  <details className="tool-trace">
                    <summary>查看 Agent 的 {m.toolTrace.length} 步工具调用</summary>
                    {m.toolTrace.map((t, j) => (
                      <pre
                        key={j}
                        className={t.result.startsWith("检测到时间冲突") ? "conflict" : ""}
                      >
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
