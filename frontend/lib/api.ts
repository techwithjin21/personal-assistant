export interface Schedule {
  id: string;
  title: string;
  start_time: string;
  end_time: string | null;
  location: string | null;
  participants: string | null;
  note: string | null;
}

export interface ToolTrace {
  tool: string;
  args: Record<string, unknown>;
  result: string;
}

export interface ChatResult {
  reply: string;
  session_id: string;
  tool_trace: ToolTrace[];
}

const BASE = "/backend";

export async function sendChat(
  message: string,
  sessionId: string | null
): Promise<ChatResult> {
  const res = await fetch(`${BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  if (!res.ok) {
    throw new Error(`请求失败(HTTP ${res.status})`);
  }
  return res.json();
}

export async function fetchSchedules(): Promise<Schedule[]> {
  const res = await fetch(`${BASE}/api/schedules`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`获取日程失败(HTTP ${res.status})`);
  }
  const data = await res.json();
  return data.items;
}
