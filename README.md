# Personal Assistant — 自然语言日程管理 Agent

一个以 LLM 为**推理引擎**的日程管理 Agent:用户用中文自然语言描述需求(添加 / 查询 / 修改 / 删除日程),Agent 自主决策、通过 Function Calling 调用工具完成操作,并用自然语言回复。

- 前端:Next.js(聊天面板 + 日程列表面板)
- 后端:FastAPI + SQLite
- LLM:OpenAI 兼容协议,支持 **OpenAI / Ollama / llama.cpp** 三种接入
- 设计文档:[DESIGN.md](./DESIGN.md)

## 目录结构

```
personal-assistant/
├── backend/                # FastAPI 后端
│   ├── app/
│   │   ├── config.py       # 配置加载(YAML + 环境变量覆盖)
│   │   ├── storage.py      # SQLite 存储层(日程 + 对话历史)
│   │   ├── tools.py        # Function Calling 工具集
│   │   ├── agent.py        # Agent 推理循环(ReAct 风格,写操作挂起-确认-恢复)
│   │   └── main.py         # FastAPI 路由(/api/chat 与 /api/chat/confirm)
│   ├── config.example.yaml # LLM 配置示例
│   └── requirements.txt
└── frontend/               # Next.js 前端
    ├── app/page.tsx        # 主页面(聊天 + 日程列表)
    └── lib/api.ts          # API 封装
```

## 快速开始

### 1. 配置 LLM

```bash
cd backend
cp config.example.yaml config.yaml
```

编辑 `config.yaml`,三种 provider 任选其一:

| provider | endpoint | model 示例 | api_key |
|---|---|---|---|
| `openai` | `https://api.openai.com/v1` | `gpt-4o-mini` | 你的密钥 |
| `ollama` | `http://localhost:11434/v1` | `qwen2.5:7b` | 任意非空(如 `ollama`) |
| `llamacpp` | `http://localhost:8080/v1` | 本地模型名 | 任意非空 |

> 也可以用环境变量 `LLM_API_KEY` 覆盖配置文件中的密钥,避免密钥入库。

### 2. 启动后端

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.main          # 或 uvicorn app.main:app --reload --port 8000
```

- API 文档:http://localhost:8000/docs
- 健康检查:http://localhost:8000/health

### 3. 启动前端

```bash
cd frontend
npm install
npm run dev                 # http://localhost:3000
```

前端通过 Next.js rewrites 把 `/backend/*` 代理到 `http://localhost:8000`(可用环境变量 `BACKEND_URL` 修改),无需处理跨域。

### 4. Docker 一键启动(推荐)

```bash
cp .env.docker.example .env    # 填入 LLM_PROVIDER / LLM_ENDPOINT / LLM_MODEL / LLM_API_KEY
docker compose up -d --build
```

- 网页:http://localhost:3000
- API 文档:http://localhost:8000/docs
- SQLite 数据持久化在 named volume `schedule-data` 中(`docker compose down` 不删除,彻底重置用 `docker compose down -v`)
- 本地 Ollama / llama.cpp 接入:`.env` 里把 endpoint 写成 `http://host.docker.internal:11434/v1`(或 `:8080/v1`),容器即可访问宿主机上的模型服务
- 镜像要点:后端 LLM 配置全部走环境变量注入,密钥不进镜像;前端是多阶段构建(standalone),`npm ci` 依赖 `package-lock.json`(已提交)

## 功能现状

- ✅ 自然语言添加 / 查询 / 修改 / 删除日程
- ✅ LLM 自主决策工具调用(Function Calling),支持"先查后改"多步推理
- ✅ 中文相对时间解析("明天下午3点""下周五")由 LLM 基于当前时间推理完成
- ✅ 多轮对话上下文(会话历史持久化在 SQLite)
- ✅ 对话气泡下可展开查看 Agent 的工具调用轨迹
- ✅ LLM 调用失败 / 超时的降级提示
- ✅ **冲突检测**:添加日程时代码精确检测时间重叠,发现冲突即中断写入,Agent 向用户说明冲突并给出"仍然添加 / 换时间 / 取消"选项,仅在用户确认后以 `force=true` 写入;前端工具轨迹中冲突高亮显示
- ✅ **主动消歧**:修改/删除匹配到多条候选且用户表述无法唯一确定时,Agent 列出编号列表询问,不擅自选择
- ✅ **写操作确认卡片**:`add_schedule` / `update_schedule` / `delete_schedule` 执行前,聊天中弹出卡片展示操作明细(操作类型、时间、地点,修改/删除还会显示目标日程),由用户确认后才落库;点「返回修改」则取消操作并把用户原话回填输入框,编辑后重新发送;用户改用文字直接回复时旧卡片自动过期,不会被误执行
- ✅ **日历视图**:左侧日程面板支持"列表 / 日历"切换,月历网格可翻月,事件按日聚合展示

## 运行测试

后端测试基于 pytest,分两个文件(全部不依赖真实 LLM,可离线运行):

```bash
cd backend
pip install -r requirements-dev.txt   # 在 requirements.txt 基础上加 pytest + httpx
python -m pytest -v                   # 63 个用例
```

| 文件 | 类型 | 覆盖内容 |
|---|---|---|
| `tests/test_functions.py` | 函数功能测试 | 存储层 CRUD、时间段/关键词过滤、重叠检测边界、工具分发层(冲突拒绝 / force 绕过 / 空结果 / 无效 id)、对话历史、System Prompt、配置加载与 endpoint 归一化 |
| `tests/test_integration.py` | 集成测试 | 脚本化 FakeLLM 替换 OpenAI client,经 FastAPI TestClient 走完整链路:示例场景、冲突确认流、多步推理(先查后删)、**确认卡片流(挂起不落库 / 确认写入 / 取消回喂 / 过期防护 / force 跳过卡片)**、LLM 超时/报错降级、迭代上限兜底 |

## TODO

- SSE 流式输出(打字机效果 + 工具调用过程实时可见)
- 提醒通知(到期弹窗)
- 页面设置选项，可以用来实时更换LLM Provider，语言等

## 对话示例

```
用户:明天下午3点我和老王在会议室A开会
Agent:(调用 add_schedule 前挂起)弹出确认卡片:
     ┌─ 添加日程 ─────────────────┐
     │ 开始时间  2026-09-05 15:00  │
     │ 标题      和老王在会议室A开会│
     │ [确认执行]  [返回修改]       │
     └─────────────────────────────┘
用户:(点击「确认执行」)
Agent:好的,已为您添加日程:2026-09-05 15:00,与老王在会议室A开会。

用户:把和老王的会改到后天上午10点
Agent:(先调用 query_schedules 找到目标,update_schedule 挂起弹卡片,用户确认后执行)
已将「与老王在会议室A开会」的时间修改为 2026-09-06 10:00,地点不变。

用户:删掉后天那个会
Agent:(定位日程后弹出删除确认卡片)
用户:(点击「返回修改」)
Agent:好的,已取消本次删除。      ← 同时原话回填输入框,可编辑后重新发送
```


## License

Copyright (c) 2026 Jin Xie

All Rights Reserved.

This project is provided for portfolio review
and recruitment evaluation only.

No permission is granted to use, copy, modify,
distribute, or commercially exploit this project
without prior written permission from the author.

For licensing inquiries, please contact the author.
