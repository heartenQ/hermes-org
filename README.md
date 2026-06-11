# Hermes-Org ☤ — Team AI Agent

<p align="center">
  <strong>基于 <a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a> 的团队级 AI Agent</strong><br>
  将个人智能代理扩展为团队协作工具 — 飞书原生、记忆隔离、团队知识库内嵌
</p>

<p align="center">
  <a href="https://github.com/NousResearch/hermes-agent"><img src="https://img.shields.io/badge/Built%20on-Hermes%20Agent-blueviolet?style=flat-square" alt="Built on Hermes Agent"></a>
  <a href="https://github.com/NousResearch/hermes-agent/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
  <a href="https://open.feishu.cn"><img src="https://img.shields.io/badge/Channel-Feishu-blue?style=flat-square" alt="Feishu"></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.11+-yellow?style=flat-square" alt="Python 3.11+"></a>
  <a href="#"><img src="https://img.shields.io/badge/tests-164%20passed-brightgreen?style=flat-square" alt="164 tests passed"></a>
</p>

---

## 为什么是 Hermes-Org？

[Hermes Agent](https://github.com/NousResearch/hermes-agent) 是目前最强大的个人 AI Agent 之一 — 自进化、多平台、工具丰富。但它面向**个人使用**设计。

**Hermes-Org 在 Hermes 之上，为团队场景添加了 6 个关键能力：**

### 🏗️ 基于 Hermes 的复用架构

Hermes-Org 不 fork Hermes，而是将其作为**库依赖**引入，干净地复用：

- `AIAgent` — 核心对话循环 & 工具编排
- `tools/registry` — 工具注册与发现
- `gateway/platforms/feishu.py` — 飞书适配器基础
- `hermes_state` — 会话持久化

在此之上，Hermes-Org 仅构建团队所需的差异化能力：

### 🚀 Hermes-Org 额外构建的能力

| 能力 | 说明 | 对应模块 |
|------|------|---------|
| **👤 记忆个人隔离** | 每个飞书用户独立 SQLite 数据库（按 `open_id` 分库），FTS5 全文搜索。与 Hermes 的 honcho/mem0 插件不同，这是零运维的 per-user 隔离 | `memory/` |
| **📋 Skills 三层模型** | 在 Hermes 的 skills 系统之上，新增**基线层**（团队共享）+ **个人层**（用户定制），hash manifest 机制确保基线升级不覆盖个人修改 | `skills/` |
| **🔍 内嵌 RAG 检索** | 移植 [ragflow](https://github.com/infiniflow/ragflow) 的 Dealer 检索类，内嵌到 agent 中。团队成员通过 Web UI 或飞书对话补充领域知识，agent 在后续问答中自动检索 | `rag/` |
| **📡 飞书-only 网关** | 精简 Hermes 的 15+ 平台适配器，仅保留飞书。包含 webhook 签名验证、token 自动刷新、文件消息下载、消息发送 | `gateway/` |
| **🖥️ Web 管理界面** | FastAPI + Jinja2 + htmx 的知识库管理界面：创建 KB、上传文档、检索测试。Hermes 本身没有 Web UI | `web/` |
| **🧪 充分测试覆盖** | 164 个 pytest 测试，按 TDD 流程开发，覆盖所有模块 | `tests/` |

### 📊 与 Hermes 的详细对比

| 维度 | Hermes | Hermes-Org |
|------|--------|-----------|
| **定位** | 个人 AI Agent | 团队 AI Agent |
| **接入渠道** | Telegram, Discord, Slack, 飞书, WhatsApp 等 15+ | **仅飞书** |
| **部署模型** | 每人独立实例 | **中心化** 单服务器，飞书 bot 统一入口 |
| **用户识别** | 无（单用户） | 飞书 `open_id` 区分团队成员 |
| **记忆系统** | honcho, mem0, supermemory 等插件 | **Per-user SQLite** + FTS5 + 可选团队共享 |
| **Skills 管理** | 用户级，升级覆盖 | **三层加载**（Hermes内置→团队基线→个人定制），hash 防覆盖 |
| **领域知识** | 无内置 RAG | **内嵌 ragflow Dealer** + Web 管理界面 + 对话式摄入 |
| **Web 界面** | 无 | FastAPI + Jinja2 模板（htmx） |
| **团队工具** | 无 | team_kb_status, team_members |
| **测试** | ~1114 个（hermes 全量） | 164 个（hermes-org 增量部分） |

---

## 快速开始

### 安装

```bash
git clone https://github.com/your-org/hermes-org.git
cd hermes-org

# 需要 Python 3.11+
pip install -e ".[dev]"
```

依赖 `hermes-agent>=0.13.0`，pip 会自动安装。

### 配置

```bash
cp .env.example .env
# 编辑 .env 填入飞书凭证和 LLM API key
```

必填项：

| 变量 | 说明 |
|------|------|
| `FEISHU_APP_ID` | 飞书应用 App ID |
| `FEISHU_APP_SECRET` | 飞书应用 App Secret |
| `OPENROUTER_API_KEY` 或 `OPENAI_API_KEY` | LLM API Key |

### 启动

```bash
hermes-org
# 或
python -m hermes_org.server
```

启动后同时运行两个服务：
- **飞书 Gateway** — webhook 模式，接收飞书事件
- **Web 管理界面** — `http://localhost:8080`

### 飞书配置

1. [飞书开放平台](https://open.feishu.cn/app) → 创建企业自建应用
2. 添加**机器人**能力
3. 事件订阅 → 配置 Webhook 地址：`https://<your-server>/feishu/webhook`
4. 权限申请：`im:message`、`im:message:send_as_bot`、`im:resource`
5. 发布应用

---

## 项目结构

```
hermes-org/
├── hermes_org/
│   ├── server.py              # 统一启动入口 (gateway + web)
│   ├── config.py              # 多层配置 (yaml + env → 单例)
│   ├── memory/                # 👤 记忆系统（per-user 隔离）
│   │   ├── store.py           #   Per-user SQLite (sessions/messages/memories + FTS5)
│   │   ├── session.py         #   SessionManager 高层封装
│   │   └── shared.py          #   团队共享记忆
│   ├── skills/                # 📋 Skills 分层系统
│   │   ├── loader.py          #   三层合并 (Hermes内置→基线→个人)
│   │   └── sync.py            #   Hash manifest 基线同步
│   ├── rag/                   # 🔍 内嵌 RAG
│   │   ├── dealer.py          #   移植 ragflow Dealer 检索类
│   │   ├── chunker.py         #   文档分块 (中英文友好)
│   │   ├── embedding.py       #   Embedding 管理 (auto/openai/local/fake)
│   │   ├── vector_store.py    #   SQLite 向量存储 (余弦相似度)
│   │   └── tool.py            #   ragflow_retrieve 工具 + hermes 注册
│   ├── gateway/               # 📡 飞书网关
│   │   ├── app.py             #   OrgGateway — 消息→内存→AIAgent→回复
│   │   └── feishu.py          #   Token管理/消息发送/Webhook服务器
│   ├── web/                   # 🖥️ Web 管理界面
│   │   ├── app.py             #   FastAPI 应用工厂
│   │   ├── routes/            #   API + 页面路由
│   │   └── templates/         #   7 个 Jinja2 + htmx 模板
│   └── tools/                 # 👥 团队工具
│       └── team_tools.py      #   team_kb_status, team_members
├── skills/                    # 基线 skills
├── tests/                     # 164 个测试
│   ├── fakes/                 #   测试替身 (飞书事件构造器, fake embedding)
│   ├── test_memory/           #   49 tests
│   ├── test_skills/           #   17 tests
│   ├── test_rag/              #   35 tests
│   ├── test_gateway/          #   16 tests
│   ├── test_web/              #   13 tests
│   ├── test_config.py         #   25 tests
│   └── test_integration.py    #   4 tests (E2E)
├── data/                      # 运行时数据
│   ├── users/{open_id}/       #   用户隔离记忆 + skills
│   └── shared/                #   团队共享记忆 + 向量库
├── .env.example               # 环境变量模板
├── pyproject.toml
└── README.md
```

---

## 对话式知识摄入

### 通过飞书对话

```
# 摄入文本知识
/learn default 部署流程使用 Docker Compose，执行 docker-compose up -d。

# 发送文件
直接发送 .txt / .md / .csv / .json / .yaml 文件给机器人
→ 自动下载 → 分块 → 向量化 → 入库
```

### 通过 Web 界面

打开 `http://localhost:8080/knowledge`：
- 创建知识库
- 上传文档（支持 UTF-8 文本格式）
- 检索测试（实时查看相似度分数）

### Agent 如何使用知识

Agent 对话中会自动通过 `ragflow_retrieve` 工具检索团队知识库：

```
用户: "怎么部署项目？"
Agent: [调用 ragflow_retrieve("部署", kb_name="default")]
       → 找到 3 个相关片段
Agent: "根据团队文档，部署流程是..."
```

---

## 命令列表

在飞书中 @机器人 使用以下命令：

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助 |
| `/new` | 开始新对话 |
| `/skills` | 列出可用技能 |
| `/memory` | 显示我的记忆 |
| `/kb` | 查看知识库状态 |
| `/learn <kb> <内容>` | 摄入知识 |
| `/model` | 显示当前 LLM 模型 |

---

## 运行测试

```bash
pytest tests/ -v                          # 164 tests
pytest tests/ --cov=hermes_org            # 覆盖率报告
pytest tests/test_memory/ -v              # 单模块测试
```

---

## GitHub 关联 & 可发现性

### 与 Hermes 的关联

Hermes-Org 在以下层面与 [Hermes Agent](https://github.com/NousResearch/hermes-agent) 关联：

- **代码依赖** — `pyproject.toml` 声明 `hermes-agent>=0.13.0`
- **架构复用** — AIAgent / tool registry / gateway 框架来自 Hermes
- **Skills 兼容** — 遵循 [agentskills.io](https://agentskills.io) 标准，与 Hermes skills 互通
- **飞书适配** — 在 Hermes 飞书适配器基础上团队定制

### 提升 GitHub 可发现性的建议

**1. 仓库 Topics（设置 → Topics）**

给仓库添加这些标签：
```
hermes hermes-agent team-agent feishu lark rag ai-agent
knowledge-base team-collaboration sqlite llm agent-framework
```

**2. 在 Hermes 社区中提及**

- [Hermes Discussions](https://github.com/NousResearch/hermes-agent/discussions) — 发帖介绍 hermes-org
- [Hermes Discord](https://discord.gg/NousResearch) — 在社区频道分享
- [agentskills.io](https://agentskills.io) — 如果发布团队 skills，可以在技能中心展示

**3. pyproject.toml 描述优化**

```toml
[project]
name = "hermes-org"
description = "Team-oriented AI agent built on Hermes Agent — Feishu-native, per-user memory isolation, layered skills, embedded RAG knowledge retrieval"
keywords = ["hermes", "hermes-agent", "team-agent", "feishu", "lark", "rag", "ai-agent", "llm"]
```

**4. 在 README 中链接 Hermes**（已包含）

搜索引擎会追踪这些链接，提升关联排名。

---

## 设计文档

- [设计规格书](../hermes-agent/docs/superpowers/specs/2026-06-10-hermes-org-design.md)
- [task_plan.md](task_plan.md)
- [findings.md](findings.md)

## 贡献

欢迎提交 PR。开发详见 [AGENTS.md](AGENTS.md)。

## 许可证

MIT — 详见 [LICENSE](LICENSE)。

Built on [Hermes Agent](https://github.com/NousResearch/hermes-agent) by [Nous Research](https://nousresearch.com).
