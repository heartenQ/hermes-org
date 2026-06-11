# Task Plan: Hermes-Org — 团队级 AI Agent

## Goal
基于 hermes-agent v0.13.0 构建团队级 AI Agent `hermes-org`：仅飞书接入、per-user 记忆隔离、三层 skills 分层、内嵌 ragflow 检索能力、Web 管理界面、充分单元测试。

## Current Phase
Phase 1

## Phases

### Phase 1: 项目脚手架 & 配置
- [ ] 创建 pyproject.toml（依赖 hermes-agent、fastapi、sqlite-vec 等）
- [ ] 创建项目目录结构（hermes_org/、skills/、tests/、data/）
- [ ] 实现 config.py（配置管理：yaml + env）
- [ ] 实现 server.py（统一启动入口：gateway + web）
- [ ] 编写 conftest.py 全局 fixtures
- **Status:** in_progress

### Phase 2: Memory 模块（个人隔离记忆）
- [ ] 编写 tests/test_memory/test_store.py
- [ ] 实现 memory/store.py — Per-user SQLite CRUD + FTS5
- [ ] 编写 tests/test_memory/test_session.py
- [ ] 实现 memory/session.py — 会话记录 & FTS5 搜索
- [ ] 编写 tests/test_memory/test_shared.py
- [ ] 实现 memory/shared.py — 团队共享记忆标记
- [ ] 运行 memory 测试，确保覆盖率 ≥90%
- **Status:** pending

### Phase 3: Skills 模块（分层加载）
- [ ] 编写 tests/test_skills/test_loader.py
- [ ] 实现 skills/loader.py — 三层合并加载器
- [ ] 编写 tests/test_skills/test_sync.py
- [ ] 实现 skills/sync.py — 基线同步 & manifest
- [ ] 从 hermes skills/ 复制初始基线 skills
- [ ] 运行 skills 测试，确保覆盖率 ≥90%
- **Status:** pending

### Phase 4: RAG 模块（内嵌检索）
- [ ] 编写 tests/test_rag/test_chunker.py
- [ ] 实现 rag/chunker.py — 文档分块
- [ ] 编写 tests/test_rag/test_embedding.py
- [ ] 实现 rag/embedding.py — Embedding 模型管理
- [ ] 编写 tests/test_rag/test_vector_store.py
- [ ] 实现 rag/vector_store.py — SQLite-vec 向量存储
- [ ] 编写 tests/test_rag/test_dealer.py
- [ ] 实现 rag/dealer.py — 移植 ragflow Dealer 检索类
- [ ] 编写 tests/test_rag/test_tool.py
- [ ] 实现 rag/tool.py — ragflow_retrieve 工具注册
- [ ] 运行 RAG 测试，确保覆盖率 ≥85%
- **Status:** pending

### Phase 5: Gateway 模块（飞书网关）
- [ ] 编写 tests/test_gateway/test_feishu.py
- [ ] 实现 gateway/app.py — Feishu-only gateway 启动
- [ ] 实现 gateway/feishu.py — 从 hermes 复用 + 团队定制
- [ ] 模拟飞书 webhook 事件，端到端验证消息→agent→回复
- [ ] 运行 gateway 测试，确保覆盖率 ≥85%
- **Status:** pending

### Phase 6: Web 管理界面
- [ ] 编写 tests/test_web/test_knowledge_api.py
- [ ] 编写 tests/test_web/test_document_api.py
- [ ] 编写 tests/test_web/test_admin_api.py
- [ ] 实现 web/app.py — FastAPI 应用挂载
- [ ] 实现 web/routes/knowledge.py — 知识库 CRUD API
- [ ] 实现 web/routes/document.py — 文档上传/管理 API
- [ ] 实现 web/routes/admin.py — 团队管理 API
- [ ] 实现 web/templates/ — Jinja2 页面模板
- [ ] 运行 web 测试，确保覆盖率 ≥85%
- **Status:** pending

### Phase 7: 集成测试 & 整体验证
- [ ] 编写集成测试：memory + skills + rag 组合场景
- [ ] 编写 E2E 测试：飞书 webhook → agent 完整流程
- [ ] 全量测试运行 & 覆盖率报告
- [ ] 修复所有测试失败
- [ ] 最终覆盖率 ≥85%
- **Status:** pending

### Phase 8: 交付
- [ ] 编写 README.md（安装、配置、启动说明）
- [ ] 编写 AGENTS.md（开发指南）
- [ ] 最终代码审查
- [ ] 提交到 git
- **Status:** pending

## Phases (Short)

```
1. 项目脚手架 & 配置        [pending]
2. Memory 模块              [pending]
3. Skills 模块              [pending]
4. RAG 模块                 [pending]
5. Gateway 模块             [pending]
6. Web 管理界面             [pending]
7. 集成测试 & 整体验证      [pending]
8. 交付                     [pending]
```

## Key Questions
1. Hermes-agent 作为依赖的方式：pip git+https 还是 pip install hermes-agent？
2. Faiss vs sqlite-vec vs chromadb 的最终选择（设计推荐 sqlite-vec）
3. 飞书 WebSocket 长连接 vs Webhook 模式（设计选择 WebSocket）
4. RAG embedding 模型默认用什么？OpenAI text-embedding-3-small 还是自定义？

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Hermes Core Library 方案 | 独立项目，依赖引入 hermes 核心模块，干净模块边界 |
| 中心化部署 | 团队共用一台服务器，飞书 open_id 区分用户 |
| Per-user SQLite | 零运维、自然隔离、与 hermes FTS5 兼容 |
| 三层 Skills 加载 | 内置→基线→个人，个人优先，hash 防覆盖 |
| 内嵌 ragflow Dealer | 移植检索核心，不依赖外部 ragflow 服务 |
| SQLite-vec 默认向量存储 | 零外部依赖，与 memory 层一致 |
| FastAPI + Jinja2 + htmx | Web 管理界面轻量实现 |
| TDD 流程 | 每模块先写测试再实现，目标覆盖率 ≥85% |
| httpx 调用飞书 API | 与 hermes 保持一致，httpx 已在 hermes 依赖中 |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Agent explore API error (thinking/reasoning) | 1 | Switched to direct Glob/Grep/Read tools |

## Notes
- 设计规格书: [docs/superpowers/specs/2026-06-10-hermes-org-design.md](../hermes-agent/docs/superpowers/specs/2026-06-10-hermes-org-design.md)
- 参考代码: D:\code_github\hermes-agent (hermes v0.13.0)
- 参考代码: D:\code_github\ragflow (ragflow retrieval)
- TDD: 每模块先写测试，确认失败，再写实现，确认通过
- 每个 Phase 完成后运行该模块测试，确保不引入回归
