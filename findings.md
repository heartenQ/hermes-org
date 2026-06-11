# Findings & Decisions

## Requirements
- 基于 hermes 构建团队 agent（hermes-org）
- 接入渠道仅保留飞书
- 记忆采用个人隔离 + 可选团队共享
- Skills 采用基线+个人定制，避免覆盖
- 内化 ragflow_retrieve 工具（参考 D:\code_github\ragflow）
- Web 管理界面补充领域知识
- 充分的单元测试代码

## Research Findings
- Hermes agent v0.13.0: Python 项目，核心 AIAgent (~12k LOC)，gateway 支持飞书及其他 15+ 平台
- Hermes skills 系统: `~/.hermes/skills/` 存储，manifest-based sync v2 (name:hash)
- Hermes memory 插件: honcho, mem0, supermemory, retaindb 等，统一插件接口
- Hermes gateway feishu: `gateway/platforms/feishu.py` 完整飞书适配（WebSocket + Webhook）
- Hermes 测试: ~1114 个测试文件，pytest 框架
- Ragflow retrieval: `rag/nlp/search.py` Dealer 类，retrieval() 方法核心参数 (question, embd_mdl, tenant_ids, kb_ids, page, page_size, similarity_threshold)
- Ragflow 向量存储: 支持 Infinity/Elasticsearch/OpenSearch 多种后端
- Ragflow 文档摄入: api/apps/sdk/doc.py 处理上传→chunk→embed→store 流程
- 飞书用户标识: open_id (ou_xxx), user_id (u_xxx), union_id (on_xxx) 三层

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Hermes Core Library 方案 | 独立项目，按需引入 hermes 核心，干净模块边界 |
| 中心化部署 | 团队共用一个飞书 bot 实例，简化运维 |
| Per-user SQLite 记忆 | 零运维，自然隔离路径，兼容 hermes FTS5 |
| 三层 Skills 加载 | 团队基线 + 个人定制，hash 防覆盖 |
| 内嵌 ragflow Dealer | 不依赖外部 ragflow 服务，减少网络依赖 |
| SQLite-vec 默认向量存储 | 与 memory 设计一致，零外部依赖 |
| FastAPI + Jinja2 + htmx | Web UI 无重型前端框架，降低复杂度 |
| TDD 流程 | 先测后写，目标整体覆盖率 ≥85% |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| - | - |

## Resources
- Hermes Agent: https://github.com/NousResearch/hermes-agent
- Hermes 文档: https://hermes-agent.nousresearch.com/docs/
- Ragflow: https://github.com/infiniflow/ragflow
- Agentskills.io: https://agentskills.io
- 飞书开放平台: https://open.feishu.cn/document/home/index
- 设计规格书: ../hermes-agent/docs/superpowers/specs/2026-06-10-hermes-org-design.md

## Visual/Browser Findings
- (none yet — backend project, no visual exploration needed)
