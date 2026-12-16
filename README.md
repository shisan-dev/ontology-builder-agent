# OntologyBuilder Agent — 可执行本体构建智能体

> 轻量化原生 ReAct Loop + 混合检索（BM25 + Embedding RRF）+ 细粒度原子工具集 & 标准 FastMCP 的可执行本体构建智能体（零重型 Agent 框架依赖）。

## 模块化目录结构

```text
ontology-builder-agent/
├── ontology_builder/
│   ├── core/          # 【领域内核】三层可执行本体 IR (Pydantic v2) · 静态路径与权威绑定 Lint · 零LLM归属图推导 · SQLite 沙箱
│   ├── retrieval/     # 【检索与解析】PDF/MD/TXT/JSON/.py(AST) 多格式接入 · 混合检索 (BM25 + Embedding RRF)
│   ├── memory/        # 【记忆存储】SQLite 项目持久化 · 多轮对话历史 · 跨项目建模经验
│   ├── context/       # 【上下文管理】三区隔离（紧凑本体摘要 + 按需召回 SOP + 滑动窗口）+ 长轨迹早期工具输出自动压缩
│   ├── tools/         # 【细粒度原子工具】13 个标准化建模/删改/校验/归属校准/沙箱验证工具 + OpenAI JSON Schema 容错分发器
│   ├── agent/         # 【原生编排层】轻量手写 ReAct Loop (~210行) + 精确 Token 统计 + Keychain/环境变量密钥读取
│   ├── harness/       # 【轻量护栏与评测】Provenance / Loop / MonotonicDrift 护栏 + 确定性本体质量指标
│   ├── mcp/           # 【协议层】官方 FastMCP Server（stdio 标准暴露）
│   └── web/           # 【极简界面】FastAPI + 极简悬浮胶囊交互界面（零内置假模板，直接上传资料使用）
├── Makefile           # 快捷启动与测试命令
├── pyproject.toml     # 轻量依赖（仅 fastapi, pydantic, openai, pypdf, mcp）
└── tests/             # 分层单元与集成测试
```

## 快速启动

```bash
cd ontology-builder-agent

# 启动极简 Web 工作台（http://127.0.0.1:8782）
make web

# 运行全部单元测试
make test

# 启动标准 stdio MCP Server
make mcp
```
