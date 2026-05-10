# Paper Agent — 基于大语言模型的论文智能处理 Agent

通过 LLM 驱动意图识别和任务编排，实现论文的自动解析、翻译、总结和对比。用户以自然语言描述需求，Agent 自动完成后续处理。

## 快速开始

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
pip install -r requirements.txt
# 在 config.json 中填入 API 配置
# 将 PDF 放入 papers/pdf/ 目录
python run.py
```

## 项目结构

```
paper_agent_v1/
├── run.py                           # 程序入口
├── config.json                      # API 配置（base_url、model、api_key）
├── requirements.txt                 # Python 依赖
│
├── agent_framework/                 # 核心框架
│   ├── __init__.py                  # 公共接口导出
│   ├── base.py                      # 抽象基类：BaseSkill、SkillContext、SkillResult
│   ├── registry.py                  # 技能注册中心
│   ├── agent.py                     # Agent 编排器（pipeline 调度）
│   ├── runtime.py                   # 意图路由（IntentRouter）+ 模型选择（ModelSelector）
│   ├── llm_client.py                # LLM 通信客户端
│   ├── workspace_manager.py         # 文件系统管理 + 论文状态账本
│   ├── memory.py                    # 对话记忆（双层压缩 + 持久化）
│   ├── utils.py                     # 公共工具（split_into_batches）
│   ├── skills/                      # 内置技能
│   │   ├── __init__.py              # 默认技能注册入口
│   │   ├── pdf_parse.py             # PDF 解析
│   │   ├── translate.py             # 论文翻译
│   │   ├── summarize.py             # 结构化摘要
│   │   └── compare.py               # 多论文对比
│   └── examples/
│       └── run_paper_agent.py       # 交互式运行主逻辑
│
├── papers/                          # 工作区（运行时自动创建）
│   ├── pdf/                         # 原始 PDF 文件
│   ├── en/                          # 解析后的英文 Markdown
│   ├── zh/                          # 翻译后的中文 Markdown
│   ├── summary/                     # 结构化摘要
│   ├── compare/                     # 对比报告
│   ├── glossary/                    # 术语表缓存
│   └── tmp/                         # 临时文件
│
├── llm_dialogue_logs/               # 日志 + 记忆持久化
│   ├── chat_YYYYMMDD.log            # 每日对话日志
│   ├── memory_state.json            # 对话记忆快照
│   └── memory_operations.log        # 记忆操作审计
│
├── test_llm.py                      # LLM 连通性测试
├── test_translate.py                # 多模型翻译对比测试
├── test_evaluate.py                 # 翻译与总结质量评估
├── test_benchmark.py                # 技能处理耗时基准测试
│
└── docs/                            # 文档
    ├── README.md                    # 本文件
    ├── PIPELINE.md                  # Pipeline 流程说明
    └── DEPLOYMENT.md                # 部署指南
```

## 文件说明

### 入口与配置

| 文件 | 说明 |
|---|---|
| `run.py` | 程序入口，调用 `run_paper_agent.py` 的 `main()` |
| `config.json` | LLM API 配置（base_url、model、api_key、timeout），已加入 `.gitignore` |

### 框架核心（agent_framework/）

**base.py — 抽象基类**
- `BaseSkill`：技能基类，定义 `name`、`description`、`run()` 三个接口
- `SkillContext`：运行时上下文，包含 workspace_manager、llm_client、logger
- `SkillResult`：统一返回结构，包含 success（成功的论文）、failed（失败的论文）、data（输出数据）

**registry.py — 技能注册中心**
- `SkillRegistry`：按名称管理技能实例，支持注册、查找、列举
- Agent 通过字符串名称调度技能，避免硬编码 if/else

**agent.py — Agent 编排器**
- `ResearchPaperAgent`：按 pipeline 顺序调度技能
- 技能间通过 payload 字典传递数据（前置技能的输出自动合并，供后续技能读取）
- 支持运行时 `register_skill()` 注入自定义技能
- `_resolve_skill_model()`：按优先级解析各技能使用的模型

**runtime.py — 意图路由 + 模型选择**
- `IntentRouter`：通过 LLM 将用户自然语言转换为结构化的 RouteDecision（mode、pipeline、paper_ids、user_instruction）
- `ModelSelector`：按职责分配不同模型（planner/chat/各技能独立配置）
- `RouteDecision`：路由结果数据类

**llm_client.py — LLM 通信客户端**
- `LLMClient`：兼容 OpenAI 接口格式的通信层，支持远程 API 和本地 Ollama
- `LLMConfig`：连接配置（base_url、model、api_key、timeout 等）
- 内置指数退避重试（2s→4s→8s）、requests.Session 连接复用、请求响应日志记录
- 提供 `chat()`、`translate()`、`polish()`、`summarize()` 四个调用接口

**workspace_manager.py — 文件系统管理**
- `WorkspaceManager`：管理 papers/ 目录下的所有子目录
- 维护论文状态账本（ledger），记录每篇论文有哪些文件（PDF、英文、中文、摘要、术语表）
- 提供标准化的路径获取方法（如 `get_en_md_path()`、`get_zh_md_path()`）

**memory.py — 对话记忆**
- `ConversationMemory`：双层记忆架构（摘要层 + 近期层）
- 超过上限的旧对话由 LLM 压缩为摘要，近期轮次保留完整原文
- 持久化到 `memory_state.json`，重启自动加载
- 操作审计记录到 `memory_operations.log`

**utils.py — 公共工具**
- `split_into_batches()`：将段落列表均匀分成指定批次数，供 translate 和 summarize 共用

**skills/ — 内置技能**

| 技能 | 文件 | 输入 | 输出 | 说明 |
|---|---|---|---|---|
| pdf_parse | pdf_parse.py | `papers/pdf/*.pdf` | `papers/en/*.md` | pypdf 提取 + LLM 结构化清洗 |
| translate | translate.py | `papers/en/*.md` | `papers/zh/*.md` | 术语表生成 + 分批翻译 + 滑动上下文 |
| summarize | summarize.py | `papers/zh/*.md` 或 `en/*.md` | `papers/summary/*_summary.md` | 段落分批 + 结构化提示词 + 多批融合 |
| compare | compare.py | 多篇论文摘要 | `papers/compare/*_compare.md` | 多篇对比报告（至少 2 篇） |

**examples/run_paper_agent.py — 交互式主逻辑**
- 初始化所有组件（workspace、llm_client、agent、router、memory）
- 主循环：接收用户输入 → 意图路由 → 技能执行/对话回退 → 记录记忆

### 测试文件

| 文件 | 说明 |
|---|---|
| `test_llm.py` | 验证 LLM 服务连通性 |
| `test_translate.py` | 用 8 个 GLM 模型分别翻译同一篇论文，由 glm-5.1 统一打分对比 |
| `test_evaluate.py` | 以导师视角评估指定论文的翻译和总结质量（5 维度评分） |
| `test_benchmark.py` | 对三个技能做多次耗时测试，输出平均耗时和论文统计信息 |

### 文档（docs/）

| 文件 | 说明 |
|---|---|
| `PIPELINE.md` | 从用户输入到最终输出的完整流程说明 |
| `DEPLOYMENT.md` | 环境搭建、配置、启动的完整部署指南 |
