# Paper Agent V1 — 论文智能处理 Agent

基于"技能可插拔 + pipeline 可编排"架构的论文处理 Agent，通过 LLM 驱动意图识别和任务编排，实现论文的自动解析、翻译、总结和对比。

## 架构概览

```
用户自然语言输入
       │
       ▼
  ┌─────────────────────────────────┐
  │    IntentRouter (Planner Agent)  │
  │    LLM 意图识别 + pipeline 编排  │
  │    注入对话记忆 + 论文状态上下文   │
  └──────────────┬──────────────────┘
                 │ RouteDecision
       ┌─────────┴──────────┐
       ▼                    ▼
  ┌─────────┐         ┌──────────────────┐
  │  Skills  │         │  ChatFallback    │
  │  Pipeline │         │  通用对话回退     │
  └────┬─────┘         └──────────────────┘
       │
       ▼
  ┌──────────────────────────────────────┐
  │  ResearchPaperAgent (Executor Agent)  │
  │  按 pipeline 顺序调度技能              │
  │  payload 在技能间传递中间结果           │
  └──────────────────────────────────────┘
       │
       ▼
  ┌───┬────────┬──────────┬────────┐
  │pdf│translate│summarize │compare │   ← 四个内置 Skill
  │parse│        │          │        │
  └───┴────────┴──────────┴────────┘
```

## 项目结构

```
paper_agent_v1/
├── config.json                      # API 配置（base_url、model、api_key）
├── run.py                           # 入口文件
├── requirements.txt                 # Python 依赖
├── agent_framework/
│   ├── __init__.py                  # 公共接口导出
│   ├── base.py                      # 核心抽象：BaseSkill、SkillContext、SkillResult
│   ├── registry.py                  # 技能注册中心
│   ├── agent.py                     # Agent 编排器（pipeline 调度）
│   ├── runtime.py                   # IntentRouter、ModelSelector、RouteDecision
│   ├── llm_client.py                # LLM 通信客户端（chat/translate/summarize）
│   ├── workspace_manager.py         # 文件系统管理 + 论文状态账本
│   ├── memory.py                    # 对话记忆（双层压缩 + 持久化）
│   ├── utils.py                     # 公共工具（split_into_batches）
│   ├── skills/
│   │   ├── __init__.py              # 默认技能注册入口
│   │   ├── pdf_parse.py             # PDF 解析 → 英文 Markdown
│   │   ├── translate.py             # 英文 → 中文翻译（分批 + 术语表）
│   │   ├── summarize.py             # 结构化摘要（方法动机 + 方法设计 + 实验 + 总结）
│   │   └── compare.py               # 多论文对比报告
│   └── examples/
│       └── run_paper_agent.py       # 交互式运行入口
├── papers/                          # 工作区（自动创建子目录）
│   ├── pdf/                         # 原始 PDF 文件
│   ├── en/                          # 解析后的英文 Markdown
│   ├── zh/                          # 翻译后的中文 Markdown
│   ├── summary/                     # 结构化摘要
│   ├── compare/                     # 对比报告
│   ├── glossary/                    # 术语表缓存
│   └── tmp/                         # 临时文件
├── llm_dialogue_logs/               # LLM 对话日志 + 记忆持久化
│   ├── chat_YYYYMMDD.log            # 每日对话日志
│   ├── memory_state.json            # 对话记忆快照
│   └── memory_operations.log        # 记忆操作审计日志
└── docs/                            # 文档
```

## 核心设计

### 1. Agent 编排

- **IntentRouter**：LLM 统一做意图识别和 pipeline 编排，理解自然语言并输出结构化决策（mode、pipeline、paper_ids、user_instruction）
- **ResearchPaperAgent**：按 pipeline 顺序调度技能，通过 payload 在技能间传递数据
- **user_instruction**：用户的具体要求（如"方法设计部分详细写"）从路由层穿透到每个 Skill 的提示词

### 2. 对话记忆

- 双层架构：summary（旧轮次压缩摘要）+ recent_rounds（最近 N 轮完整对话）
- 持久化到 `llm_dialogue_logs/memory_state.json`，重启自动加载
- 超过上限时自动调用 LLM 压缩旧轮次，压缩失败自动回退
- 操作审计日志记录每次增加/压缩/加载事件

### 3. 多模型路由

`ModelSelector` 支持按职责分配不同模型：
- `planner_model`：意图识别
- `chat_model`：通用对话 + 记忆压缩
- `skill_model_map`：按技能单独指定（如翻译用轻量模型、总结用强模型）

### 4. 技能体系

每个 Skill 继承 `BaseSkill`，返回标准 `SkillResult`，可独立调用或组合编排。支持运行时 `register_skill()` 注入自定义技能。

## 内置技能

| 技能 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `pdf_parse` | `papers/pdf/*.pdf` | `papers/en/*.md` | pypdf 提取文本 + LLM 结构化筛选 |
| `translate` | `papers/en/*.md` | `papers/zh/*.md` | 分批翻译 + 术语表 + 滑动上下文 |
| `summarize` | `papers/zh/*.md` 或 `en/*.md` | `papers/summary/*_summary.md` | 段落级分批 + 结构化提示词 |
| `compare` | 多篇论文摘要 | `papers/compare/*_compare.md` | 多篇论文系统对比报告 |

## 详细文档

- [PIPELINE.md](PIPELINE.md) — Pipeline 完整流程说明
- [DEPLOYMENT.md](DEPLOYMENT.md) — 环境搭建与部署指南

## 快速开始

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
pip install -r requirements.txt

# 在 config.json 中填入 API 配置
# 将 PDF 放入 papers/pdf/ 目录

python run.py
```

## 扩展 Skill

```python
from agent_framework.base import BaseSkill, SkillContext, SkillResult

class KeywordSkill(BaseSkill):
    @property
    def name(self) -> str:
        return "keyword_extract"

    @property
    def description(self) -> str:
        return "Extract keywords from a paper"

    def run(self, context: SkillContext, paper_ids, payload=None) -> SkillResult:
        payload = payload or {}
        user_instruction = payload.get("user_instruction", "")
        # ... 调用 LLM 提取关键词
        return SkillResult(success=paper_ids, data={"keywords": {...}})
```

注册方式：
```python
# 方式一：在 skills/__init__.py 中注册（内置）
registry.register(KeywordSkill())

# 方式二：运行时注册（动态）
agent.register_skill(KeywordSkill())
```
