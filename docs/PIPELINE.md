# Pipeline 设计说明

本文档描述从用户输入到最终输出的完整运行流程。

## 1. 总体阶段

```
程序启动 → 基础设施初始化 → 用户输入 → 意图路由 → 技能执行 → 结果输出
                                                      ↑
                                                 对话记忆参与
```

共 6 个阶段：

1. 程序启动（Bootstrap）
2. 基础设施初始化（Init）
3. 用户输入采集（Input）
4. 意图识别与 pipeline 编排（Route）
5. 技能编排执行（Execute）
6. 结果输出与记忆记录（Output）

## 2. 启动与初始化

启动后依次初始化：

```
WorkspaceManager("papers")     → 扫描工作区，构建论文状态账本
LLMClient(config)              → 建立通信会话（Session 复用）
ResearchPaperAgent(...)        → 注册默认技能（pdf_parse / translate / summarize / compare）
IntentRouter(...)              → 初始化 LLM 路由器 + ModelSelector
ConversationMemory(...)        → 从 memory_state.json 加载历史记忆
```

初始化产物：
- `SkillContext`：统一注入 workspace / llm / logger
- `SkillRegistry`：可调度技能集合
- `ConversationMemory`：对话记忆（含历史摘要 + 近期轮次）

## 3. 用户输入阶段

程序进入交互式主循环，接受自然语言输入。

```text
用户> 总结 lewm，方法设计部分写详细一点
```

主循环内置异常保护：LLM 超时或网络错误不会导致程序崩溃，打印错误后继续等待下一轮输入。

## 4. 意图识别与 pipeline 编排（核心）

### 4.1 流程

```
用户输入
    │
    ├── WorkspaceManager.refresh_ledger()     → 刷新论文状态
    ├── _build_paper_status()                 → 构建论文文件状态描述
    ├── memory.get_context_messages()         → 获取对话历史上下文
    │
    ▼
  LLM Planner
  （注入：技能说明 + 依赖关系 + 论文状态 + 对话记忆）
    │
    ▼
  RouteDecision {
    mode: "skills" | "chat"
    pipeline: ["pdf_parse", "translate", ...]
    paper_ids: ["lewm"]
    user_instruction: "方法设计部分写详细一点"
    reason: "用户要求总结论文"
  }
```

### 4.2 Planner 提示词结构

Planner 的 system prompt 包含以下信息：
- **可用技能**：4 个技能的名称、输入输出说明
- **技能依赖关系**：translate 依赖 pdf_parse、compare 依赖 summarize
- **当前论文状态**：每篇论文有哪些文件（PDF、英文MD、中文MD、摘要）
- **已知论文 ID**：限定 paper_ids 不可编造
- **输出格式**：要求 LLM 严格输出 JSON（mode、pipeline、paper_ids、user_instruction、reason）

### 4.3 对话记忆的参与

历史对话通过 `memory.get_context_messages()` 注入 Planner 的 messages：
- LLM 能理解"上一篇"、"再翻译一下"等指代
- 知道之前执行过什么操作，避免重复执行

### 4.4 无技能匹配时的回退

以下情况回退到 ChatFallback：
- LLM 判断 mode="chat"（闲聊、概念解释）
- pipeline 为空
- paper_ids 为空

ChatFallback 同样注入对话记忆，保持上下文连贯。

## 5. 技能编排执行

### 5.1 Pipeline 执行流程

```python
result = agent.run_pipeline(
    paper_ids=decision.paper_ids,
    pipeline=decision.pipeline,
    initial_payload={
        "_model_selector": model_selector,
        "user_goal": user_text,
        "route_reason": decision.reason,
        "user_instruction": decision.user_instruction,  # 用户具体要求
    },
)
```

### 5.2 技能间数据流

每个技能返回 `SkillResult`，其 `data` 字段自动 merge 到 `payload`，供后续技能消费：

```
payload 初始: { user_instruction, _model_selector, ... }
    │
    ├── pdf_parse → payload += { parsed_paths: {paper_id: "en/xxx.md"} }
    │
    ├── translate → payload += { zh_paths: {paper_id: "zh/xxx.md"} }
    │
    ├── summarize → payload += { summary_paths: {paper_id: "summary/xxx_summary.md"} }
    │
    └── compare → payload += { comparison_path: "compare/a__b_compare.md" }
```

### 5.3 user_instruction 的传递

每个 Skill 从 `payload` 中读取 `user_instruction`，追加到发给 LLM 的提示词末尾：

```python
user_instruction = payload.get("user_instruction", "")
if user_instruction:
    system_prompt += f"\n\n用户附加要求：{user_instruction}"
```

这使得用户的具体偏好能影响每个技能的执行行为。

### 5.4 模型路由

每个技能执行前，Agent 通过 `ModelSelector` 解析该技能应使用的模型：

```python
model_name = self._resolve_skill_model(skill_name, payload)
step_payload["_active_model"] = model_name
```

优先级：payload 动态选择器 > payload 临时映射 > Agent 初始化映射 > llm_client 默认模型。

## 6. 结果输出与记忆记录

### 6.1 终端输出

执行完成后打印：
- 实际执行的 pipeline
- 每个技能的模型、成功/失败列表
- 输出文件路径

### 6.2 记忆记录

每轮交互结束后，将用户输入和助手回复记录到对话记忆：

- **Skills 模式**：将执行结果压缩为简短描述（"已执行: parse → translate → summarize"）作为 assistant 回复
- **Chat 模式**：直接记录 LLM 的回复

### 6.3 返回结构

```json
{
  "pipeline": ["pdf_parse", "translate", "summarize"],
  "execution_log": [
    {"skill": "pdf_parse", "model": "glm-5.1", "success": ["lewm"], "failed": []},
    {"skill": "translate", "model": "glm-4.7-flash", "success": ["lewm"], "failed": []},
    {"skill": "summarize", "model": "glm-5.1", "success": ["lewm"], "failed": []}
  ],
  "payload": {
    "paper_ids": ["lewm"],
    "parsed_paths": {"lewm": "papers/en/lewm.md"},
    "zh_paths": {"lewm": "papers/zh/lewm.md"},
    "summary_paths": {"lewm": "papers/summary/lewm_summary.md"}
  }
}
```

## 7. 对话记忆机制

```
┌──────────────────────────────────────┐
│  summary (摘要层)                     │  超过 N 轮的历史被 LLM 压缩为摘要
├──────────────────────────────────────┤
│  recent_rounds[0]  (user + assistant) │  最近 N 轮完整对话原文
│  recent_rounds[1]                     │
│  ...                                  │
│  recent_rounds[N-1]                   │
└──────────────────────────────────────┘

持久化文件：
- memory_state.json    → 当前记忆快照（重启可恢复）
- memory_operations.log → 操作审计（add/compress/load/clear）
```

- 新增轮次时自动检查上限，超出则压缩最旧的一半轮次
- 压缩失败自动回退（把旧轮次放回去，避免丢失）
- 压缩使用独立的 `compress_model`，不占用技能模型

## 8. 典型交互示例

```
用户> 翻译 lewm
  → Pipeline: pdf_parse → translate
  → user_instruction: ""
  → 自动补齐 pdf_parse（如果缺少英文稿）

用户> 总结 lewm，重点分析方法创新点
  → Pipeline: summarize
  → user_instruction: "重点分析方法创新点"
  → SummarizeSkill 追加要求到提示词

用户> 之前翻译的那篇帮我总结一下
  → 记忆中有"翻译 lewm"的历史
  → Planner 识别出"之前翻译的那篇"是 lewm
  → Pipeline: summarize
  → user_instruction: ""

用户> diffusion model 是什么
  → mode: chat（无技能匹配）
  → ChatFallback 直接回答，注入对话记忆
```
