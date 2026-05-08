# Pipeline 设计说明（启动到输入到输出的完整流程）

本文档描述的是"Agent 运行时 pipeline"，不是固定死的翻译流程。
目标是支持用户按需执行：只翻译、只总结、只对比，或任意组合。

## 1. 总体阶段

完整 pipeline 拆成 6 个阶段：

1. 程序启动（Bootstrap）
2. 基础设施初始化（Init）
3. 用户输入采集（Input）
4. 意图识别与技能路由（Route）
5. 技能编排执行（Execute）
6. 结果汇总与输出（Output）

## 2. 启动与初始化阶段（Bootstrap + Init）

程序启动后先做这些事情：

1. 初始化日志系统（统一追踪执行链路）
2. 初始化 `WorkspaceManager`
3. 初始化 `LLMClient`
4. 初始化 `ResearchPaperAgent`
5. 加载默认技能注册表（`pdf_parse / translate / summarize / compare`）
6. 执行健康检查（如 LLM 连通性）

对应初始化产物：

- 运行上下文：`SkillContext(workspace_manager, llm_client, logger)`
- 可调度技能集合：`registry.list_names()`

## 3. 用户输入阶段（Input）

推荐输入结构（CLI 或 API 均可）：

```json
{
  "paper_ids": ["paperA", "paperB"],
  "user_goal": "请比较这两篇论文并给总结",
  "options": {
    "need_translation": false,
    "output_lang": "zh"
  }
}
```

最低必需字段：

- `paper_ids`: 论文 ID 列表
- `user_goal`: 用户目标（自然语言或命令）

## 4. 意图识别与技能路由（Route）

### 4.1 识别用户需求

可用两种方式：

- 规则路由（关键词）
- LLM 路由（让模型先判断目标技能）

建议先规则，后 LLM 兜底。

当前实现位置：

- 路由器：`agent_framework/runtime.py` 中的 `IntentRouter`
- 规划模型：`ModelSelector.get_model_for_planner()`

### 4.2 典型路由规则

- 命中"翻译" -> 目标技能包含 `translate`
- 命中"总结/摘要" -> 目标技能包含 `summarize`
- 命中"对比/比较" -> 目标技能包含 `compare`
- 命中"解析 PDF/抽取文本" -> 目标技能包含 `pdf_parse`

### 4.3 依赖补全（关键）

用户只说"翻译"时，若缺英文稿，需要自动补 `pdf_parse`。
用户只说"对比"时，若无 summary，可自动补 `summarize`（技能内已支持回退生成）。

依赖补全示例：

- 用户目标：`只翻译 paperA`
  路由结果：`["translate"]`
  依赖检查后：`["pdf_parse", "translate"]`（仅在缺 en 文件时补 parse）

- 用户目标：`只总结 paperA`
  路由结果：`["summarize"]`
  依赖检查后：`["summarize"]`（有 zh/en 任一即可，不强制翻译）

- 用户目标：`比较 paperA 和 paperB`
  路由结果：`["compare"]`
  依赖检查后：`["compare"]` 或 `["summarize", "compare"]`（按你策略）

### 4.4 无可用技能时的回退策略

如果发生以下任一情况：

- 未识别到任何技能意图
- 技能意图存在但缺少必要 paper_id
- 技能依赖无法满足（例如 compare 只有 1 篇论文）

则进入 `chat fallback`：

- 不执行 skill
- 使用通用对话模型直接回答用户问题
- 同时把回退原因作为上下文传给 LLM，提升回答针对性

## 5. 编排执行阶段（Execute）

一旦得到最终 pipeline，交给 Agent 执行：

```python
result = agent.run_pipeline(
    paper_ids=paper_ids,
    pipeline=dynamic_pipeline,
    initial_payload={"user_goal": user_goal}
)
```

执行期数据流规则：

- 每个 skill 返回 `SkillResult`
- `SkillResult.data` 自动 merge 到 `payload`
- 后续 skill 从 `payload` 消费前序产物

示例数据流：

1. `pdf_parse` 产出 `parsed_paths`
2. `translate` 产出 `zh_paths`
3. `summarize` 产出 `summary_paths`
4. `compare` 消费 `summary_paths`，产出 `comparison_path`

## 6. 输出阶段（Output）

最终输出包含三层信息：

1. 实际执行的 pipeline
2. 每个技能的成功/失败日志
3. 最终产物路径（在 `payload` 中）

并且执行日志会包含每个技能本轮使用的模型名（便于审计多模型策略）。

返回结构示例：

```json
{
  "pipeline": ["summarize"],
  "execution_log": [
    {"skill": "summarize", "success": ["paperA"], "failed": []}
  ],
  "payload": {
    "paper_ids": ["paperA"],
    "summary_paths": {
      "paperA": "paper_agent/papers/summary/paperA_summary.md"
    }
  }
}
```

## 7. 从"固定流程"升级到"动态 Agent"的关键点

要点只有三条：

1. 把用户输入和技能选择解耦（不默认绑定 translate）
2. 增加路由层（intent -> pipeline）
3. 增加依赖补全层（pipeline -> executable pipeline）
4. 增加模型路由层（planner/chat/skill 使用不同模型）

这样用户说"只翻译"就只跑翻译链路，用户说"只总结"就只跑总结链路。

## 8. 建议的主循环伪代码

```python
def main_loop():
    init_logger()
    workspace = WorkspaceManager(...)
    llm = LLMClient(...)
    model_selector = ModelSelector(...)
    agent = ResearchPaperAgent(workspace, llm, skill_model_map=model_selector.skill_model_map)
    router = IntentRouter(workspace, llm, model_selector=model_selector)

    while True:
        user_input = get_user_input()  # paper_ids + user_goal + options
        if user_input.exit:
            break

        decision = router.route(user_input.user_goal)
        if decision.mode != "skills":
            answer = llm.chat(..., model=model_selector.get_model_for_chat())
            print(answer)
            continue

        result = agent.run_pipeline(
            paper_ids=decision.paper_ids,
            pipeline=decision.pipeline,
            initial_payload={"_model_selector": model_selector}
        )
        print_result(result)
```

这套结构才是"面向 Agent 的端到端 pipeline"。
