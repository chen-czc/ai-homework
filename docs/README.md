# Agent Framework（论文处理 Agent）

`agent_framework` 是“技能可插拔 + pipeline 可编排”的 Agent 框架，不是硬编码脚本。

## 设计目标

- 将能力拆分为独立 skill（解析、翻译、总结、对比）
- 将流程控制集中在 Agent 编排器
- 通过 payload 在技能之间传递中间结果
- 支持运行时注入/替换技能，方便持续扩展

## 内置技能

- `pdf_parse`: 解析 PDF 到 `paper_agent/papers/en/*.md`
- `translate`: 翻译到 `paper_agent/papers/zh/*.md`
- `summarize`: 单篇总结到 `paper_agent/papers/summary/*_summary.md`
- `compare`: 多论文对比到 `paper_agent/papers/compare/*_compare.md`

## 交互运行（推荐）

```bash
python -m agent_framework.examples.run_paper_agent
```

特点：

- 接受用户随机自然语言输入
- 自动做意图识别并动态构建 pipeline
- 若没有可用技能，自动回退到通用对话模型回答
- 支持不同技能/规划/对话使用不同模型

## pipeline 说明

详细流程见：
- [PIPELINE.md](/home/chen/homework/paper_agent_v1/agent_framework/PIPELINE.md)

## 部署文档

从 Conda 创建环境到运行与数据准备的完整步骤见：
- [DEPLOYMENT.md](/home/chen/homework/paper_agent_v1/agent_framework/DEPLOYMENT.md)

## 扩展 skill

1. 新建类并继承 `BaseSkill`
2. 实现 `name`、`description`、`run(...)`
3. 在 `skills/__init__.py` 注册，或运行时 `agent.register_skill(...)`

示例：

```python
from agent_framework.base import BaseSkill, SkillContext, SkillResult

class MySkill(BaseSkill):
    @property
    def name(self) -> str:
        return "my_skill"

    @property
    def description(self) -> str:
        return "my custom skill"

    def run(self, context: SkillContext, paper_ids, payload=None) -> SkillResult:
        return SkillResult(success=paper_ids, failed=[], data={"k": "v"})
```
