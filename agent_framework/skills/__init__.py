"""内置技能注册入口。

你可以把这里理解为"默认技能清单"：
- 新增技能类后，在 `register_default_skills` 注册即可被 Agent 发现；
- 如果想替换默认技能，可以在外部调用 `agent.register_skill(...)` 覆盖同名实现。
"""

from __future__ import annotations

from ..registry import SkillRegistry
from .compare import CompareSkill
from .pdf_parse import PdfParseSkill
from .summarize import SummarizeSkill
from .translate import TranslateSkill


def register_default_skills(registry: SkillRegistry) -> None:
    """注册内置技能。

    注意顺序不是执行顺序；真正执行顺序由 `ResearchPaperAgent.run_pipeline` 决定。
    """

    registry.register(PdfParseSkill())
    registry.register(TranslateSkill())
    registry.register(SummarizeSkill())
    registry.register(CompareSkill())


__all__ = [
    "PdfParseSkill",
    "TranslateSkill",
    "SummarizeSkill",
    "CompareSkill",
    "register_default_skills",
]
