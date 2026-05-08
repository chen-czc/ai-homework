"""对外导出的 agent_framework 公共接口。

外部模块通常只需要从这里 import：
- `ResearchPaperAgent`：编排入口
- `BaseSkill`：自定义技能基类
- `SkillContext` / `SkillResult`：技能接口约定
- `SkillRegistry`：高级场景下的手动注册中心
- `ConversationMemory`：对话记忆管理器
"""

from .agent import ResearchPaperAgent
from .base import BaseSkill, SkillContext, SkillResult
from .memory import ConversationMemory
from .registry import SkillRegistry
from .runtime import IntentRouter, ModelSelector, RouteDecision

__all__ = [
    "ResearchPaperAgent",
    "BaseSkill",
    "SkillContext",
    "SkillResult",
    "SkillRegistry",
    "ConversationMemory",
    "IntentRouter",
    "ModelSelector",
    "RouteDecision",
]
