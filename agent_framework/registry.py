"""技能注册中心：负责技能的注册、发现与解析。"""

from __future__ import annotations

from typing import Dict, Iterable

from .base import BaseSkill


class SkillRegistry:
    """按技能名管理技能实例。

    设计意图：
    - 让 Agent 通过字符串名字调度技能，而不是写死 if/else；
    - 便于运行时动态扩展（register 自定义技能）；
    - 统一"技能是否存在"的检查逻辑。
    """

    def __init__(self):
        # key: skill.name, value: skill instance
        self._skills: Dict[str, BaseSkill] = {}

    def register(self, skill: BaseSkill) -> None:
        """注册技能。

        若同名技能重复注册，后者会覆盖前者。
        这个行为可用于"替换默认实现"为定制实现。
        """
        self._skills[skill.name] = skill

    def get(self, skill_name: str) -> BaseSkill:
        """按名称获取技能，不存在则抛出可读错误。"""
        if skill_name not in self._skills:
            available = ", ".join(sorted(self._skills))
            raise KeyError(f"Skill '{skill_name}' not found. Available: [{available}]")
        return self._skills[skill_name]

    def has(self, skill_name: str) -> bool:
        """判断某个技能是否已注册。"""
        return skill_name in self._skills

    def list_names(self) -> Iterable[str]:
        """返回已注册技能名列表（排序后，便于稳定展示）。"""
        return sorted(self._skills.keys())
