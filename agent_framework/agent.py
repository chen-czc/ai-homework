"""论文 Agent 编排器：负责任务调度，不负责具体业务实现。

核心理念：
- 技能做“单一能力”；
- Agent 做“流程编排”；
- payload 做“技能间数据传递”。

因此这里是一个真正的 Agent orchestration 层，而非硬编码翻译脚本。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .base import BaseSkill, SkillContext, SkillResult
from .registry import SkillRegistry
from .skills import register_default_skills


class ResearchPaperAgent:
    """可组合的论文处理 Agent。

    默认内置四类技能：解析、翻译、总结、对比。
    同时允许在运行时 `register_skill` 注入新能力。
    """

    def __init__(
        self,
        workspace_manager: Any,
        llm_client: Any,
        registry: Optional[SkillRegistry] = None,
        skill_model_map: Optional[Dict[str, str]] = None,
    ):
        # 1) 准备 logger，便于整个编排过程可观测
        self.logger = logging.getLogger(__name__)
        # 2) 统一构建技能上下文，避免每个技能重复传参
        self.context = SkillContext(
            workspace_manager=workspace_manager,
            llm_client=llm_client,
            logger=self.logger,
        )
        # 3) 注册中心可外部传入（便于测试或高级定制），否则使用默认实例
        self.registry = registry or SkillRegistry()
        # 额外提供一个“技能 -> 模型”静态映射，便于快速配置多模型执行
        self.skill_model_map = dict(skill_model_map or {})
        # 4) 挂载内置技能
        register_default_skills(self.registry)

    def register_skill(self, skill: BaseSkill) -> None:
        """运行时注册自定义技能（扩展点）。"""
        self.registry.register(skill)

    def run_skill(
        self,
        skill_name: str,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """执行单个技能。

        适用于你想按需调用某个能力，而不是跑完整 pipeline 的场景。
        """
        skill = self.registry.get(skill_name)
        return skill.run(self.context, paper_ids, payload=payload or {})

    def run_pipeline(
        self,
        paper_ids: List[str],
        pipeline: Optional[List[str]] = None,
        initial_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """按给定顺序执行技能 pipeline。

        默认策略：
        - 单篇：`pdf_parse -> translate -> summarize`
        - 多篇：在上面基础上自动追加 `compare`

        你也可以显式传入 `pipeline` 覆盖默认流程。
        """
        if not paper_ids:
            raise ValueError("paper_ids cannot be empty")

        # 显式复制，避免修改调用方传入的列表对象。
        # 关键约定：
        # - 若调用方显式传入 pipeline，则完全尊重调用方，不做强制追加；
        # - 若 pipeline 为 None，才使用默认策略。
        if pipeline is None:
            chosen_pipeline = ["pdf_parse", "translate", "summarize"]
            if len(paper_ids) > 1:
                chosen_pipeline.append("compare")
        else:
            chosen_pipeline = list(pipeline)

        # payload 是技能间共享状态容器，来自 initial_payload + 每个技能的 data
        payload = dict(initial_payload or {})
        payload["paper_ids"] = paper_ids
        execution_log: List[Dict[str, Any]] = []

        for skill_name in chosen_pipeline:
            # 每个技能执行前解析该技能应使用的模型，并通过 payload 传入技能层
            # 技能层读取 `_active_model` 后再传给 llm_client。
            step_payload = dict(payload)
            model_name = self._resolve_skill_model(skill_name, payload)
            step_payload["_active_model"] = model_name

            # 依次调度技能
            result = self.run_skill(skill_name, paper_ids, payload=step_payload)
            # 将当前技能输出并入 payload，供后续技能消费
            payload.update(result.data)
            # 保留审计日志：哪个技能处理了哪些论文，失败了哪些
            execution_log.append(
                {
                    "skill": skill_name,
                    "model": model_name,
                    "success": result.success,
                    "failed": result.failed,
                }
            )

        return {
            "pipeline": chosen_pipeline,
            "execution_log": execution_log,
            # 暴露最终 payload，便于上层应用继续使用中间结果
            "payload": payload,
        }

    def _resolve_skill_model(self, skill_name: str, payload: Dict[str, Any]) -> Optional[str]:
        """解析某个技能本轮应使用的模型。

        优先级（从高到低）：
        1) payload["_model_selector"] 动态选择器（可按复杂策略路由）
        2) payload["skill_model_map"] 临时映射
        3) agent 初始化时的 self.skill_model_map
        4) None（交给 llm_client 默认模型）
        """
        selector = payload.get("_model_selector")
        if selector is not None and hasattr(selector, "get_model_for_skill"):
            return selector.get_model_for_skill(skill_name)

        per_request_map = payload.get("skill_model_map")
        if isinstance(per_request_map, dict) and skill_name in per_request_map:
            return per_request_map[skill_name]

        return self.skill_model_map.get(skill_name)
