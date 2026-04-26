"""agent_framework 的核心抽象定义。

这个文件定义了三件最重要的事：
1) `SkillResult`：技能执行后的统一返回结构（便于编排器串联）；
2) `SkillContext`：运行时上下文（统一注入 workspace / llm / logger）；
3) `BaseSkill`：所有技能必须实现的接口契约。

通过这三个抽象，Agent 可以做到“同一编排器调度不同技能”，
而不是把 PDF 解析、翻译、总结、对比硬编码在一个大函数里。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SkillResult:
    """技能统一返回对象。

    设计目的：
    - `success`：记录成功处理的 paper_id；
    - `failed`：记录失败项和错误原因，避免“一个失败导致全部中断”；
    - `data`：技能产出的结构化结果（例如路径映射），供后续技能复用。

    `data` 是 pipeline 串联的关键：前置技能把结果写入 data，
    后续技能通过 payload 读取，形成可扩展的数据流。
    """

    success: List[str] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillContext:
    """技能执行时共享的运行上下文。

    这里放“稳定基础设施对象”，而不是业务数据：
    - workspace_manager：负责读写论文文件与目录
    - llm_client：负责调用大模型
    - logger：负责统一日志输出
    """

    workspace_manager: Any
    llm_client: Any
    logger: Any


class BaseSkill(ABC):
    """所有技能的抽象基类。

    每个技能都必须具备：
    - 可发现的名字 (`name`)
    - 可说明的描述 (`description`)
    - 可调度的执行入口 (`run`)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """技能唯一名称（由注册中心用于索引）。"""

    @property
    @abstractmethod
    def description(self) -> str:
        """技能人类可读描述（用于文档、CLI、调试输出）。"""

    @abstractmethod
    def run(
        self,
        context: SkillContext,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """执行技能并返回标准结构。

        Args:
            context: 基础设施上下文（workspace / llm / logger）
            paper_ids: 本轮要处理的论文 ID 列表
            payload: pipeline 级共享字典，来自前序技能的 data 汇总
        Returns:
            SkillResult: 标准化结果对象
        """
