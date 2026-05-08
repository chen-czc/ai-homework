"""Agent 运行时组件：模型路由 + 意图路由。

这个模块将"用户输入理解"与"技能执行编排"解耦，形成两个逻辑 Agent：

1) Planner Agent（规划代理）
   - 职责：理解用户自然语言目标，决定要用哪些技能（pipeline）
   - 手段：LLM 统一处理，输出结构化 JSON

2) Executor Agent（执行代理）
   - 职责：按 pipeline 调用技能并产出文件
   - 手段：`ResearchPaperAgent.run_pipeline(...)`
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RouteDecision:
    """意图路由结果。"""

    mode: str  # "skills" | "chat"
    pipeline: List[str] = field(default_factory=list)
    paper_ids: List[str] = field(default_factory=list)
    reason: str = ""
    user_instruction: str = ""


class ModelSelector:
    """模型选择器：按"规划/对话/技能"三个层次分配模型。"""

    def __init__(
        self,
        planner_model: Optional[str] = None,
        chat_model: Optional[str] = None,
        default_skill_model: Optional[str] = None,
        skill_model_map: Optional[Dict[str, str]] = None,
    ):
        self.planner_model = planner_model
        self.chat_model = chat_model
        self.default_skill_model = default_skill_model
        self.skill_model_map = dict(skill_model_map or {})

    def get_model_for_planner(self) -> Optional[str]:
        return self.planner_model

    def get_model_for_chat(self) -> Optional[str]:
        return self.chat_model

    def get_model_for_skill(self, skill_name: str) -> Optional[str]:
        return self.skill_model_map.get(skill_name, self.default_skill_model)


class IntentRouter:
    """意图路由器：通过 LLM 将用户自然语言转换为可执行 pipeline。"""

    SUPPORTED_SKILLS = ["pdf_parse", "translate", "summarize", "compare"]

    def __init__(
        self,
        workspace_manager: Any,
        llm_client: Any,
        model_selector: Optional[ModelSelector] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.workspace_manager = workspace_manager
        self.llm_client = llm_client
        self.model_selector = model_selector or ModelSelector()
        self.logger = logger or logging.getLogger(__name__)

    def route(
        self,
        user_text: str,
        memory_context: Optional[List[Dict[str, str]]] = None,
    ) -> RouteDecision:
        """主入口：接收自然语言输入，通过 LLM 输出路由决策。"""
        clean_text = user_text.strip()
        if not clean_text:
            return RouteDecision(mode="chat", reason="empty_input")

        self.workspace_manager.refresh_ledger()
        known_paper_ids = [p["paper_id"] for p in self.workspace_manager.get_ledger()]

        # 构建论文状态上下文，供 LLM 理解当前工作区情况
        paper_status = self._build_paper_status()

        decision = self._route_by_llm(clean_text, known_paper_ids, paper_status, memory_context)
        return decision

    def _route_by_llm(
        self,
        user_text: str,
        known_paper_ids: List[str],
        paper_status: str,
        memory_context: Optional[List[Dict[str, str]]] = None,
    ) -> RouteDecision:
        """通过 LLM 一次性完成意图识别和 pipeline 编排。"""
        system_prompt = self._build_planner_prompt(known_paper_ids, paper_status)

        context_msgs = memory_context or []
        messages = [
            {"role": "system", "content": system_prompt},
            *context_msgs,
            {"role": "user", "content": user_text},
        ]

        try:
            content = self.llm_client.chat(
                messages,
                temperature=0.0,
                model=self.model_selector.get_model_for_planner(),
            )
            payload = self._safe_load_json(content)
            return self._parse_llm_decision(payload)
        except Exception as exc:
            self.logger.warning("LLM intent routing failed: %s", exc)
            return RouteDecision(mode="chat", reason=f"llm_routing_failed: {exc}")

    def _build_planner_prompt(
        self,
        known_paper_ids: List[str],
        paper_status: str,
    ) -> str:
        """构建规划代理的 system prompt。"""
        return (
            "你是一个论文处理 Agent 的规划模块。你的任务是理解用户意图，"
            "决定执行哪些技能（pipeline），以及涉及哪些论文。\n\n"

            "## 可用技能\n"
            "1. **pdf_parse**: 将 PDF 解析为英文 Markdown（输入：pdf 文件，输出：en/*.md）\n"
            "2. **translate**: 将英文 Markdown 翻译为中文（输入：en/*.md，输出：zh/*.md）\n"
            "3. **summarize**: 生成论文结构化摘要（输入：en/*.md 或 zh/*.md，输出：summary/*.md）\n"
            "4. **compare**: 多篇论文对比分析（输入：多篇论文的摘要，输出：compare/*.md）\n\n"

            "## 技能依赖关系\n"
            "- translate 依赖 pdf_parse 的输出（需要 en/*.md）\n"
            "- summarize 依赖 pdf_parse 的输出（需要 en/*.md）\n"
            "- compare 依赖 summarize 的输出，且至少需要 2 篇论文\n"
            "- 若某篇论文已有对应文件，则其前置技能可跳过\n\n"

            "## 当前工作区论文状态\n"
            f"{paper_status}\n\n"

            "## 已知论文 ID\n"
            f"{known_paper_ids}\n\n"

            "## 输出格式\n"
            "严格按以下 JSON 格式输出，不要输出任何其他内容：\n"
            "{\n"
            '  "mode": "skills" 或 "chat",\n'
            '  "pipeline": ["技能名列表，按执行顺序排列"],\n'
            '  "paper_ids": ["涉及的论文 ID 列表"],\n'
            '  "reason": "决策理由的简短说明",\n'
            '  "user_instruction": "用户对执行过程的具体要求、偏好或侧重点。无特殊要求则为空字符串"\n'
            "}\n\n"

            "## 决策规则\n"
            "1. 如果用户意图明确（翻译、解析、总结、对比等），mode 设为 \"skills\"，"
            "并按依赖关系编排完整的 pipeline（包含需要补齐的前置技能）\n"
            "2. 如果用户提到某篇论文但该论文缺少前置文件（如要翻译但没有 en/*.md），"
            "自动在 pipeline 前面补上 pdf_parse\n"
            "3. 如果用户提到多篇论文，考虑是否需要 compare\n"
            "4. 如果用户意图无法匹配任何技能（闲聊、提问、解释概念等），mode 设为 \"chat\"\n"
            "5. 如果用户说\"全部论文\"或\"所有论文\"，paper_ids 设为所有已知论文 ID\n"
            "6. paper_ids 必须是已知论文 ID 列表中的子集，不要编造不存在的 ID\n"
            "7. pipeline 中的技能必须是以下之一：pdf_parse, translate, summarize, compare"
        )

    def _build_paper_status(self) -> str:
        """构建论文状态描述，帮助 LLM 理解哪些文件已存在。"""
        ledger = self.workspace_manager.get_ledger()
        if not ledger:
            return "（工作区暂无论文）"

        lines = []
        for p in ledger:
            pid = p["paper_id"]
            has = []
            if p.get("has_pdf"):
                has.append("PDF")
            if p.get("has_en_md"):
                has.append("英文MD")
            if p.get("has_zh_md"):
                has.append("中文MD")
            if p.get("has_summary"):
                has.append("摘要")
            status = ", ".join(has) if has else "无文件"
            lines.append(f"- {pid}: {status}")

        return "\n".join(lines)

    def _parse_llm_decision(self, payload: Dict[str, Any]) -> RouteDecision:
        """解析 LLM 返回的 JSON 决策。"""
        mode = payload.get("mode", "chat")
        pipeline = payload.get("pipeline", [])
        paper_ids = payload.get("paper_ids", [])
        reason = payload.get("reason", "")
        user_instruction = payload.get("user_instruction", "")

        # 安全校验
        if not isinstance(pipeline, list):
            pipeline = []
        if not isinstance(paper_ids, list):
            paper_ids = []
        if not isinstance(user_instruction, str):
            user_instruction = ""

        # 过滤无效的技能名
        pipeline = [s for s in pipeline if s in self.SUPPORTED_SKILLS]
        # 过滤无效的论文 ID（保留不在已知列表中的，因为可能是新论文名）
        paper_ids = [p for p in paper_ids if isinstance(p, str)]

        if mode != "skills" or not pipeline:
            return RouteDecision(
                mode="chat", paper_ids=paper_ids,
                reason=reason or "no_skill_intent", user_instruction=user_instruction,
            )

        if not paper_ids:
            return RouteDecision(
                mode="chat", paper_ids=paper_ids,
                reason=reason or "skills_selected_but_no_paper_ids",
                user_instruction=user_instruction,
            )

        return RouteDecision(
            mode="skills", pipeline=pipeline, paper_ids=paper_ids,
            reason=reason, user_instruction=user_instruction,
        )

    def _safe_load_json(self, raw: str) -> Dict[str, Any]:
        """尽量鲁棒地从模型输出中提取 JSON。"""
        raw = raw.strip()
        # 去除可能的 markdown 代码块包裹
        if raw.startswith("```"):
            raw = re.sub(r"^```\w*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
            raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", raw)
            if not match:
                raise
            return json.loads(match.group(0))
