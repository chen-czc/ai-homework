"""Agent 运行时组件：模型路由 + 意图路由。

这个模块将“用户输入理解”与“技能执行编排”解耦，形成两个逻辑 Agent：

1) Planner Agent（规划代理）
   - 职责：理解用户自然语言目标，决定要用哪些技能（pipeline）
   - 手段：规则优先，LLM 兜底

2) Executor Agent（执行代理）
   - 职责：按 pipeline 调用技能并产出文件
   - 手段：`ResearchPaperAgent.run_pipeline(...)`

说明：这里的“多 Agent”是逻辑层面的职责拆分，不依赖外部进程。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RouteDecision:
    """意图路由结果。"""

    mode: str  # "skills" | "chat"
    pipeline: List[str] = field(default_factory=list)
    paper_ids: List[str] = field(default_factory=list)
    reason: str = ""


class ModelSelector:
    """模型选择器：按“规划/对话/技能”三个层次分配模型。

    目标：
    - 规划（意图识别）可用小模型，降低成本；
    - 技能执行（如翻译）可用大模型，保证质量；
    - 通用闲聊可用单独模型，避免挤占任务模型。
    """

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
        """返回规划代理模型。"""
        return self.planner_model

    def get_model_for_chat(self) -> Optional[str]:
        """返回通用对话模型。"""
        return self.chat_model

    def get_model_for_skill(self, skill_name: str) -> Optional[str]:
        """返回指定技能模型。未命中时回退到 default_skill_model。"""
        return self.skill_model_map.get(skill_name, self.default_skill_model)


class IntentRouter:
    """意图路由器：把用户随机输入转换成可执行 pipeline。"""

    SUPPORTED_INTENTS = {"pdf_parse", "translate", "summarize", "compare", "chat"}
    SKILL_ORDER = ["pdf_parse", "translate", "summarize", "compare"]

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
        # 若 LLM 路由连续失败，则关闭本轮会话中的 LLM 兜底，避免每次输入都长时间重试
        self._llm_routing_enabled = True

    def route(self, user_text: str) -> RouteDecision:
        """主入口：接收自然语言输入，输出路由决策。"""
        clean_text = user_text.strip()
        if not clean_text:
            return RouteDecision(mode="chat", reason="empty_input")

        self.workspace_manager.refresh_ledger()
        known_paper_ids = [p["paper_id"] for p in self.workspace_manager.get_ledger()]

        # 先规则提取 paper_id；若用户写“全部论文”，则直接取账本全量。
        paper_ids = self._extract_paper_ids(clean_text, known_paper_ids)

        # 先规则识别（快、稳定），再 LLM 兜底（灵活）
        intents = self._detect_intents_by_rule(clean_text)
        if not intents and self._llm_routing_enabled:
            intents, llm_paper_ids = self._detect_intents_by_llm(clean_text)
            if not paper_ids and llm_paper_ids:
                paper_ids = llm_paper_ids

        if not intents or intents == ["chat"]:
            return RouteDecision(mode="chat", paper_ids=paper_ids, reason="no_skill_intent")

        pipeline, reason = self._resolve_pipeline_dependencies(intents, paper_ids)
        if not pipeline:
            # 无法构建可执行技能流时，回退到通用对话模型给用户说明
            return RouteDecision(mode="chat", paper_ids=paper_ids, reason=reason or "empty_pipeline")

        return RouteDecision(mode="skills", pipeline=pipeline, paper_ids=paper_ids, reason=reason)

    def _extract_paper_ids(self, text: str, known_ids: Sequence[str]) -> List[str]:
        """从用户输入中抽取论文 ID。"""
        # TODO 命名这里应该处理，若遇到同名或者相近 要提问
        lowered = text.lower()
        if "全部论文" in text or "all papers" in lowered:
            return list(known_ids)

        found: List[str] = []
        for paper_id in known_ids:
            # 使用词边界匹配，避免短 id 误伤长字符串
            if re.search(rf"{re.escape(paper_id)}", text):
                found.append(paper_id)
        return found

    def _detect_intents_by_rule(self, text: str) -> List[str]:
        """规则意图识别：关键词命中。"""
        intents: List[str] = []
        lowered = text.lower()

        if any(k in text for k in ["解析", "提取", "抽取"]) or "pdf_parse" in lowered:
            intents.append("pdf_parse")
        if any(k in text for k in ["翻译", "译成", "translate"]):
            intents.append("translate")
        if any(k in text for k in ["总结", "摘要", "概括", "summarize", "summary"]):
            intents.append("summarize")
        if any(k in text for k in ["对比", "比较", "compare", "comparison"]):
            intents.append("compare")

        # 若没命中任何技能关键词，视为通用对话
        if not intents:
            return []

        # 去重并保持顺序
        dedup: List[str] = []
        for name in intents:
            if name not in dedup:
                dedup.append(name)
        return dedup

    def _detect_intents_by_llm(self, text: str) -> tuple[List[str], List[str]]:
        """LLM 兜底意图识别。

        要求模型输出 JSON，格式：
        {"intents": ["translate"], "paper_ids": ["paperA"], "reason": "..."}
        """
        prompt = (
            "你是意图识别模块。从用户输入中提取意图和论文ID，严格按以下 JSON 格式返回，不要输出任何其他内容：\n"
            '{"intents": ["xxx"], "paper_ids": ["xxx"], "reason": "xxx"}\n\n'
            "规则：\n"
            '1. intents 只能是以下值的列表（可多选）：pdf_parse, translate, summarize, compare, chat\n'
            "2. paper_ids 是论文标识符列表；无法识别则为空列表 []\n"
            "3. reason 填写简要判断依据\n"
            "4. 只输出上述 JSON，禁止输出 markdown 标记、解释文字或其他字段名"
        )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
        try:
            content = self.llm_client.chat(
                messages,
                temperature=0.0,
                model=self.model_selector.get_model_for_planner(),
            )
            payload = self._safe_load_json(content)
            # 兼容模型返回 "intent"（单数）的情况，统一归一为列表
            raw_intents = payload.get("intents") or payload.get("intent") or []
            intents = raw_intents if isinstance(raw_intents, list) else [raw_intents]
            paper_ids = payload.get("paper_ids", [])
            if not isinstance(intents, list):
                intents = []
            if not isinstance(paper_ids, list):
                paper_ids = []

            cleaned_intents = [x for x in intents if x in self.SUPPORTED_INTENTS]
            # 规范顺序：后续 pipeline 更稳定
            ordered_intents = [x for x in self.SKILL_ORDER if x in cleaned_intents]
            if "chat" in cleaned_intents and not ordered_intents:
                return (["chat"], paper_ids)
            return (ordered_intents, paper_ids)
        except Exception as exc:
            self.logger.warning("LLM intent routing failed: %s", exc)
            # 一旦失败，关闭本会话 LLM 路由，后续仅走规则，提升交互稳定性
            self._llm_routing_enabled = False
            return ([], [])

    def _resolve_pipeline_dependencies(self, intents: List[str], paper_ids: List[str]) -> tuple[List[str], str]:
        """根据意图与当前工作区状态补齐依赖，得到可执行 pipeline。"""
        if not paper_ids:
            return ([], "missing_paper_ids")

        selected = set(intents)
        needs_parse = False

        # translate 依赖 en 文本；如果缺失且存在 pdf，则补 pdf_parse
        if "translate" in selected:
            for pid in paper_ids:
                info = self.workspace_manager.get_paper_info(pid)
                if info is None:
                    continue
                if not info.get("has_en_md", False) and info.get("has_pdf", False):
                    needs_parse = True

        if needs_parse:
            selected.add("pdf_parse")

        # compare 至少需要 2 篇论文
        if "compare" in selected and len(paper_ids) < 2:
            return ([], "compare_requires_at_least_two_papers")

        pipeline = [name for name in self.SKILL_ORDER if name in selected]
        return (pipeline, "ok")

    def _safe_load_json(self, raw: str) -> Dict[str, Any]:
        """尽量鲁棒地从模型输出中提取 JSON。"""
        raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", raw)
            if not match:
                raise
            return json.loads(match.group(0))
