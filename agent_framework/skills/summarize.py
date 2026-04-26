"""论文总结技能。

职责：生成单篇论文摘要，写入 `papers/summary/*_summary.md`。
策略：对长文本先分块摘要，再二次汇总，降低上下文长度风险。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import BaseSkill, SkillContext, SkillResult


class SummarizeSkill(BaseSkill):
    """为每篇论文生成结构化摘要。"""

    # 每个块的最大字符数。过大容易超上下文，过小会丢全局语义。
    MAX_CHARS_PER_CHUNK = 8000

    @property
    def name(self) -> str:
        return "summarize"

    @property
    def description(self) -> str:
        return "Generate concise structured summaries for papers"

    def run(
        self,
        context: SkillContext,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """批量生成摘要。

        输入来源优先级：
        1) 中文稿 `zh/*.md`
        2) 英文稿 `en/*.md`
        """
        payload = payload or {}
        # 由编排层注入：当前技能建议模型（例如更擅长摘要的模型）
        active_model = payload.get("_active_model")
        success: List[str] = []
        failed = []
        summary_paths: Dict[str, str] = {}

        summary_dir = context.workspace_manager.workspace_root / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)

        for paper_id in paper_ids:
            try:
                # 1) 读取可用文本
                content = self._read_best_available_text(context, paper_id)
                # 2) 文本切块
                chunks = self._chunk_text(content, self.MAX_CHARS_PER_CHUNK)

                # 3) 分块摘要
                chunk_summaries = [context.llm_client.summarize(chunk, model=active_model) for chunk in chunks]
                merged_summary = "\n\n".join(chunk_summaries)
                # 4) 多块时再做一次全局融合摘要
                if len(chunk_summaries) > 1:
                    merged_summary = context.llm_client.summarize(merged_summary, model=active_model)

                # 5) 写入 summary 目录
                summary_path = summary_dir / f"{paper_id}_summary.md"
                context.workspace_manager.write_file(summary_path, merged_summary)
                summary_paths[paper_id] = str(summary_path)
                success.append(paper_id)
            except Exception as exc:
                failed.append((paper_id, str(exc)))

        return SkillResult(success=success, failed=failed, data={"summary_paths": summary_paths})

    def _read_best_available_text(self, context: SkillContext, paper_id: str) -> str:
        """读取摘要输入文本，优先中文，其次英文。"""
        zh_path = context.workspace_manager.get_zh_md_path(paper_id)
        zh_text = context.workspace_manager.read_file(zh_path)
        if zh_text:
            return zh_text

        en_path = context.workspace_manager.get_en_md_path(paper_id)
        en_text = context.workspace_manager.read_file(en_path)
        if en_text:
            return en_text

        raise FileNotFoundError(f"No readable content for {paper_id}: expected {zh_path} or {en_path}")

    def _chunk_text(self, text: str, chunk_size: int) -> List[str]:
        """按字符长度切块。

        这里用简单线性切片，稳定且易预测。
        后续可替换为“按段落/标题切块”的更语义化策略。
        """
        chunks: List[str] = []
        cursor = 0
        while cursor < len(text):
            chunks.append(text[cursor: cursor + chunk_size])
            cursor += chunk_size
        return chunks or [text]
