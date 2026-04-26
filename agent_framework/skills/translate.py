"""论文翻译技能。

职责：读取英文 markdown，调用 LLM 逐段翻译，输出中文 markdown。
该技能只关注翻译过程，不做摘要与对比。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..base import BaseSkill, SkillContext, SkillResult


class TranslateSkill(BaseSkill):
    """将英文 markdown 翻译为中文 markdown。"""

    @property
    def name(self) -> str:
        return "translate"

    @property
    def description(self) -> str:
        return "Translate English markdown into Chinese markdown"

    def run(
        self,
        context: SkillContext,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """批量翻译论文。

        输出：
        - `data["zh_paths"]`: paper_id -> 中文 markdown 路径
        """
        payload = payload or {}
        # 由编排层注入：当前技能推荐模型（可为空，空则回退 llm_client 默认模型）
        active_model = payload.get("_active_model")
        success: List[str] = []
        failed = []
        zh_paths: Dict[str, str] = {}

        for paper_id in paper_ids:
            try:
                # 1) 读取英文内容（必须先有 parse 或已有 en 文件）
                en_text = self._read_en_text(context, paper_id)
                paragraphs = [p.strip() for p in en_text.split("\n\n") if p.strip()]

                # 2) 逐段翻译，利用 prev_context 保持术语一致性
                translated: List[str] = []
                prev_context = None
                for para in paragraphs:
                    zh_para = context.llm_client.translate(
                        para,
                        context=prev_context,
                        glossary="",
                        model=active_model,
                    )
                    translated.append(zh_para)
                    prev_context = {"original": para, "translation": zh_para}

                # 3) 落盘中文结果
                zh_text = "\n\n".join(translated)
                zh_path = context.workspace_manager.get_zh_md_path(paper_id)
                context.workspace_manager.write_file(zh_path, zh_text)
                success.append(paper_id)
                zh_paths[paper_id] = str(zh_path)
            except Exception as exc:
                failed.append((paper_id, str(exc)))

        # 刷新账本，供下游技能读取 has_zh_md 等状态
        context.workspace_manager.refresh_ledger()
        return SkillResult(success=success, failed=failed, data={"zh_paths": zh_paths})

    def _read_en_text(self, context: SkillContext, paper_id: str) -> str:
        """优先从标准 en 目录读取待翻译文本。"""
        en_md_path = context.workspace_manager.get_en_md_path(paper_id)
        en_text = context.workspace_manager.read_file(en_md_path)
        if not en_text:
            raise FileNotFoundError(
                f"English markdown not found: {en_md_path}. Run 'pdf_parse' skill first."
            )
        return en_text
