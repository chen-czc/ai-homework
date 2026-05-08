"""PDF 解析技能。

职责：把 `papers/pdf/*.pdf` 提取为纯文本并写入 `papers/en/*.md`。
注意：这是"解析能力"，不负责翻译、总结、对比。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import BaseSkill, SkillContext, SkillResult


class PdfParseSkill(BaseSkill):
    """将 PDF 文本抽取到英文 markdown。"""
    # 分块行数上限：先按空行切段落，再按行数把多个段落拼成一个 chunk。
    CHUNK_MAX_LINES = 2000

    @property
    def name(self) -> str:
        return "pdf_parse"

    @property
    def description(self) -> str:
        return "Parse PDF files into structured markdown text"

    def run(
        self,
        context: SkillContext,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """批量执行 PDF 解析。

        输出：
        - `success` / `failed`：每篇论文的处理状态
        - `data["parsed_paths"]`：paper_id 到 en markdown 路径的映射
        """
        payload = payload or {}
        active_model = payload.get("_active_model")
        user_instruction = payload.get("user_instruction", "")
        success: List[str] = []
        failed = []
        parsed_paths: Dict[str, str] = {}

        for paper_id in paper_ids:
            try:
                # 1) 解析输入文件路径
                pdf_path = self._pdf_path(context, paper_id)
                if not pdf_path.exists():
                    raise FileNotFoundError(f"PDF not found: {pdf_path}")

                # 2) 抽取文本
                text = self._extract_pdf_text(pdf_path)
                if not text.strip():
                    raise ValueError("PDF text extraction returned empty result")

                # 3) 交给 LLM 做结构优化：仅保留标题 / 摘要 / 正文
                #    重要：后续会执行"原文行约束"，确保不改动任何保留内容。
                optimized_text = self._optimize_sections_with_llm(
                    context=context,
                    raw_text=text,
                    model=active_model,
                    user_instruction=user_instruction,
                )

                # 4) 写入英文 markdown，供后续 translate/summarize 使用
                en_md_path = context.workspace_manager.get_en_md_path(paper_id)
                context.workspace_manager.write_file(en_md_path, optimized_text)
                success.append(paper_id)
                parsed_paths[paper_id] = str(en_md_path)
            except Exception as exc:
                # 单篇失败不影响其它论文
                failed.append((paper_id, str(exc)))

        # 刷新账本，保证后续技能看到最新状态
        context.workspace_manager.refresh_ledger()
        return SkillResult(success=success, failed=failed, data={"parsed_paths": parsed_paths})

    def _pdf_path(self, context: SkillContext, paper_id: str) -> Path:
        """根据 paper_id 推导 PDF 文件路径。"""
        return context.workspace_manager.workspace_root / context.workspace_manager.PDF_DIR / f"{paper_id}.pdf"

    def _extract_pdf_text(self, pdf_path: Path) -> str:
        """从 PDF 逐页抽取文本并转成 markdown 片段。"""
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Missing dependency 'pypdf'. Please run: pip install pypdf>=4.0.0"
            ) from exc

        reader = PdfReader(str(pdf_path))
        page_texts: List[str] = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                # 用 page 标题分段，后续更容易追踪来源
                page_texts.append(f"## Page {page_no}\n\n{text}")
        return "\n\n".join(page_texts)

    def _optimize_sections_with_llm(
        self,
        context: SkillContext,
        raw_text: str,
        model: Optional[str],
        user_instruction: str = "",
    ) -> str:
        """调用 LLM 对 PDF 原始文本做结构化筛选。

        要求 LLM 只保留标题/摘要/正文，去除参考文献等杂质。
        LLM 不可用或返回无效结果时直接抛异常。
        """
        try:
            result = self._filter_with_llm(context, raw_text, model, user_instruction)
            if not result.strip():
                raise RuntimeError("LLM 返回空结果")
            return result
        except Exception as exc:
            raise RuntimeError(
                f"LLM 结构化筛选失败：{exc}。请检查 LLM 服务是否可用。"
            ) from exc

    def _filter_with_llm(
        self,
        context: SkillContext,
        raw_text: str,
        model: Optional[str],
        user_instruction: str = "",
    ) -> str:
        """调用 LLM 对 PDF 原始文本做结构化筛选。"""
        system_content = (
            "这是一篇英语论文 PDF 通过 pypdf 解析得到的原始文本。"
            "请进行结构化筛选：保留标题、摘要和正文，"
            "去除参考文献、致谢、附录、作者信息、页眉页脚、图表说明等非正文内容。"
            "以 markdown 格式输出，只输出论文内容，不要输出任何解释。"
        )
        if user_instruction:
            system_content += f"\n\n用户附加要求：{user_instruction}"
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": raw_text},
        ]
        return context.llm_client.chat(messages, temperature=0.0, model=model)
