"""PDF 解析技能。

职责：把 `papers/pdf/*.pdf` 提取为纯文本并写入 `papers/en/*.md`。
注意：这是“解析能力”，不负责翻译、总结、对比。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from tqdm import tqdm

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
        # 由编排层注入：本技能推荐模型（可为空，空则使用 llm_client 默认模型）
        active_model = payload.get("_active_model")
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
                #    重要：后续会执行“原文行约束”，确保不改动任何保留内容。
                optimized_text = self._optimize_sections_with_llm(
                    context=context,
                    raw_text=text,
                    model=active_model,
                    progress_desc=f"{paper_id} 结构化筛选",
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
        progress_desc: str = "PDF结构化筛选",
    ) -> str:
        """让 LLM 执行结构筛选（分块调用后聚合）。

        设计目标：
        1) 降低单次上下文长度，减少超时；
        2) 通过提示词约束“只保留标题/摘要/正文，不改写内容”；
        3) LLM 出错时回退到规则提取，保证流程稳定。
        """
        #chunks = self._split_text_into_chunks(raw_text, max_lines=self.CHUNK_MAX_LINES)
        chunks = [raw_text]
        chunk_outputs: List[str] = []

        # 为分块 LLM 提取增加进度显示，便于观察长论文处理进度
        for idx, chunk in enumerate(
            tqdm(chunks, desc=progress_desc, unit="chunk"),
            start=1,
        ):
            try:
                filtered = self._filter_chunk_with_llm(
                    context=context,
                    chunk_text=chunk,
                    chunk_index=idx,
                    total_chunks=len(chunks),
                    model=model,
                )
                print(filtered)
                if filtered.strip():
                    chunk_outputs.append(filtered)
            except Exception as exc:
                context.logger.warning(
                    "LLM chunk filter failed (%s/%s): %s",
                    idx,
                    len(chunks),
                    exc,
                )

        if chunk_outputs:
            merged = self._merge_chunk_outputs(chunk_outputs)
            if self._looks_valid_filtered_text(merged):
                return merged

        # LLM 不可用或结果质量过低时，回退规则法
        return self._heuristic_filter_sections(raw_text)

    def _split_text_into_chunks(self, text: str, max_lines: int) -> List[str]:
        """先按空行切段落，再按行数把段落拼成 chunk。"""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            return [text]

        chunks: List[str] = []
        current: List[str] = []
        current_line_count = 0

        for para in paragraphs:
            para_line_count = len(para.splitlines()) or 1

            # 若单段本身就超过行数上限，先把已有块落盘，再按行切分该超长段
            if para_line_count > max_lines:
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    current_line_count = 0

                lines = para.splitlines()
                for i in range(0, len(lines), max_lines):
                    chunk_lines = lines[i: i + max_lines]
                    chunks.append("\n".join(chunk_lines).strip())
                continue

            if current and current_line_count + para_line_count > max_lines:
                chunks.append("\n\n".join(current))
                current = [para]
                current_line_count = para_line_count
            else:
                current.append(para)
                current_line_count += para_line_count

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def _filter_chunk_with_llm(
        self,
        context: SkillContext,
        chunk_text: str,
        chunk_index: int,
        total_chunks: int,
        model: Optional[str],
    ) -> str:
        """对单个文本块做结构化筛选。"""
        messages = [
            {
                "role": "system",
                "content": (
                    # "你是一个严格的学术文本结构筛选器。\n"
                    # "任务：从输入论文文本中仅保留标题、摘要、正文。\n"
                    # "强约束：\n"
                    # "1) 不允许改写、翻译、总结、润色、纠错。\n"
                    # "2) 仅删除无关内容（参考文献、致谢、附录、作者信息、页眉页脚、图表说明等）。\n"
                    # "3) 输出必须是 Markdown，且使用以下结构标题：\n"
                    # "# Title\n# Abstract\n# Body\n"
                    # "4) 若该块不包含某部分，可省略该部分，但不要编造内容。"
                    "这是一篇英语论文pdf通过pypdf库解析得到的英文文本。对该文本进行结构化筛选，保留标题、摘要和正文内容，去除参考文献、致谢、附录、作者信息等非正文内容，表格和图片信息也一并去除。结果以markdown格式输出，只输出论文内容即可\n"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"这是第 {chunk_index}/{total_chunks} 个文本块。\n\n"
                    f"{chunk_text}"
                ),
            },
        ] 
        print(messages)
        return context.llm_client.chat(messages, temperature=0.0, model=model)

    def _merge_chunk_outputs(self, outputs: List[str]) -> str:
        """聚合多块筛选结果，合并为单个 markdown 文本。"""
        title_lines: List[str] = []
        abstract_lines: List[str] = []
        body_lines: List[str] = []

        for out in outputs:
            sections = self._extract_sections_from_markdown(out)
            title_lines.extend(sections["title"])
            abstract_lines.extend(sections["abstract"])
            body_lines.extend(sections["body"])

        # 去重但保持原顺序，减轻分块重叠造成的重复
        title_lines = self._dedupe_preserve_order(title_lines)
        abstract_lines = self._dedupe_preserve_order(abstract_lines)
        body_lines = self._dedupe_preserve_order(body_lines)

        merged: List[str] = []
        if title_lines:
            merged.extend(["# Title", *title_lines])
        if abstract_lines:
            merged.extend(["# Abstract", *abstract_lines])
        if body_lines:
            merged.extend(["# Body", *body_lines])
        return "\n\n".join(merged).strip()

    def _extract_sections_from_markdown(self, text: str) -> Dict[str, List[str]]:
        """从 markdown 文本里解析 Title/Abstract/Body 三段。"""
        sections: Dict[str, List[str]] = {"title": [], "abstract": [], "body": []}
        current_key: Optional[str] = None
        heading_map = {
            "# title": "title",
            "# abstract": "abstract",
            "# body": "body",
        }

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if lower in heading_map:
                current_key = heading_map[lower]
                continue
            if current_key is not None:
                sections[current_key].append(line)
        return sections

    def _dedupe_preserve_order(self, lines: List[str]) -> List[str]:
        """列表去重并保持顺序。"""
        seen = set()
        result: List[str] = []
        for line in lines:
            if line in seen:
                continue
            seen.add(line)
            result.append(line)
        return result

    def _looks_valid_filtered_text(self, text: str) -> bool:
        """判断过滤结果是否可用，防止意外空输出。"""
        if not text.strip():
            return False
        # 至少应包含一个结构 heading，避免返回纯噪声
        return any(h in text for h in ["# Title", "# Abstract", "# Body"])

    def _heuristic_filter_sections(self, raw_text: str) -> str:
        """规则回退：尽量提取标题/摘要/正文，不改动行内容。"""
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            return ""

        # 1) 标题：取前 1~2 个非空行作为标题候选（不做改写）
        title_lines = lines[:2]

        # 2) 摘要：从 Abstract 开始，到 Introduction/1. 等正文信号结束
        abstract_lines: List[str] = []
        body_lines: List[str] = []

        abstract_start = self._find_line_index(lines, [r"^abstract\b"])
        body_start = self._find_line_index(lines, [r"^introduction\b", r"^1[\.\s]"])
        ref_start = self._find_line_index(lines, [r"^references\b", r"^acknowledg", r"^appendix"])

        if abstract_start != -1:
            abs_end = body_start if body_start != -1 and body_start > abstract_start else len(lines)
            abstract_lines = lines[abstract_start:abs_end]

        # 正文起点：优先 introduction；没有则取摘要结束后
        if body_start == -1:
            body_start = abstract_start + len(abstract_lines) if abstract_lines else 2
        body_end = ref_start if ref_start != -1 and ref_start > body_start else len(lines)
        body_lines = lines[body_start:body_end]

        blocks: List[str] = ["# Title", *title_lines]
        if abstract_lines:
            blocks.extend(["# Abstract", *abstract_lines])
        if body_lines:
            blocks.extend(["# Body", *body_lines])

        return "\n\n".join(blocks).strip()

    def _find_line_index(self, lines: List[str], patterns: List[str]) -> int:
        """找到首个匹配行下标，找不到返回 -1。"""
        for i, line in enumerate(lines):
            lower_line = line.lower()
            for pat in patterns:
                if re.search(pat, lower_line):
                    return i
        return -1
