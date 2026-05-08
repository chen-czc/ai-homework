"""论文总结技能。

职责：生成单篇论文摘要，写入 `papers/summary/{paper_id}_summary.md`。
策略：以段落为单位分批摘要，再二次汇总，降低上下文长度风险。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from ..base import BaseSkill, SkillContext, SkillResult

# =====================================================================
# 总结宏配置
# =====================================================================
# 每篇论文分几批总结完成。段落数 = 总段数 / 此值，自动计算
SUMMARY_BATCH_COUNT = 1

# 摘要输出结构化提示词，要求 LLM 按 summary.md 格式输出
SUMMARY_SYSTEM_PROMPT = (
    "你是一位资深学术研究者，擅长撰写结构化论文分析报告。\n"
    "请对以下论文内容生成结构化摘要，严格按照以下格式输出，不得省略：\n\n"
    "---\n\n"
    "## 1. 方法动机\n\n"
    "**a) 提出动机**\n"
    "作者为什么要提出这个方法？驱动力和研究背景。\n\n"
    "**b) 现有方法的痛点**\n"
    "现有主流方法的具体局限性（不泛泛而谈）。\n\n"
    "**c) 核心假设与直觉**\n"
    "用 2-3 句话概括本文的核心研究假设。\n\n"
    "---\n\n"
    "## 2. 方法设计\n\n"
    "> 核心部分，必须细致——用户可能不会再读原文。\n\n"
    "**a) 方法流程（Pipeline）**\n"
    "输入 → 每个处理步骤（含技术细节）→ 输出。每步说明：What、Why、How。\n\n"
    "**b) 模块结构**（如有模型/网络结构）\n"
    "每个模块的功能，以及各模块如何协同。\n\n"
    "**c) 公式与算法解释**（如有）\n"
    "通俗解释每个关键公式的含义和作用。\n\n"
    "---\n\n"
    "## 3. 实验结果\n\n"
    "**a) 实验设计**：数据集、基线、评估指标\n\n"
    "**b) 关键结果**：最具代表性的数据和结论（数字具体）\n\n"
    "**c) 局限性**：泛化能力、计算开销、适用范围限制\n\n"
    "---\n\n"
    "## 4. 总结\n\n"
    "**a) 一句话核心思想**（≤100字）\n\n"
    "**b) 速记版 Pipeline**（3-5步，不用论文术语，直白具体）\n\n"
    "---\n\n"
    "输出规范：\n"
    "1. 使用中文撰写，专业术语保持「中文译名 (English Term)」格式\n"
    "2. 重点在方法动机和方法设计，这两个板块必须详尽\n"
    "3. 若论文未涉及某子项，注明\"论文未涉及\"而非跳过\n"
    "4. 不要输出任何开场白、解释或元评论，只输出摘要本身"
)


class SummarizeSkill(BaseSkill):
    """为每篇论文生成结构化摘要。"""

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
        active_model = payload.get("_active_model")
        success: List[str] = []
        failed = []
        summary_paths: Dict[str, str] = {}

        summary_dir = context.workspace_manager.workspace_root / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)

        for paper_id in paper_ids:
            try:
                # 1) 读取可用文本（优先中文，其次英文）
                content = self._read_best_available_text(context, paper_id)
                # 2) 按段落分割
                paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
                # 3) 分批摘要
                batches = self._split_into_batches(paragraphs, SUMMARY_BATCH_COUNT)

                batch_summaries: List[str] = []
                pbar = tqdm(batches, desc=f"{paper_id} 总结", unit="batch")
                for batch in pbar:
                    pbar.set_postfix_str(f"每批{len(batch)}段")
                    batch_text = "\n\n".join(batch)
                    summary = context.llm_client.summarize(batch_text, model=active_model)
                    batch_summaries.append(summary)

                # 4) 多批时再做一次全局融合摘要
                if len(batch_summaries) > 1:
                    merged = "\n\n---\n\n".join(batch_summaries)
                    final_summary = context.llm_client.summarize(merged, model=active_model)
                else:
                    final_summary = batch_summaries[0]

                # 5) 写入 summary 目录
                summary_path = summary_dir / f"{paper_id}_summary.md"
                context.workspace_manager.write_file(summary_path, final_summary)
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

    @staticmethod
    def _split_into_batches(paragraphs: List[str], num_batches: int) -> List[List[str]]:
        """将段落列表均匀分成 num_batches 批。

        例：10 段分 3 批 -> [4段, 3段, 3段]
        """
        n = len(paragraphs)
        if num_batches <= 0 or n == 0:
            return [paragraphs] if paragraphs else []
        num_batches = min(num_batches, n)
        batch_size = n // num_batches
        remainder = n % num_batches
        batches: List[List[str]] = []
        idx = 0
        for i in range(num_batches):
            size = batch_size + (1 if i < remainder else 0)
            batches.append(paragraphs[idx:idx + size])
            idx += size
        return batches
