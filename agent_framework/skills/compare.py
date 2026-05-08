"""多论文对比技能。

职责：聚合多篇论文信息，生成统一对比报告。
输入可来自已存在 summary，也可在缺失时临时生成摘要。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .summarize import SUMMARY_SYSTEM_PROMPT

from ..base import BaseSkill, SkillContext, SkillResult


class CompareSkill(BaseSkill):
    """比较多篇论文并输出 markdown 对比报告。"""

    @property
    def name(self) -> str:
        return "compare"

    @property
    def description(self) -> str:
        return "Compare multiple papers and output a contrast report"

    def run(
        self,
        context: SkillContext,
        paper_ids: List[str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> SkillResult:
        """执行多论文对比。

        约束：至少 2 篇论文，否则返回失败信息。
        输出：`data["comparison_path"]` 写出对比报告文件路径。
        """
        if len(paper_ids) < 2:
            return SkillResult(
                success=[],
                failed=[("compare", "At least 2 papers are required for comparison")],
                data={},
            )

        payload = payload or {}
        active_model = payload.get("_active_model")
        user_instruction = payload.get("user_instruction", "")
        # 从上游 summarize 技能拿路径映射；没有也能回退
        summary_paths = payload.get("summary_paths", {})

        try:
            comparison_input_parts: List[str] = []
            for paper_id in paper_ids:
                # 对每篇论文获取可用摘要：优先已有 summary，其次动态生成
                summary = self._load_or_generate_summary(context, paper_id, summary_paths, active_model)
                comparison_input_parts.append(f"# {paper_id}\n\n{summary}")

            prompt = (
                "请你作为资深论文审稿人，对以下多篇论文进行系统对比。"
                "输出要求：\n"
                "1) 先给出 `对比总览`；\n"
                "2) 再给出 `核心差异表`（Markdown 表格，包含：研究问题、方法、数据集、实验结果、优势、局限）；\n"
                "3) 最后给出 `选型建议`，说明分别适合什么场景。"
            )
            if user_instruction:
                prompt += f"\n\n用户附加要求：{user_instruction}"
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "\n\n---\n\n".join(comparison_input_parts)},
            ]
            # 低温度提高对比结构稳定性
            comparison_markdown = context.llm_client.chat(messages, temperature=0.3, model=active_model)

            compare_dir = context.workspace_manager.workspace_root / "compare"
            compare_dir.mkdir(parents=True, exist_ok=True)
            compare_file_name = "__".join(sorted(paper_ids)) + "_compare.md"
            compare_path = compare_dir / compare_file_name
            context.workspace_manager.write_file(compare_path, comparison_markdown)

            return SkillResult(
                success=paper_ids,
                failed=[],
                data={"comparison_path": str(compare_path)},
            )
        except Exception as exc:
            return SkillResult(success=[], failed=[("compare", str(exc))], data={})

    def _load_or_generate_summary(
        self,
        context: SkillContext,
        paper_id: str,
        summary_paths: Dict[str, str],
        active_model: Optional[str],
    ) -> str:
        """加载或生成用于对比的摘要文本。

        回退顺序：
        1) payload 里已给出的 summary 路径
        2) 默认 summary 目录中已有文件
        3) 读取 zh/en 正文并截断后临时 summarize
        """
        candidate_path: Optional[Path] = None
        if paper_id in summary_paths:
            candidate_path = Path(summary_paths[paper_id])
            if candidate_path.exists():
                content = context.workspace_manager.read_file(candidate_path)
                if content:
                    return content

        default_summary_path = context.workspace_manager.workspace_root / "summary" / f"{paper_id}_summary.md"
        if default_summary_path.exists():
            content = context.workspace_manager.read_file(default_summary_path)
            if content:
                return content

        zh_path = context.workspace_manager.get_zh_md_path(paper_id)
        en_path = context.workspace_manager.get_en_md_path(paper_id)
        source_text = context.workspace_manager.read_file(zh_path) or context.workspace_manager.read_file(en_path)
        if not source_text:
            raise FileNotFoundError(f"No readable content found for '{paper_id}'")

        truncated = source_text[:12000]
        # 这里走回退摘要时，仍沿用 compare 技能当前模型，保证行为一致
        return context.llm_client.summarize(
            truncated, model=active_model, system_prompt=SUMMARY_SYSTEM_PROMPT
        )
