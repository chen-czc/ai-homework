"""论文翻译技能。

职责：读取英文 markdown，调用 LLM 逐批翻译，输出中文 markdown。
该技能只关注翻译过程，不做摘要与对比。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tqdm import tqdm

from ..base import BaseSkill, SkillContext, SkillResult

# =====================================================================
# 翻译宏配置
# =====================================================================
# 每篇论文分几次翻译完成。段落数 = 总段数 / 此值，自动计算
TRANSLATE_BATCH_COUNT = 3
# 提取术语表时，从标题+摘要中截取的前 N 个单词
GLOSSARY_SAMPLE_WORDS = 1000
# 额外让 LLM 补充的该领域常见术语数量
GLOSSARY_EXTRA_TERMS = 50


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

                # 2) 提取或加载术语表
                glossary = self._ensure_glossary(context, paper_id, en_text, active_model)

                # 3) 按次数均匀分批
                batches = self._split_into_batches(paragraphs, TRANSLATE_BATCH_COUNT)

                # 4) 逐批翻译，利用 prev_context 保持术语一致性
                translated: List[str] = []
                prev_context = None
                pbar = tqdm(batches, desc=f"{paper_id} 翻译", unit="batch")
                for batch in pbar:
                    pbar.set_postfix_str(f"每批{len(batch)}段")
                    # 将本批次段落用分隔符拼接为一个请求
                    combined_text = "\n\n---\n\n".join(batch)
                    zh_batch = context.llm_client.translate(
                        combined_text,
                        context=prev_context,
                        glossary=glossary,
                        model=active_model,
                    )
                    # 按分隔符拆分回各段
                    zh_paragraphs = [p.strip() for p in zh_batch.split("\n\n---\n\n") if p.strip()]
                    # 若 LLM 未按预期拆分（返回整体），则整体作为一段
                    if len(zh_paragraphs) != len(batch):
                        zh_paragraphs = [zh_batch.strip()]

                    translated.extend(zh_paragraphs)
                    # 用本批次最后一段作为下批次的滑动上下文
                    prev_context = {
                        "original": batch[-1],
                        "translation": zh_paragraphs[-1],
                    }

                # 5) 落盘中文结果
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

    # ------------------------------------------------------------------
    # 术语表
    # ------------------------------------------------------------------

    def _ensure_glossary(
        self,
        context: SkillContext,
        paper_id: str,
        en_text: str,
        model: Optional[str],
    ) -> str:
        """获取术语表：已有则直接读取，否则调用 LLM 生成并缓存。"""
        glossary_path = context.workspace_manager.get_glossary_path(paper_id)
        existing = context.workspace_manager.read_file(glossary_path)
        if existing:
            context.logger.info(f"使用已有术语表: {glossary_path}")
            return existing

        # 截取标题 + 摘要的前 N 个单词
        sample = self._extract_sample(en_text, GLOSSARY_SAMPLE_WORDS)
        glossary = self._generate_glossary(context, sample, model)

        context.workspace_manager.write_file(glossary_path, glossary)
        context.logger.info(f"术语表已生成: {glossary_path}")
        return glossary

    @staticmethod
    def _extract_sample(en_text: str, max_words: int) -> str:
        """从英文全文中截取标题和摘要区域的前 max_words 个单词。"""
        words = en_text.split()
        return " ".join(words[:max_words])

    def _generate_glossary(
        self,
        context: SkillContext,
        sample_text: str,
        model: Optional[str],
    ) -> str:
        """调用 LLM 识别论文领域并生成术语表。"""
        prompt = (
            f"以下是一篇学术论文的标题和摘要部分（前{GLOSSARY_SAMPLE_WORDS}词）：\n\n"
            f"{sample_text}\n\n"
            "请完成以下任务：\n"
            "1. 识别这篇论文的细分研究领域。\n"
            f"2. 从上述内容中提取所有专业术语，给出中英对照翻译。\n"
            f"3. 额外补充 {GLOSSARY_EXTRA_TERMS} 个该细分领域最常见的专业术语中英对照翻译。\n\n"
            "输出格式（每行一条，严格按此格式，不要输出其他内容）：\n"
            "英文术语 -> 中文译名"
        )
        messages = [
            {"role": "system", "content": "你是一位跨学科术语专家，擅长为学术论文建立中英术语对照表。"},
            {"role": "user", "content": prompt},
        ]
        return context.llm_client.chat(messages, temperature=0.1, model=model)

    # ------------------------------------------------------------------
    # 分批工具
    # ------------------------------------------------------------------

    @staticmethod
    def _split_into_batches(paragraphs: List[str], num_batches: int) -> List[List[str]]:
        """将段落列表均匀分成 num_batches 批。

        例：10 段分 3 批 -> [4段, 3段, 3段]
        """
        n = len(paragraphs)
        if num_batches <= 0 or n == 0:
            return [paragraphs] if paragraphs else []
        # 实际批次数不超过段落数
        num_batches = min(num_batches, n)
        batch_size = n // num_batches
        remainder = n % num_batches
        batches: List[List[str]] = []
        idx = 0
        for i in range(num_batches):
            # 前 remainder 批多分一段，保证均匀
            size = batch_size + (1 if i < remainder else 0)
            batches.append(paragraphs[idx:idx + size])
            idx += size
        return batches

    def _read_en_text(self, context: SkillContext, paper_id: str) -> str:
        """优先从标准 en 目录读取待翻译文本。"""
        en_md_path = context.workspace_manager.get_en_md_path(paper_id)
        en_text = context.workspace_manager.read_file(en_md_path)
        if not en_text:
            raise FileNotFoundError(
                f"English markdown not found: {en_md_path}. Run 'pdf_parse' skill first."
            )
        return en_text
