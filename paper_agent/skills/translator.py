"""Translator Skill for Paper Agent.

Translates English academic papers to Chinese with hash-based checkpoint,
global glossary, and post-translation polishing.
（翻译技能执行器。负责文件解析、提取术语、分段缓存翻译、全文拼合润色的完整流水线。）
"""

import re
import hashlib
import logging
from typing import Dict, List, Any
from pathlib import Path
from tqdm import tqdm

# 假设这些是你项目中存在的基础设施类
from .base_skill import BaseSkill
from ..parser_engine import ParserEngine

logger = logging.getLogger(__name__)


class TranslatorSkill(BaseSkill):
    """Translates English papers to Chinese with checkpoint, context, and polishing."""

    @property
    def name(self) -> str:
        return "translate"

    @property
    def description(self) -> str:
        return "Translate English papers to Chinese with glossary and polishing"

    def execute(self, paper_ids: List[str]) -> Dict[str, Any]:
        """Execute translation on the given papers.
        （批处理入口点：接收一组论文ID并执行翻译任务）
        """
        valid_ids = self._validate_paper_ids(paper_ids)

        if not valid_ids:
            logger.warning("No valid paper IDs provided")
            return self._create_result_dict([], [(pid, "Invalid paper ID") for pid in paper_ids])

        success = []
        failed = []

        # 遍历处理每一篇论文，使用 try-except 隔离错误，防止一篇失败导致全部终止
        for paper_id in valid_ids:
            try:
                self._translate_paper(paper_id)
                success.append(paper_id)
                logger.info(f"Successfully translated and polished: {paper_id}")
            except Exception as e:
                failed.append((paper_id, str(e)))
                logger.error(f"Failed to process {paper_id}: {e}")

        return self._create_result_dict(success, failed)

    def _extract_global_glossary(self, en_content: str) -> str:
        """从论文开头抽取全局术语表，用于指导后续切段翻译"""
        # 截取文章前 3000 个字符。通常这包含了论文的 Title, Abstract 和 Introduction 的前半部分。
        # 这一段足以囊括整篇论文的绝大部分核心专有名词。
        intro_text = en_content[:3000] 
        
        prompt = (
            "You are an expert academic editor. Read the following paper introduction "
            "and extract a translation glossary of 10-20 core "
            "academic terms (English to Chinese). Format as a simple list: English Term - 中文译名."
        )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": intro_text}
        ]
        return self.llm_client.chat(messages, temperature=0.3)

    def _polish_full_text(self, zh_content: str) -> str:
        """对全篇译文按章节进行分块润色与废话清理，并展示动态进度条"""
        logger.info("Starting final text polishing and cleanup...")
        
        sections = re.split(r'(?=\n#{1,3} )', zh_content)
        
        # 【优化】预先过滤掉空块，这样 tqdm 才能获取准确的总数进行进度条渲染
        valid_sections = [s for s in sections if s.strip()]
        polished_sections = []
        
        # 【核心修改】使用 tqdm 包装 valid_sections 列表
        # desc 设置进度条左侧的说明文字，unit 设置单位后缀
        for current, section in enumerate(tqdm(valid_sections, desc="全文润色进度", unit="块"), 1):
            
            # (可选) 如果 tqdm 进度条足够清晰，这行 debug 日志可以注释掉避免刷屏
            logger.debug(f"Polishing section {current}/{len(valid_sections)}...") 
            
            try:
                polished_sec = self.llm_client.polish(section)
                polished_sections.append(polished_sec)
            except Exception as e:
                logger.error(f"\nPolishing failed for section {current}: {e}") # 报错前加 \n 防止破坏进度条排版
                polished_sections.append(section)
                
        return '\n\n'.join(polished_sections)

    def _translate_paper(self, paper_id: str):
        """Translate and polish a single paper.
        （控制单篇论文翻译的主流水线）
        """
        # 第一阶段：准备与解析
        en_md_path = self.workspace_manager.get_en_md_path(paper_id)
        if not en_md_path.exists():
            logger.info(f"English markdown not found for {paper_id}, parsing from source...")
            self._parse_source_to_en_md(paper_id)

        en_content = self.workspace_manager.read_file(en_md_path)
        if en_content is None:
            raise FileNotFoundError(f"English markdown not found: {en_md_path}")

        paragraphs = self._split_paragraphs(en_content)

        # 第二阶段：预处理 - 提取全局术语表
        paper_glossary = ""
        try:
            logger.info("Extracting global glossary...")
            paper_glossary = self._extract_global_glossary(en_content)
            glossary_path = Path(str(self.workspace_manager.get_glossary_path(paper_id)).replace('.md', '_glossary.txt'))
            self.workspace_manager.write_file(glossary_path, paper_glossary)
        except Exception as e:
            logger.warning(f"Failed to extract global glossary: {e}")

        # 第三阶段：逐段翻译（打草稿）
        cache = self.workspace_manager.load_meta_cache(paper_id)
        zh_paragraphs = []
        prev_context = None

        # 【核心修改】：使用 tqdm 包装 paragraphs 列表，自动生成美观的进度条
        logger.info("Starting paragraph translation...")
        for i, para in enumerate(tqdm(paragraphs, desc="逐段翻译进度", unit="段")):
            para_hash = self._compute_hash(para)

            if para_hash in cache:
                zh_para = cache[para_hash]
            else:
                zh_para = self.llm_client.translate(para, context=prev_context, glossary=paper_glossary)
                cache[para_hash] = zh_para
                
                # 阶段性存档保留，但去掉了原有的 logger.info，避免破坏 tqdm 进度条排版
                if (i + 1) % 5 == 0:
                    self.workspace_manager.save_meta_cache(paper_id, cache)

            zh_paragraphs.append(zh_para)
            prev_context = {'original': para, 'translation': zh_para}

        self.workspace_manager.save_meta_cache(paper_id, cache)

        # 第四阶段：后处理与整合
        draft_zh_content = '\n\n'.join(zh_paragraphs)

        # 第五阶段：全文精装修（润色与格式清理）
        final_zh_content = self._polish_full_text(draft_zh_content)

        # 第六阶段：落盘收尾
        self.workspace_manager.write_file(
            self.workspace_manager.get_zh_md_path(paper_id),
            final_zh_content
        )

        self.workspace_manager.refresh_ledger()

    def _parse_source_to_en_md(self, paper_id: str):
        """Parse TeX source to English markdown.
        （辅助方法：调用解析引擎处理原始 TeX 文件）
        """
        source_path = self.workspace_manager.get_source_file(paper_id)
        if source_path is None:
            raise FileNotFoundError(f"Source file not found for {paper_id}")

        temp_dir = self.workspace_manager.create_temp_dir(paper_id)
        try:
            parser = ParserEngine(self.workspace_manager.workspace_root)
            md_content = parser.parse_to_markdown(source_path, temp_dir)
            if md_content is None:
                raise ValueError("Failed to parse TeX to Markdown")

            self.workspace_manager.write_file(
                self.workspace_manager.get_en_md_path(paper_id),
                md_content
            )
        finally:
            self.workspace_manager.cleanup_temp_dir(paper_id)

    def _split_paragraphs(self, content: str) -> List[str]:
        """Split content into paragraphs.
        （辅助方法：按双换行符切分段落）
        """
        paragraphs = [p.strip() for p in content.split('\n\n')]
        return [p for p in paragraphs if p]

    def _compute_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text.
        （辅助方法：计算文本哈希，作为缓存系统的防伪键）
        """
        return hashlib.sha256(text.encode('utf-8')).hexdigest()