"""Translator Skill for Paper Agent.

Translates English academic papers to Chinese with hash-based checkpoint
and sliding window context for consistency.
"""

import hashlib
import logging
from typing import Dict, List, Any
from pathlib import Path

from .base_skill import BaseSkill
from ..parser_engine import ParserEngine

logger = logging.getLogger(__name__)


class TranslatorSkill(BaseSkill):
    """Translates English papers to Chinese with checkpoint and context."""

    @property
    def name(self) -> str:
        return "translate"

    @property
    def description(self) -> str:
        return "Translate English papers to Chinese"

    def execute(self, paper_ids: List[str]) -> Dict[str, Any]:
        """Execute translation on the given papers.

        Args:
            paper_ids: List of paper IDs to translate

        Returns:
            Dictionary with execution results
        """
        valid_ids = self._validate_paper_ids(paper_ids)

        if not valid_ids:
            logger.warning("No valid paper IDs provided")
            return self._create_result_dict([], [(pid, "Invalid paper ID") for pid in paper_ids])

        success = []
        failed = []

        for paper_id in valid_ids:
            try:
                self._translate_paper(paper_id)
                success.append(paper_id)
                logger.info(f"Successfully translated: {paper_id}")
            except Exception as e:
                failed.append((paper_id, str(e)))
                logger.error(f"Failed to translate {paper_id}: {e}")

        return self._create_result_dict(success, failed)

    def _translate_paper(self, paper_id: str):
        """Translate a single paper.

        Args:
            paper_id: Paper ID to translate
        """
        # Check if English markdown exists
        en_md_path = self.workspace_manager.get_en_md_path(paper_id)
        if not en_md_path.exists():
            logger.info(f"English markdown not found for {paper_id}, parsing from source...")
            self._parse_source_to_en_md(paper_id)

        # Read English markdown
        en_content = self.workspace_manager.read_file(en_md_path)
        if en_content is None:
            raise FileNotFoundError(f"English markdown not found: {en_md_path}")

        # Split into paragraphs
        paragraphs = self._split_paragraphs(en_content)

        # Load existing cache
        cache = self.workspace_manager.load_meta_cache(paper_id)

        # Translate paragraphs
        zh_paragraphs = []
        prev_context = None

        for i, para in enumerate(paragraphs):
            # Compute hash
            para_hash = self._compute_hash(para)

            # Check cache
            if para_hash in cache:
                zh_para = cache[para_hash]
                logger.debug(f"Cache hit for paragraph {i+1}/{len(paragraphs)}")
            else:
                # Translate with context
                zh_para = self.llm_client.translate(para, prev_context)
                cache[para_hash] = zh_para

                # Periodic save (every 5 paragraphs)
                if (i + 1) % 5 == 0:
                    self.workspace_manager.save_meta_cache(paper_id, cache)
                    logger.info(f"Progress: {i+1}/{len(paragraphs)} paragraphs")

            zh_paragraphs.append(zh_para)

            # Update context for next paragraph
            prev_context = {'original': para, 'translation': zh_para}

        # Save final cache
        self.workspace_manager.save_meta_cache(paper_id, cache)

        # Write Chinese markdown
        zh_content = '\n\n'.join(zh_paragraphs)
        self.workspace_manager.write_file(
            self.workspace_manager.get_zh_md_path(paper_id),
            zh_content
        )

        # Update ledger
        self.workspace_manager.refresh_ledger()

    def _parse_source_to_en_md(self, paper_id: str):
        """Parse TeX source to English markdown.

        Args:
            paper_id: Paper ID to parse
        """
        source_path = self.workspace_manager.get_source_file(paper_id)
        if source_path is None:
            raise FileNotFoundError(f"Source file not found for {paper_id}")

        # Create temp directory
        temp_dir = self.workspace_manager.create_temp_dir(paper_id)

        try:
            # Parse to markdown
            parser = ParserEngine(self.workspace_manager.workspace_root)
            md_content = parser.parse_to_markdown(source_path, temp_dir)

            if md_content is None:
                raise ValueError("Failed to parse TeX to Markdown")

            # Write to en_markdown
            self.workspace_manager.write_file(
                self.workspace_manager.get_en_md_path(paper_id),
                md_content
            )

            logger.info(f"Parsed {paper_id} to English markdown")

        finally:
            self.workspace_manager.cleanup_temp_dir(paper_id)

    def _split_paragraphs(self, content: str) -> List[str]:
        """Split content into paragraphs.

        Args:
            content: Markdown content

        Returns:
            List of paragraphs
        """
        # Split by double newline
        paragraphs = [p.strip() for p in content.split('\n\n')]
        # Filter out empty paragraphs
        paragraphs = [p for p in paragraphs if p]
        return paragraphs

    def _compute_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text.

        Args:
            text: Text to hash

        Returns:
            Hexadecimal hash string
        """
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
