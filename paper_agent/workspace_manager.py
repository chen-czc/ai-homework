"""Workspace Manager for Paper Agent.

Manages the file system, directory structure, and maintains the paper ledger.
"""

import os
import shutil
import tarfile
import zipfile
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json

logger = logging.getLogger(__name__)


class WorkspaceManager:
    """Manages the paper workspace and maintains the global paper ledger."""

    # Directory names
    TEX_SRC_DIR = 'tex_src'
    EN_MD_DIR = 'en_markdown'
    ZH_MD_DIR = 'zh_markdown'
    JSON_CACHE_DIR = 'json_cache'
    TEMP_DIR = 'temp'

    def __init__(self, workspace_root: str = 'papers'):
        """Initialize the workspace manager.

        Args:
            workspace_root: Root directory of the workspace (default: 'papers')
        """
        self.workspace_root = Path(workspace_root)
        self._ensure_directories()
        self._ledger: List[Dict] = []
        self._scan_workspace()

    def _ensure_directories(self):
        """Create all required directories if they don't exist."""
        dirs = [
            self.workspace_root / self.TEX_SRC_DIR,
            self.workspace_root / self.EN_MD_DIR,
            self.workspace_root / self.ZH_MD_DIR,
            self.workspace_root / self.JSON_CACHE_DIR,
            self.workspace_root / self.TEMP_DIR,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {d}")

    def _scan_workspace(self):
        """Scan the workspace and build the paper ledger."""
        self._ledger = []

        # Scan tex_src for source archives (Python glob does not support brace expansion)
        tex_files = []
        for ext in ['.tar.gz', '.tgz', '.zip']:
            tex_files.extend(self.workspace_root.glob(f'{self.TEX_SRC_DIR}/*{ext}'))
            
        print(f"tex_files: {[str(f) for f in tex_files]}")  # Debug print
        
        for tex_file in tex_files:
            paper_id = self._extract_paper_id(tex_file.name)
            paper_info = {
                'paper_id': paper_id,
                'source_file': str(tex_file),
                'source_type': tex_file.suffix.replace('.', ''),
                'has_tex': True,
                'has_en_md': self._has_file(self.EN_MD_DIR, paper_id, '.md'),
                'has_zh_md': self._has_file(self.ZH_MD_DIR, paper_id, '.md'),
                'has_summary': False,  # V0.1: always false
                'has_meta': self._has_file(self.JSON_CACHE_DIR, paper_id, '_meta.json'),
            }
            self._ledger.append(paper_info)

        logger.info(f"Scanned workspace: {len(self._ledger)} papers found")

    def _extract_paper_id(self, filename: str) -> str:
        """Extract paper ID from source filename.

        Args:
            filename: Name of the source file (e.g., 'paper_name.tar.gz')

        Returns:
            Paper ID (e.g., 'paper_name')
        """
        # Remove common extensions
        for ext in ['.tar.gz', '.tgz', '.zip']:
            if filename.endswith(ext):
                return filename[:-len(ext)]
        return filename

    def _has_file(self, dir_name: str, paper_id: str, suffix: str) -> bool:
        """Check if a file exists for the given paper.

        Args:
            dir_name: Directory name (e.g., 'en_markdown')
            paper_id: Paper ID
            suffix: File suffix (e.g., '.md')

        Returns:
            True if file exists, False otherwise
        """
        filepath = self.workspace_root / dir_name / f"{paper_id}{suffix}"
        return filepath.exists()

    def get_ledger(self) -> List[Dict]:
        """Get the current paper ledger.

        Returns:
            List of paper information dictionaries
        """
        return self._ledger

    def get_paper_info(self, paper_id: str) -> Optional[Dict]:
        """Get information for a specific paper.

        Args:
            paper_id: Paper ID

        Returns:
            Paper info dictionary or None if not found
        """
        for paper in self._ledger:
            if paper['paper_id'] == paper_id:
                return paper
        return None

    def get_source_file(self, paper_id: str) -> Optional[str]:
        """Get the path to the source file for a paper.

        Args:
            paper_id: Paper ID

        Returns:
            Path to source file or None if not found
        """
        paper_info = self.get_paper_info(paper_id)
        if paper_info:
            return paper_info['source_file']
        return None

    def get_en_md_path(self, paper_id: str) -> Path:
        """Get the path to the English markdown file.

        Args:
            paper_id: Paper ID

        Returns:
            Path to the English markdown file
        """
        return self.workspace_root / self.EN_MD_DIR / f"{paper_id}.md"

    def get_zh_md_path(self, paper_id: str) -> Path:
        """Get the path to the Chinese markdown file.

        Args:
            paper_id: Paper ID

        Returns:
            Path to the Chinese markdown file
        """
        return self.workspace_root / self.ZH_MD_DIR / f"{paper_id}.md"

    def get_meta_cache_path(self, paper_id: str) -> Path:
        """Get the path to the metadata cache file.

        Args:
            paper_id: Paper ID

        Returns:
            Path to the metadata cache file
        """
        return self.workspace_root / self.JSON_CACHE_DIR / f"{paper_id}_meta.json"

    def create_temp_dir(self, paper_id: str) -> Path:
        """Create a temporary directory for processing a paper.

        Args:
            paper_id: Paper ID

        Returns:
            Path to the created temp directory
        """
        temp_dir = self.workspace_root / self.TEMP_DIR / paper_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    def cleanup_temp_dir(self, paper_id: str):
        """Remove the temporary directory for a paper.

        Args:
            paper_id: Paper ID
        """
        temp_dir = self.workspace_root / self.TEMP_DIR / paper_id
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            logger.debug(f"Cleaned up temp directory: {temp_dir}")

    def extract_archive(self, source_path: str, dest_dir: Path) -> bool:
        """Extract an archive file to the destination directory.

        Args:
            source_path: Path to the source archive
            dest_dir: Destination directory

        Returns:
            True if extraction succeeded, False otherwise
        """
        source_path = Path(source_path)
        try:
            if source_path.suffix == '.zip':
                with zipfile.ZipFile(source_path, 'r') as z:
                    z.extractall(dest_dir)
            elif source_path.suffix in ['.gz', '.tgz'] or str(source_path).endswith('.tar.gz'):
                with tarfile.open(source_path, 'r:*') as t:
                    t.extractall(dest_dir)
            else:
                logger.error(f"Unsupported archive format: {source_path}")
                return False

            logger.info(f"Extracted {source_path} to {dest_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to extract {source_path}: {e}")
            return False

    def write_file(self, path: Path, content: str):
        """Write content to a file.

        Args:
            path: Path to the file
            content: Content to write
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.debug(f"Wrote file: {path}")

    def read_file(self, path: Path) -> Optional[str]:
        """Read content from a file.

        Args:
            path: Path to the file

        Returns:
            File content or None if file doesn't exist
        """
        if not path.exists():
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()

    def load_meta_cache(self, paper_id: str) -> Dict[str, str]:
        """Load metadata cache for a paper.

        Args:
            paper_id: Paper ID

        Returns:
            Dictionary mapping hashes to translations
        """
        cache_path = self.get_meta_cache_path(paper_id)
        if cache_path.exists():
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def save_meta_cache(self, paper_id: str, cache: Dict[str, str]):
        """Save metadata cache for a paper.

        Args:
            paper_id: Paper ID
            cache: Dictionary mapping hashes to translations
        """
        cache_path = self.get_meta_cache_path(paper_id)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        logger.debug(f"Saved meta cache: {cache_path}")

    def refresh_ledger(self):
        """Rescan the workspace and update the ledger."""
        self._scan_workspace()

    def get_file_stats(self, dir_name: str, paper_id: str, suffix: str) -> Optional[Tuple[int, float]]:
        """Get file statistics (size and modification time).

        Args:
            dir_name: Directory name
            paper_id: Paper ID
            suffix: File suffix

        Returns:
            Tuple of (size in bytes, mtime timestamp) or None if file doesn't exist
        """
        filepath = self.workspace_root / dir_name / f"{paper_id}{suffix}"
        if filepath.exists():
            stat = filepath.stat()
            return (stat.st_size, stat.st_mtime)
        return None
