"""Workspace Manager for Paper Agent.

Manages the file system, directory structure, and maintains the paper ledger.
（论文代理的工作区管理器。负责管理文件系统、目录结构，并维护全局的论文账本/状态索引。）
"""

import os
import shutil
import tarfile
import zipfile
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json

# 初始化日志记录器
logger = logging.getLogger(__name__)


class WorkspaceManager:
    """Manages the paper workspace and maintains the global paper ledger.
    （管理论文工作区并维护全局的论文账本）
    """

    # =====================================================================
    # 目录名称常量定义 (根据最新的 tree 结构补全了 glossary 和 pdf)
    # =====================================================================
    TEX_SRC_DIR = 'tex'         # 存放原始 LaTeX 压缩包 (如 .tar.gz, .tgz)
    EN_MD_DIR = 'en'            # 存放解析后的英文 Markdown 文件
    ZH_MD_DIR = 'zh'            # 存放翻译后的中文 Markdown 文件
    JSON_CACHE_DIR = 'cache'    # 存放段落翻译的哈希缓存 (断点续传核心)
    TEMP_DIR = 'tmp'            # 存放临时文件 (如解压 tex 时的临时空间)
    GLOSSARY_DIR = 'glossary'   # 【新增】存放抽取出的全局术语表
    PDF_DIR = 'pdf'             # 【新增】存放原始 PDF 文件

    def __init__(self, workspace_root: str = 'papers'):
        """Initialize the workspace manager.

        Args:
            workspace_root: Root directory of the workspace (default: 'papers')
        """
        # 将传入的字符串路径转化为 pathlib.Path 对象，方便跨平台路径操作
        self.workspace_root = Path(workspace_root)
        
        # 1. 确保工作区的所有基础子目录都已创建
        self._ensure_directories()
        
        # 2. 初始化论文账本（Ledger），用于在内存中缓存所有论文的当前处理状态
        self._ledger: List[Dict] = []
        
        # 3. 首次实例化时自动扫描整个工作区，建立索引
        self._scan_workspace()

    def _ensure_directories(self):
        """Create all required directories if they don't exist.
        （防御性编程：如果工作区所需的目录缺失，则自动创建它们）
        """
        dirs = [
            self.workspace_root / self.TEX_SRC_DIR,
            self.workspace_root / self.EN_MD_DIR,
            self.workspace_root / self.ZH_MD_DIR,
            self.workspace_root / self.JSON_CACHE_DIR,
            self.workspace_root / self.TEMP_DIR,
            self.workspace_root / self.GLOSSARY_DIR,  # 同步 tree 结构
            self.workspace_root / self.PDF_DIR,       # 同步 tree 结构
        ]
        
        for d in dirs:
            # parents=True 允许连同父目录一起创建；exist_ok=True 表示如果目录已存在不会报错
            d.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {d}")

    def _scan_workspace(self):
        """Scan the workspace and build the paper ledger.
        （核心方法：扫描整个工作区构建账本。现在支持从 tex, pdf, en 任意目录识别论文，并自动去重）
        """
        self._ledger = []
        
        # 使用 set 集合来存储 paper_id，天然保证去重
        unique_paper_ids = set()

        # 1. 扫描 tex 目录寻找源码压缩包
        for ext in ['.tar.gz', '.tgz', '.zip']:
            for f in self.workspace_root.glob(f'{self.TEX_SRC_DIR}/*{ext}'):
                unique_paper_ids.add(self._extract_paper_id(f.name))
                
        # 2. 扫描 pdf 目录寻找 PDF 文件
        for f in self.workspace_root.glob(f'{self.PDF_DIR}/*.pdf'):
            # f.stem 获取不带后缀的文件名，例如 'leWM.pdf' 提取为 'leWM'
            unique_paper_ids.add(f.stem)
            
        # 3. 扫描 en 目录寻找英文 Markdown 文件
        for f in self.workspace_root.glob(f'{self.EN_MD_DIR}/*.md'):
            unique_paper_ids.add(f.stem)

        logger.debug(f"Unique paper IDs found: {list(unique_paper_ids)}")

        # 4. 遍历去重后的所有 paper_id，动态探针检查各个环节的文件是否存在
        # 使用 sorted() 让账本按字母顺序排列，方便后续展示或查阅
        for paper_id in sorted(unique_paper_ids):
            
            # 尝试寻找 tex 源文件，以确定 source_file 路径和 source_type
            source_file = None
            source_type = None
            has_tex = False

            for ext in ['.tar.gz', '.tgz', '.zip']:
                potential_tex = self.workspace_root / self.TEX_SRC_DIR / f"{paper_id}{ext}"
                if potential_tex.exists():
                    source_file = str(potential_tex)
                    source_type = ext.replace('.', '')
                    has_tex = True
                    break # 找到一种压缩包格式就停止寻找

            # 组装这篇论文的状态字典
            paper_info = {
                'paper_id': paper_id,
                # 注意：如果这篇论文只有 PDF 或 EN，这里的 source_file 和 type 将是 None
                'source_file': source_file, 
                'source_type': source_type, 
                'has_tex': has_tex,
                'has_en_md': self._has_file(self.EN_MD_DIR, paper_id, '.md'),
                'has_zh_md': self._has_file(self.ZH_MD_DIR, paper_id, '.md'),
                'has_meta': self._has_file(self.JSON_CACHE_DIR, paper_id, '_meta.json'),
                'has_glossary': self._has_file(self.GLOSSARY_DIR, paper_id, '_glossary.txt'),
                'has_pdf': self._has_file(self.PDF_DIR, paper_id, '.pdf'),
                'has_summary': False,  # V0.1: 暂不涉及全篇摘要功能
            }
            self._ledger.append(paper_info)

        # logger.info(f"Scanned workspace: {len(self._ledger)} unique papers found")

    def _extract_paper_id(self, filename: str) -> str:
        """Extract paper ID from source filename.
        （辅助方法：从源码压缩包名称中剥离后缀，提取出纯粹的 paper_id）
        """
        for ext in ['.tar.gz', '.tgz', '.zip']:
            if filename.endswith(ext):
                return filename[:-len(ext)]
        return filename

    def _has_file(self, dir_name: str, paper_id: str, suffix: str) -> bool:
        """Check if a file exists for the given paper.
        （通用检查文件是否存在的方法）
        """
        filepath = self.workspace_root / dir_name / f"{paper_id}{suffix}"
        return filepath.exists()

    def get_ledger(self) -> List[Dict]:
        """Get the current paper ledger."""
        return self._ledger

    def get_paper_info(self, paper_id: str) -> Optional[Dict]:
        """Get information for a specific paper.
        （从内存账本中查询单篇论文的详细状态字典）
        """
        for paper in self._ledger:
            if paper['paper_id'] == paper_id:
                return paper
        return None

    def get_source_file(self, paper_id: str) -> Optional[str]:
        """Get the path to the source file for a paper.
        （获取原始压缩包文件的绝对/相对路径）
        """
        paper_info = self.get_paper_info(paper_id)
        if paper_info:
            return paper_info['source_file']
        return None

    def get_en_md_path(self, paper_id: str) -> Path:
        """Get the path to the English markdown file."""
        return self.workspace_root / self.EN_MD_DIR / f"{paper_id}.md"

    def get_zh_md_path(self, paper_id: str) -> Path:
        """Get the path to the Chinese markdown file."""
        return self.workspace_root / self.ZH_MD_DIR / f"{paper_id}.md"

    def get_meta_cache_path(self, paper_id: str) -> Path:
        """Get the path to the metadata cache file.
        （获取断点续传 JSON 缓存文件的路径，如 cache/leWM_meta.json）
        """
        return self.workspace_root / self.JSON_CACHE_DIR / f"{paper_id}_meta.json"
    
    def get_glossary_path(self, paper_id: str) -> Path:
        """Get the path to the glossary file."""
        return self.workspace_root / self.GLOSSARY_DIR / f"{paper_id}_glossary.txt"

    def create_temp_dir(self, paper_id: str) -> Path:
        """Create a temporary directory for processing a paper.
        （为解析器 ParserEngine 提供一个干净的临时工作空间，防止多论文并发解析时文件冲突）
        """
        temp_dir = self.workspace_root / self.TEMP_DIR / paper_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    def cleanup_temp_dir(self, paper_id: str):
        """Remove the temporary directory for a paper.
        （清理临时空间，通常放在 try...finally 块中调用）
        """
        temp_dir = self.workspace_root / self.TEMP_DIR / paper_id
        if temp_dir.exists():
            # 递归删除整个临时文件夹及其内部文件
            shutil.rmtree(temp_dir)
            logger.debug(f"Cleaned up temp directory: {temp_dir}")

    def extract_archive(self, source_path: str, dest_dir: Path) -> bool:
        """Extract an archive file to the destination directory.
        （通用解压方法，支持 arXiv 常用的 .tar.gz 格式和 .zip 格式）
        """
        source_path = Path(source_path)
        try:
            if source_path.suffix == '.zip':
                with zipfile.ZipFile(source_path, 'r') as z:
                    z.extractall(dest_dir)
            # 处理 .tar.gz 或 .tgz，由于 .tar.gz 的 suffix 只有 .gz，需要特别判断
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
        （通用写文件方法，并自动确保父级目录存在，统一使用 utf-8 编码）
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.debug(f"Wrote file: {path}")

    def read_file(self, path: Path) -> Optional[str]:
        """Read content from a file.
        （通用读文件方法，统一使用 utf-8 编码读取）
        """
        if not path.exists():
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()

    def load_meta_cache(self, paper_id: str) -> Dict[str, str]:
        """Load metadata cache for a paper.
        （加载论文的段落翻译缓存字典。字典的 Key 是原文的 Hash，Value 是翻译结果）
        """
        cache_path = self.get_meta_cache_path(paper_id)
        if cache_path.exists():
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {} # 如果不存在缓存文件，返回空字典

    def save_meta_cache(self, paper_id: str, cache: Dict[str, str]):
        """Save metadata cache for a paper.
        （将当前的翻译缓存字典序列化落盘，使用缩进方便人类直接审查 JSON 文件）
        """
        cache_path = self.get_meta_cache_path(paper_id)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        # ensure_ascii=False 保证中文字符直接写入，不会变成 \uXXXX，方便人类阅读
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        logger.debug(f"Saved meta cache: {cache_path}")

    def refresh_ledger(self):
        """Rescan the workspace and update the ledger.
        （在翻译、解析等阶段性任务完成后调用，刷新内存账本）
        """
        self._scan_workspace()

    def get_file_stats(self, dir_name: str, paper_id: str, suffix: str) -> Optional[Tuple[int, float]]:
        """Get file statistics (size and modification time).
        （获取指定文件的统计信息：文件大小和最后修改时间戳）
        """
        filepath = self.workspace_root / dir_name / f"{paper_id}{suffix}"
        if filepath.exists():
            stat = filepath.stat()
            # st_size: 文件大小（字节）, st_mtime: 修改时间（Unix时间戳）
            return (stat.st_size, stat.st_mtime)
        return None