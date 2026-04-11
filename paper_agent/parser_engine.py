"""TeX Parser Engine for Paper Agent.

Converts TeX source files to Markdown format using pylatexenc.
"""

import re
import logging
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)


class ParserEngine:
    """Parses TeX source files and converts them to Markdown."""

    # Key sections to extract (in order of preference)
    KEY_SECTIONS = [
        'abstract',
        'introduction',
        'related',
        'method',
        'approach',
        'background',
        'experiment',
        'result',
        'conclusion',
        'discussion',
    ]

    def __init__(self, workspace_root: Path):
        """Initialize the parser engine.

        Args:
            workspace_root: Path to the workspace root
        """
        self.workspace_root = workspace_root

    def parse_archive(self, source_path: str, temp_dir: Path) -> Optional[str]:
        """Parse a TeX archive and return the concatenated content.

        Args:
            source_path: Path to the source archive
            temp_dir: Temporary directory for extraction

        Returns:
            Concatenated TeX content as a string, or None if parsing failed
        """
        # Extract archive
        import tarfile
        import zipfile

        source_path = Path(source_path)
        try:
            if source_path.suffix == '.zip':
                with zipfile.ZipFile(source_path, 'r') as z:
                    z.extractall(temp_dir)
            else:
                with tarfile.open(source_path, 'r:*') as t:
                    t.extractall(temp_dir)
        except Exception as e:
            logger.error(f"Failed to extract archive: {e}")
            return None

        # Find main.tex
        main_tex = temp_dir / 'main.tex'
        if not main_tex.exists():
            # Try to find any .tex file
            tex_files = list(temp_dir.rglob('*.tex'))
            if tex_files:
                main_tex = tex_files[0]
                logger.info(f"Using {main_tex.relative_to(temp_dir)} as main file")
            else:
                logger.error(f"No .tex file found in {temp_dir}")
                return None

        # Parse and merge
        try:
            content = self._merge_tex_files(main_tex, temp_dir)
            return content
        except Exception as e:
            logger.error(f"Failed to parse TeX files: {e}")
            return None

    def _merge_tex_files(self, tex_path: Path, base_dir: Path, depth: int = 0, visited: Optional[set] = None) -> str:
        """
        递归解析并合并 TeX 文件。
        通过展开 \input{...} 和 \include{...} 指令，将多文件组合成一个完整的长字符串。
        """
        if visited is None:
            visited = set()

        if depth > 20:
            logger.warning(f"达到最大递归深度，强制停止于: {tex_path}")
            return ""

        try:
            canonical = tex_path.resolve().as_posix()
        except Exception:
            canonical = str(tex_path)

        if canonical in visited:
            logger.debug(f"跳过已解析过的文件: {tex_path}")
            return ""

        visited.add(canonical)

        logger.debug(f"正在解析: {tex_path.relative_to(base_dir) if tex_path.is_relative_to(base_dir) else tex_path}")

        try:
            with open(tex_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            logger.error(f"读取文件失败 {tex_path}: {e}")
            return ""

        def expand_match(match):
            cmd = match.group(1)
            filename = match.group(2)
            
            if filename.endswith('.tex'):
                filename = filename[:-4]

            input_path = tex_path.parent / f"{filename}.tex"

            if not input_path.exists():
                input_path = tex_path.parent / 'sections' / f"{filename}.tex"

            if input_path.exists():
                return self._merge_tex_files(input_path, base_dir, depth + 1, visited)
            else:
                logger.debug(f"找不到引用的子文件: \\{cmd}{{{filename}}}")
                return "" 

        # 修复后的正则：捕获组1为指令，捕获组2为文件名
        pattern = r'\\(input|include)\{([^}]+)\}'
        merged_content = re.sub(pattern, lambda m: expand_match(m), content)

        return merged_content

    def tex_to_markdown(self, tex_content: str) -> str:
        """Convert TeX content to Markdown format using pylatexenc."""
        try:
            from pylatexenc.latex2text import LatexNodes2Text
            from pylatexenc.latexwalker import LatexWalker  # 🌟 新增导入：底层解析器
        except ImportError:
            error_msg = "pylatexenc 库未安装。请在终端运行: pip install pylatexenc"
            logger.error(error_msg)
            return error_msg

        # =====================================================================
        # 1. 针对 math_command 的特殊处理 (提取数学宏定义)
        # =====================================================================
        macro_lines = []
        for line in tex_content.split('\n'):
            if re.match(r'^\s*\\(?:newcommand|renewcommand|def|DeclareMathOperator)\b', line):
                macro_lines.append(line.strip())

        # =====================================================================
        # 2. 混合预处理 (保留 Markdown 标题结构)
        # =====================================================================
        tex_content = re.sub(r'\\section\*?\{((?:[^{}]|\{[^{}]*\})*)\}', r'\n\n# \1\n\n', tex_content)
        tex_content = re.sub(r'\\subsection\*?\{((?:[^{}]|\{[^{}]*\})*)\}', r'\n\n## \1\n\n', tex_content)
        tex_content = re.sub(r'\\subsubsection\*?\{((?:[^{}]|\{[^{}]*\})*)\}', r'\n\n### \1\n\n', tex_content)

        # =====================================================================
        # 3. 核心降噪与转换 (pylatexenc 容错模式) 🌟🌟🌟 这里是关键修改
        # =====================================================================
        try:
            # 第一步：使用 LatexWalker 构建语法树，强制开启 tolerant_parsing=True 忽略所有语法报错！
            walker = LatexWalker(tex_content, tolerant_parsing=True)
            nodes, pos, len_ = walker.get_latex_nodes()

            # 第二步：将安全的节点树转换为纯文本
            converter = LatexNodes2Text(
                math_mode='verbatim',  # 保持公式不动
                keep_comments=False,   # 剔除注释
                strict_latex_spaces=True
            )
            md_text = converter.nodelist_to_text(nodes)

        except Exception as e:
            logger.error(f"pylatexenc 解析时发生异常 (回退为原生文本): {e}")
            md_text = tex_content

        # =====================================================================
        # 4. 后处理与组装
        # =====================================================================
        md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()

        final_markdown = ""
        if macro_lines:
            final_markdown += "\n"
            final_markdown += "```latex\n" + "\n".join(macro_lines) + "\n```\n\n"

        final_markdown += md_text

        return final_markdown

    def parse_to_markdown(self, source_path: str, temp_dir: Path) -> Optional[str]:
        """Full pipeline: extract archive and convert to Markdown.

        Args:
            source_path: Path to the source archive
            temp_dir: Temporary directory for extraction

        Returns:
            Markdown content or None if parsing failed
        """
        # Parse and merge TeX files
        tex_content = self.parse_archive(source_path, temp_dir)
        if tex_content is None:
            return None

        # Convert to Markdown
        md_content = self.tex_to_markdown(tex_content)

        return md_content