"""TeX Parser Engine for Paper Agent.

Converts TeX source files to Markdown format.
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
        """Recursively merge TeX files by expanding \\input and \\include directives.

        Args:
            tex_path: Path to the TeX file
            base_dir: Base directory for resolving relative paths
            depth: Recursion depth (to prevent infinite loops)
            visited: Set of already visited files

        Returns:
            Merged TeX content
        """
        if visited is None:
            visited = set()

        if depth > 20:
            logger.warning(f"Maximum recursion depth reached at {tex_path}")
            return ""

        # Canonical path to prevent duplicates
        try:
            canonical = tex_path.resolve().as_posix()
        except Exception:
            canonical = str(tex_path)

        if canonical in visited:
            logger.debug(f"Skipping already visited file: {tex_path}")
            return ""

        visited.add(canonical)

        logger.debug(f"Parsing: {tex_path.relative_to(base_dir) if tex_path.is_relative_to(base_dir) else tex_path}")

        try:
            with open(tex_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            logger.error(f"Failed to read {tex_path}: {e}")
            return ""

        # Expand \input{...} and \include{...}
        # Match both \input{file} and \input{file.tex}
        def expand_match(match):
            cmd = match.group(1)
            filename = match.group(2)
            # Remove .tex extension if present
            if filename.endswith('.tex'):
                filename = filename[:-4]

            # Try to find the file
            input_path = tex_path.parent / f"{filename}.tex"

            # Also try sections/ directory
            if not input_path.exists():
                input_path = tex_path.parent / 'sections' / f"{filename}.tex"

            if input_path.exists():
                return self._merge_tex_files(input_path, base_dir, depth + 1, visited)
            else:
                logger.debug(f"Could not find \\{cmd}{{{filename}}}")
                return ""  # Remove the directive

        # Pattern for \input{file} or \include{file}
        pattern = r'\\(?:input|include)\{([^}]+)\}'
        merged_content = re.sub(pattern, lambda m: expand_match(m), content)

        return merged_content

    def tex_to_markdown(self, tex_content: str) -> str:
        """Convert TeX content to Markdown format.

        Args:
            tex_content: Raw TeX content

        Returns:
            Markdown formatted content
        """
        lines = tex_content.split('\n')
        md_lines = []

        for line in lines:
            # Skip comments
            line = re.sub(r'%.*$', '', line).strip()
            if not line:
                continue

            # Convert section headers
            # \section{Title} -> # Title
            if '\\section{' in line:
                match = re.search(r'\\section\{([^}]*)\}', line)
                if match:
                    md_lines.append(f"# {match.group(1)}")
                    continue

            # \subsection{Title} -> ## Title
            if '\\subsection{' in line:
                match = re.search(r'\\subsection\{([^}]*)\}', line)
                if match:
                    md_lines.append(f"## {match.group(1)}")
                    continue

            # \subsubsection{Title} -> ### Title
            if '\\subsubsection{' in line:
                match = re.search(r'\\subsubsection\{([^}]*)\}', line)
                if match:
                    md_lines.append(f"### {match.group(1)}")
                    continue

            # Convert equations to Markdown format
            # \begin{equation} ... \end{equation} -> $$ ... $$
            if '\\begin{equation}' in line:
                md_lines.append('$$')
                continue
            if '\\end{equation}' in line:
                md_lines.append('$$')
                continue

            # Inline math: $...$ -> $...$ (keep as is)
            # Remove \begin{...} environments that we don't handle
            if line.startswith('\\begin{') and not 'equation' in line:
                continue
            if line.startswith('\\end{') and not 'equation' in line:
                continue

            # Skip common LaTeX commands
            if re.match(r'\\(?:documentclass|usepackage|newcommand|renewcommand|title|author|date|maketitle)', line):
                continue

            # Clean up remaining LaTeX commands (simple)
            # Remove \textbf{...}, \textit{...}, etc.
            line = re.sub(r'\\textbf\{([^}]*)\}', r'**\1**', line)
            line = re.sub(r'\\textit\{([^}]*)\}', r'*\1*', line)
            line = re.sub(r'\\texttt\{([^}]*)\}', r'`\1`', line)

            # Handle citations: \cite{...} -> [?]
            line = re.sub(r'\\cite\{[^}]*\}', '[?]', line)

            # Handle references: \ref{...} -> ?
            line = re.sub(r'\\ref\{[^}]*\}', '?', line)

            # Handle figure/table references: \ref{fig:...} or \ref{tab:...}
            line = re.sub(r'\\ref\{(?:fig|tab):[^}]*\}', '[?]', line)

            # Remove remaining LaTeX commands (simple heuristic)
            line = re.sub(r'\\[a-zA-Z]+(\{[^}]*\}|\[[^]]*\])*', '', line)

            # Clean up extra whitespace
            line = ' '.join(line.split())

            if line:
                md_lines.append(line)

        # Add paragraph breaks
        result = '\n\n'.join(md_lines)

        return result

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
