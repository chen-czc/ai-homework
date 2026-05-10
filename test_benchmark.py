"""技能处理耗时基准测试。

对 pdf_parse、translate、summarize 三个技能分别执行 N 次，统计平均耗时。
同时记录论文的页数、段落数等基本信息。

用法：
    python test_benchmark.py            # 默认测试 lewm，重复 3 次
    python test_benchmark.py lewm 5     # 指定论文和重复次数
"""

import json
import sys
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional

from agent_framework.base import SkillContext, SkillResult
from agent_framework.llm_client import LLMClient, LLMConfig
from agent_framework.workspace_manager import WorkspaceManager
from agent_framework.skills.pdf_parse import PdfParseSkill
from agent_framework.skills.translate import TranslateSkill
from agent_framework.skills.summarize import SummarizeSkill

# ===== 配置 =====
with open(Path(__file__).parent / "config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

llm_client = LLMClient(LLMConfig(
    base_url=cfg["base_url"],
    model=cfg["model"],
    api_key=cfg.get("api_key"),
    timeout=cfg.get("timeout", 600),
))

logger = logging.getLogger("benchmark")

# 技能→模型映射，与 run_paper_agent.py 保持一致
SKILL_MODELS = {
    "pdf_parse": "glm-5.1",
    "translate": "glm-4.7-flash",
    "summarize": "glm-5.1",
}


def count_pdf_pages(pdf_path: Path) -> int:
    """统计 PDF 页数。"""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def count_paragraphs(text: str) -> int:
    """统计段落数（以空行分隔）。"""
    return len([p for p in text.split("\n\n") if p.strip()])


def run_skill_once(
    skill,
    context: SkillContext,
    paper_ids: List[str],
    model: Optional[str],
) -> tuple:
    """执行一次技能，返回 (耗时秒, SkillResult)。"""
    payload = {"_active_model": model}
    start = time.time()
    result = skill.run(context, paper_ids, payload)
    elapsed = time.time() - start
    return elapsed, result


def benchmark_pdf_parse(
    context: SkillContext,
    paper_id: str,
    repeat: int,
) -> dict:
    """基准测试 pdf_parse。"""
    pdf_path = context.workspace_manager.workspace_root / "pdf" / f"{paper_id}.pdf"
    if not pdf_path.exists():
        return {"error": f"PDF 文件不存在: {pdf_path}"}

    pages = count_pdf_pages(pdf_path)
    skill = PdfParseSkill()
    model = SKILL_MODELS["pdf_parse"]

    times = []
    for i in range(repeat):
        print(f"  第 {i + 1}/{repeat} 次 ...", end="", flush=True)
        elapsed, result = run_skill_once(skill, context, [paper_id], model)
        ok = paper_id in result.success
        print(f" {'OK' if ok else 'FAIL'} ({elapsed:.1f}s)")
        if ok:
            times.append(elapsed)
        else:
            err_msg = result.failed[0][1] if result.failed else "unknown"
            print(f"    错误: {err_msg}")

    return {
        "pages": pages,
        "times": times,
        "avg": sum(times) / len(times) if times else 0,
    }


def benchmark_translate(
    context: SkillContext,
    paper_id: str,
    repeat: int,
) -> dict:
    """基准测试 translate。"""
    en_path = context.workspace_manager.get_en_md_path(paper_id)
    en_text = context.workspace_manager.read_file(en_path)
    if not en_text:
        return {"error": f"英文文件不存在: {en_path}"}

    paragraphs = count_paragraphs(en_text)
    chars = len(en_text)
    skill = TranslateSkill()
    model = SKILL_MODELS["translate"]

    times = []
    for i in range(repeat):
        print(f"  第 {i + 1}/{repeat} 次 ...", end="", flush=True)
        elapsed, result = run_skill_once(skill, context, [paper_id], model)
        ok = paper_id in result.success
        print(f" {'OK' if ok else 'FAIL'} ({elapsed:.1f}s)")
        if ok:
            times.append(elapsed)
        else:
            err_msg = result.failed[0][1] if result.failed else "unknown"
            print(f"    错误: {err_msg}")

    return {
        "paragraphs": paragraphs,
        "chars": chars,
        "times": times,
        "avg": sum(times) / len(times) if times else 0,
    }


def benchmark_summarize(
    context: SkillContext,
    paper_id: str,
    repeat: int,
) -> dict:
    """基准测试 summarize。"""
    # 检查输入文本
    zh_path = context.workspace_manager.get_zh_md_path(paper_id)
    en_path = context.workspace_manager.get_en_md_path(paper_id)
    source_text = context.workspace_manager.read_file(zh_path) or context.workspace_manager.read_file(en_path)
    if not source_text:
        return {"error": f"无可读取的文本文件 ({zh_path} 或 {en_path})"}

    paragraphs = count_paragraphs(source_text)
    source = "中文" if context.workspace_manager.read_file(zh_path) else "英文"
    skill = SummarizeSkill()
    model = SKILL_MODELS["summarize"]

    times = []
    for i in range(repeat):
        print(f"  第 {i + 1}/{repeat} 次 ...", end="", flush=True)
        elapsed, result = run_skill_once(skill, context, [paper_id], model)
        ok = paper_id in result.success
        print(f" {'OK' if ok else 'FAIL'} ({elapsed:.1f}s)")
        if ok:
            times.append(elapsed)
        else:
            err_msg = result.failed[0][1] if result.failed else "unknown"
            print(f"    错误: {err_msg}")

    return {
        "paragraphs": paragraphs,
        "source": source,
        "times": times,
        "avg": sum(times) / len(times) if times else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="技能处理耗时基准测试")
    parser.add_argument("paper", nargs="?", default="lewm", help="论文 ID（默认: lewm）")
    parser.add_argument("-n", "--repeat", type=int, default=3, help="重复次数（默认: 3）")
    args = parser.parse_args()

    paper_id = args.paper
    repeat = args.repeat
    workspace = WorkspaceManager("papers")
    context = SkillContext(workspace_manager=workspace, llm_client=llm_client, logger=logger)

    print(f"{'─' * 56}")
    print(f"  技能基准测试 — 论文: {paper_id}  重复: {repeat} 次")
    print(f"{'─' * 56}")

    # 检查文件状态
    pdf_path = workspace.workspace_root / "pdf" / f"{paper_id}.pdf"
    en_path = workspace.get_en_md_path(paper_id)
    zh_path = workspace.get_zh_md_path(paper_id)
    print(f"  PDF:  {pdf_path}  {'✓' if pdf_path.exists() else '✗'}")
    print(f"  英文: {en_path}  {'✓' if workspace.read_file(en_path) else '✗'}")
    print(f"  中文: {zh_path}  {'✓' if workspace.read_file(zh_path) else '✗'}")

    # 1. pdf_parse
    print(f"\n[1/3] pdf_parse (模型: {SKILL_MODELS['pdf_parse']})")
    pdf_result = benchmark_pdf_parse(context, paper_id, repeat)

    # 2. translate（依赖 pdf_parse 输出）
    print(f"\n[2/3] translate (模型: {SKILL_MODELS['translate']})")
    trans_result = benchmark_translate(context, paper_id, repeat)

    # 3. summarize（依赖 translate 输出）
    print(f"\n[3/3] summarize (模型: {SKILL_MODELS['summarize']})")
    summ_result = benchmark_summarize(context, paper_id, repeat)

    # 汇总表格
    rows = []

    if "error" not in pdf_result:
        rows.append({
            "skill": "pdf_parse",
            "info": f"{pdf_result['pages']} 页",
            "model": SKILL_MODELS["pdf_parse"],
            "avg": pdf_result["avg"],
            "times": pdf_result["times"],
        })

    if "error" not in trans_result:
        rows.append({
            "skill": "translate",
            "info": f"{trans_result['paragraphs']} 段, {trans_result['chars']} 字符",
            "model": SKILL_MODELS["translate"],
            "avg": trans_result["avg"],
            "times": trans_result["times"],
        })

    if "error" not in summ_result:
        rows.append({
            "skill": "summarize",
            "info": f"{summ_result['paragraphs']} 段 ({summ_result['source']})",
            "model": SKILL_MODELS["summarize"],
            "avg": summ_result["avg"],
            "times": summ_result["times"],
        })

    # 按显示宽度对齐（中文占 2 列）
    def _vl(s: str) -> int:
        return sum(2 if "一" <= ch <= "鿿" or ch in "，。、；：！？（）【】" else 1 for ch in s)

    def _pad(s: str, w: int) -> str:
        return s + " " * max(w - _vl(s), 0)

    # 计算各列宽度
    col_skill = max(_vl(r["skill"]) for r in rows) if rows else 10
    col_info = max(_vl(r["info"]) for r in rows) if rows else 10
    col_model = max(_vl(r["model"]) for r in rows) if rows else 10

    sep_w = col_skill + col_info + col_model + 12 + 6  # 12=间隔, 6=耗时列
    line = "─" * sep_w

    print(f"\n{'═' * sep_w}")
    print(f"  汇总结果 — {paper_id}  ({repeat} 次平均)")
    print(f"{'═' * sep_w}")

    col_n = 4  # "次数" 列宽（数字最多 2 位）
    header_n = _pad("次数", col_n)

    sep_w = col_skill + col_info + col_model + col_n + 14 + 8  # 14=间隔, 8=耗时列
    line = "─" * sep_w

    print(f"\n{'═' * sep_w}")
    print(f"  汇总结果 — {paper_id}")
    print(f"{'═' * sep_w}")

    print(f"  {_pad('技能', col_skill)}  {_pad('论文信息', col_info)}  {_pad('模型', col_model)}  {header_n}  {'平均耗时':>8}")
    print(f"  {line}")

    for r in rows:
        n = len(r["times"])
        print(f"  {_pad(r['skill'], col_skill)}  {_pad(r['info'], col_info)}  {_pad(r['model'], col_model)}  {n:>{col_n}}  {r['avg']:>7.1f}s")
        detail = "  ".join(f"{x:.1f}s" for x in r["times"])
        print(f"  {' ' * col_skill}  各次: {detail}")

    print()


if __name__ == "__main__":
    main()
