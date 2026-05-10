"""论文翻译与总结质量评估。

以研究生导师的视角，评估指定论文的中文翻译和结构化总结质量。

用法：
    python test_evaluate.py            # 默认评估 lewm
    python test_evaluate.py lewm       # 指定论文
    python test_evaluate.py attention  # 评估其他论文
"""

import json
import sys
import argparse
from pathlib import Path

from agent_framework.llm_client import LLMClient, LLMConfig
from agent_framework.workspace_manager import WorkspaceManager

# ===== 配置 =====
with open(Path(__file__).parent / "config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

base_config = {
    "base_url": cfg["base_url"],
    "api_key": cfg.get("api_key"),
    "timeout": cfg.get("timeout", 600),
}

SCORER_MODEL = "glm-5.1"

# ===== 翻译评估提示词 =====
TRANSLATE_EVAL_PROMPT = (
    "你是一位治学严谨的研究生导师，正在审阅学生提交的学术论文中文翻译作业。\n"
    "你对学术翻译要求很高，容不得糊弄。请从严打分，不要因为是 AI 辅助翻译就手下留情。\n\n"
    "评分原则：\n"
    "- 打满分的可能性极低。任何作品都存在可以改进的地方。\n"
    "- 9分已经是很高的评价，意味着只存在极细微的瑕疵。\n"
    "- 大多数合格作品的合理分数区间在 6-8 分。\n"
    "- 评语要先指出不足，再肯定优点，不要一上来就夸。\n\n"
    "评分维度（每项 1-10 分）：\n"
    "1. 完整性：翻译是否覆盖了原文所有内容，有无段落遗漏或大面积省略\n"
    "2. 术语准确性：专业术语的翻译是否准确统一，是否符合该领域的通行译法\n"
    "3. 表达流畅性：中文语句是否通顺自然，是否符合学术论文的语言风格\n"
    "4. 忠实度：是否忠实于原文含义，有无曲解、过度意译或添加主观发挥\n"
    "5. 格式规范：是否保持原文的结构层次（标题、段落、列表等）\n\n"
    "严格按以下 JSON 格式输出，不要输出其他内容：\n"
    '{"完整性": 分数, "术语准确性": 分数, "表达流畅性": 分数, "忠实度": 分数, "格式规范": 分数, "总分": 分数, "评语": "200字以内的综合评语，先指出不足，再肯定优点"}'
)

# ===== 总结评估提示词 =====
SUMMARY_EVAL_PROMPT = (
    "你是一位治学严谨的研究生导师，正在审阅学生对一篇学术论文撰写的结构化总结报告。\n"
    "你对学生的文献综述能力要求很高，敷衍了事的总结过不了你这关。\n"
    "请从严打分，不要因为是 AI 辅助生成就降低标准。\n\n"
    "评分原则：\n"
    "- 打满分的可能性极低。再好的总结也总有可以更精确的地方。\n"
    "- 9分意味着接近完美，只有极细微的表述可以优化。\n"
    "- 大多数合格总结的合理分数区间在 6-8 分。\n"
    "- 评语要先指出不足，再肯定优点，不要一上来就夸。\n\n"
    "评分维度（每项 1-10 分）：\n"
    "1. 内容完整性：是否涵盖了论文的核心内容（方法动机、方法设计、实验结果），有无重要遗漏\n"
    "2. 方法理解深度：对论文方法的理解是否准确深入，是否抓住了核心创新点，有无误解或表面化\n"
    "3. 逻辑清晰度：总结的结构是否清晰，各部分之间是否有逻辑关联，层次是否分明\n"
    "4. 信息提炼能力：能否从原文中准确提炼关键信息，区分主次，而非简单摘抄\n"
    "5. 学术规范性：语言表达是否符合学术写作规范，用词是否严谨\n\n"
    "严格按以下 JSON 格式输出，不要输出其他内容：\n"
    '{"内容完整性": 分数, "方法理解深度": 分数, "逻辑清晰度": 分数, "信息提炼能力": 分数, "学术规范性": 分数, "总分": 分数, "评语": "200字以内的综合评语，先指出不足，再肯定优点"}'
)


def parse_score_reply(reply: str) -> dict:
    """解析 LLM 返回的评分 JSON。"""
    import re
    text = reply.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        return json.loads(json_match.group())
    return {"raw_reply": reply}


def evaluate_translation(llm: LLMClient, en_text: str, zh_text: str) -> dict:
    """评估中文翻译质量。"""
    # 截取原文前 3000 字符作为参考对照，避免超出上下文
    messages = [
        {"role": "system", "content": TRANSLATE_EVAL_PROMPT},
        {"role": "user", "content": (
            f"【英文原文（前3000字）】\n{en_text[:3000]}\n\n"
            f"【中文译文（全文）】\n{zh_text}"
        )},
    ]
    reply = llm.chat(messages, temperature=0.0, model=SCORER_MODEL)
    return parse_score_reply(reply)


def evaluate_summary(llm: LLMClient, zh_text: str, summary_text: str) -> dict:
    """评估结构化总结质量。"""
    # 截取中文译文前 3000 字符作为原文参考
    messages = [
        {"role": "system", "content": SUMMARY_EVAL_PROMPT},
        {"role": "user", "content": (
            f"【论文原文参考（前3000字）】\n{zh_text[:3000]}\n\n"
            f"【学生撰写的总结报告】\n{summary_text}"
        )},
    ]
    reply = llm.chat(messages, temperature=0.0, model=SCORER_MODEL)
    return parse_score_reply(reply)


def _visual_len(s: str) -> int:
    """计算字符串的显示宽度（中文字符占 2 列）。"""
    width = 0
    for ch in s:
        width += 2 if "一" <= ch <= "鿿" or ch in "，。、；：！？（）【】" else 1
    return width


def _pad_right(s: str, target_width: int) -> str:
    """按显示宽度右填充空格。"""
    diff = target_width - _visual_len(s)
    return s + " " * max(diff, 0)


def print_score_table(title: str, score: dict, dimension_names: list):
    """打印单个评分表格。"""
    max_dim_width = max(_visual_len(d) for d in dimension_names)
    max_dim_width = max(max_dim_width, _visual_len("总分"))
    line_w = max_dim_width + 18

    print(f"\n{'─' * (line_w + 4)}")
    print(f"  {title}")
    print(f"{'─' * (line_w + 4)}")

    if "raw_reply" in score:
        print(f"  评分解析失败，原始回复：\n  {score['raw_reply'][:300]}")
        return

    total = 0
    for dim in dimension_names:
        val = score.get(dim, "?")
        print(f"  {_pad_right(dim, max_dim_width)}  {val:>3} / 10")
        if isinstance(val, (int, float)):
            total += val

    print(f"  {'·' * (line_w - 2)}")
    print(f"  {_pad_right('总分', max_dim_width)}  {total:>3} / {len(dimension_names) * 10}")

    comment = score.get("评语", "")
    if comment:
        print(f"\n  评语：{comment}")


def main():
    parser = argparse.ArgumentParser(description="论文翻译与总结质量评估")
    parser.add_argument("paper", nargs="?", default="lewm", help="论文 ID（默认: lewm）")
    args = parser.parse_args()

    paper_id = args.paper
    workspace = WorkspaceManager("papers")

    # 定位文件
    en_path = workspace.get_en_md_path(paper_id)
    zh_path = workspace.get_zh_md_path(paper_id)
    summary_path = workspace.workspace_root / "summary" / f"{paper_id}_summary.md"

    en_text = workspace.read_file(en_path)
    zh_text = workspace.read_file(zh_path)
    summary_text = workspace.read_file(summary_path)

    # 报告文件状态
    print(f"论文 ID: {paper_id}")
    print(f"英文文件: {en_path}  {'✓' if en_text else '✗'}")
    print(f"中文翻译: {zh_path}  {'✓' if zh_text else '✗'}")
    print(f"结构总结: {summary_path}  {'✓' if summary_text else '✗'}")

    if not en_text and not zh_text:
        print(f"\n错误：论文 {paper_id} 的英文和中文文件均不存在，无法评估。")
        sys.exit(1)

    llm = LLMClient(LLMConfig(model="dummy", **base_config))

    # 评估翻译
    translate_dims = ["完整性", "术语准确性", "表达流畅性", "忠实度", "格式规范"]
    if zh_text:
        if en_text:
            print(f"\n[评估中] 翻译质量 ...")
            try:
                t_score = evaluate_translation(llm, en_text, zh_text)
                print_score_table("翻译质量评分", t_score, translate_dims)
            except Exception as exc:
                print(f"  翻译评估失败: {exc}")
        else:
            print("\n跳过翻译评估（缺少英文原文作为对照）")
    else:
        print(f"\n未找到中文翻译文件 {zh_path}，跳过翻译评估")

    # 评估总结
    summary_dims = ["内容完整性", "方法理解深度", "逻辑清晰度", "信息提炼能力", "学术规范性"]
    if summary_text:
        source_text = zh_text or en_text
        if source_text:
            print(f"\n[评估中] 总结质量 ...")
            try:
                s_score = evaluate_summary(llm, source_text, summary_text)
                print_score_table("总结质量评分", s_score, summary_dims)
            except Exception as exc:
                print(f"  总结评估失败: {exc}")
        else:
            print("\n跳过总结评估（缺少原文作为对照）")
    else:
        print(f"\n未找到总结文件 {summary_path}，跳过总结评估")

    # 汇总
    t_total = len(translate_dims) * 10
    s_total = len(summary_dims) * 10
    col = max(_visual_len("翻译总分"), _visual_len("总结总分"))

    print(f"\n{'─' * 36}")
    print(f"  评估汇总 — {paper_id}")
    print(f"{'─' * 36}")

    if zh_text and en_text:
        try:
            ts = sum(v for d in translate_dims if isinstance(v := t_score.get(d), (int, float)))
            print(f"  {_pad_right('翻译总分', col)}  {ts:>3} / {t_total}")
        except NameError:
            print(f"  {_pad_right('翻译总分', col)}  评估失败")

    if summary_text and (zh_text or en_text):
        try:
            ss = sum(v for d in summary_dims if isinstance(v := s_score.get(d), (int, float)))
            print(f"  {_pad_right('总结总分', col)}  {ss:>3} / {s_total}")
        except NameError:
            print(f"  {_pad_right('总结总分', col)}  评估失败")

    print()


if __name__ == "__main__":
    main()
