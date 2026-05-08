"""全文翻译多模型对比测试。

用多个 GLM 模型分别翻译同一篇论文，再用 glm-5.1 统一打分，记录翻译耗时。

用法：
    python test_translate.py
"""

import json
import time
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
TRANSLATE_MODELS = [
    "glm-4.5",
    "glm-4.5-air",
    "glm-4.6",
    "glm-4.7",
    "glm-4.7-flash",
    "glm-5",
    "glm-5-turbo",
    "glm-5.1",
]
PAPER_ID = "lewm"

SCORE_SYSTEM_PROMPT = (
    "你是一位资深学术翻译评审专家。请对以下英文学术论文的中文译文进行打分。\n"
    "评分维度（每项 1-10 分）：\n"
    "1. 完整性：是否完整翻译了所有内容，有无遗漏\n"
    "2. 准确性：术语翻译是否准确，有无误译\n"
    "3. 流畅性：中文表达是否自然流畅，是否符合学术风格\n"
    "4. 格式规范：是否保持了「中文译名 (English Term)」格式\n\n"
    "严格按以下 JSON 格式输出，不要输出其他内容：\n"
    '{"完整性": 分数, "准确性": 分数, "流畅性": 分数, "格式规范": 分数, "总分": 分数, "评语": "简短评语"}'
)


def translate_with_model(llm_client: LLMClient, model: str, combined_text: str) -> dict:
    """用指定模型翻译全文，返回结果和耗时。"""
    start = time.time()
    reply = llm_client.translate(combined_text, model=model)
    elapsed = time.time() - start

    zh_paragraphs = [p.strip() for p in reply.split("\n\n---\n\n") if p.strip()]
    return {
        "model": model,
        "reply": reply,
        "zh_paragraphs_count": len(zh_paragraphs),
        "elapsed_sec": round(elapsed, 1),
    }


def score_translation(llm_client: LLMClient, en_text: str, zh_text: str) -> dict:
    """用评分模型对译文打分。"""
    messages = [
        {"role": "system", "content": SCORE_SYSTEM_PROMPT},
        {"role": "user", "content": f"【英文原文（前3000字）】\n{en_text[:3000]}\n\n【中文译文】\n{zh_text}"},
    ]
    reply = llm_client.chat(messages, temperature=0.0, model=SCORER_MODEL)

    try:
        match = reply.strip()
        if match.startswith("```"):
            match = match.split("\n", 1)[-1].rsplit("```", 1)[0]
        import re
        json_match = re.search(r"\{[\s\S]*\}", match)
        if json_match:
            return json.loads(json_match.group())
    except (json.JSONDecodeError, ValueError):
        pass
    return {"raw_reply": reply}


def main():
    workspace = WorkspaceManager("papers")
    en_path = workspace.get_en_md_path(PAPER_ID)
    en_text = workspace.read_file(en_path)

    if not en_text:
        print(f"错误：未找到英文文件 {en_path}")
        return

    paragraphs = [p.strip() for p in en_text.split("\n\n") if p.strip()]
    combined = "\n\n---\n\n".join(paragraphs)

    print(f"论文: {PAPER_ID}")
    print(f"英文文件: {en_path}")
    print(f"总段落数: {len(paragraphs)}")
    print(f"总字符数: {len(en_text)}")
    print()

    # 创建共享 LLM 客户端
    llm_client = LLMClient(LLMConfig(model="dummy", **base_config))

    results = []

    # ===== 阶段1: 各模型翻译 =====
    for model in TRANSLATE_MODELS:
        print(f"[翻译中] 模型: {model} ...")
        try:
            result = translate_with_model(llm_client, model, combined)
            results.append(result)
            print(f"  完成: {result['zh_paragraphs_count']} 段, 耗时 {result['elapsed_sec']}s")

            # 保存译文
            output_path = Path(f"papers/zh/test_{PAPER_ID}_{model.replace('.', '_')}.md")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(result["reply"], encoding="utf-8")
            print(f"  已保存: {output_path}")
        except Exception as exc:
            print(f"  失败: {exc}")
            results.append({"model": model, "error": str(exc)})
        print()

    # ===== 阶段2: 统一评分 =====
    print("=" * 60)
    print(f"评分模型: {SCORER_MODEL}")
    print("=" * 60)

    for result in results:
        if "error" in result:
            print(f"\n{result['model']}: 翻译失败，跳过评分")
            continue

        model_name = result["model"]
        print(f"\n[评分中] {model_name} ...")
        try:
            score = score_translation(llm_client, en_text, result["reply"])
            result["score"] = score
            if "总分" in score:
                print(f"  总分: {score['总分']}/10  |  完整:{score.get('完整性', '?')} "
                      f"准确:{score.get('准确性', '?')} 流畅:{score.get('流畅性', '?')} "
                      f"格式:{score.get('格式规范', '?')}")
                print(f"  评语: {score.get('评语', '')}")
            else:
                print(f"  评分解析失败，原始回复: {score.get('raw_reply', '')[:200]}")
        except Exception as exc:
            print(f"  评分失败: {exc}")

    # ===== 汇总 =====
    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)
    print(f"{'模型':<18} {'段落数':>6} {'耗时':>8} {'总分':>6}")
    print("-" * 42)
    for r in results:
        if "error" in r:
            print(f"{r['model']:<18} {'失败':>6}")
            continue
        score_val = r.get("score", {}).get("总分", "?")
        print(f"{r['model']:<18} {r['zh_paragraphs_count']:>6} {r['elapsed_sec']:>7.1f}s {score_val:>6}")


if __name__ == "__main__":
    main()
