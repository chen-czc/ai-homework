"""可交互运行示例：随机输入 -> 意图判断 -> 动态 pipeline -> 结果输出。

这个示例展示完整闭环：
1) 启动并初始化 Agent；
2) 接收用户自然语言输入；
3) 规划代理（IntentRouter）做意图识别；
4) 执行代理（ResearchPaperAgent）按动态 pipeline 执行技能；
5) 若无可用技能，则回退到通用 LLM 对话。
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any

from agent_framework import ConversationMemory, IntentRouter, ModelSelector, ResearchPaperAgent, RouteDecision
from agent_framework.llm_client import LLMClient, LLMConfig
from agent_framework.workspace_manager import WorkspaceManager


def _print_welcome() -> None:
    """打印启动说明。"""
    print("\n===== Paper Agent (Interactive) =====")
    print("输入示例：")
    print("- 翻译 test")
    print("- 总结 leWM")
    print("- 比较 test 和 leWM")
    print("- 帮我解释一下 diffusion model 是什么（无技能时会走通用对话）")
    print("输入 `exit` 退出。\n")


def _summarize_skill_result(result: dict, user_text: str) -> str:
    """将技能执行结果压缩为一段简短描述，作为记忆中的 assistant 回复。"""
    pipeline = result.get("pipeline", [])
    log = result.get("execution_log", [])
    payload = result.get("payload", {})

    parts = [f"已执行: {' → '.join(pipeline)}"]
    for item in log:
        skill = item.get("skill", "")
        ok = item.get("success", [])
        if ok:
            parts.append(f"  {skill}: 成功 {ok}")

    outputs = {**payload.get("parsed_paths", {}), **payload.get("zh_paths", {}),
               **payload.get("summary_paths", {})}
    if payload.get("comparison_path"):
        parts.append(f"  对比报告: {payload['comparison_path']}")
    for pid, path in outputs.items():
        parts.append(f"  {pid} → {path}")

    return "\n".join(parts)


def _build_model_selector() -> ModelSelector:
    """构建模型路由策略。

    你可以在这里为不同职责选择不同模型：
    - planner_model: 规划代理（意图识别）
    - chat_model: 通用对话回退
    - skill_model_map: 各技能执行模型
    """
    return ModelSelector(
        planner_model="glm-5.1",
        chat_model="glm-5.1",
        default_skill_model="glm-5.1",
        skill_model_map={
            "translate": "glm-4.7-flash",
            "summarize": "glm-5.1",
            "compare": "glm-5.1",
            "pdf_parse": "glm-5.1",
            # glm-5
            # pdf_parse 主要是本地解析，可不配置模型
        },
    )


def _render_pipeline_result(result: Dict[str, Any]) -> None:
    """打印技能执行结果，帮助快速查看 pipeline 行为。"""
    print("\n[Pipeline]", " -> ".join(result.get("pipeline", [])))
    for item in result.get("execution_log", []):
        skill = item.get("skill")
        model = item.get("model")
        ok = item.get("success", [])
        failed = item.get("failed", [])
        print(f"- skill={skill}, model={model}, success={ok}, failed={failed}")

    payload = result.get("payload", {})
    key_paths = ["parsed_paths", "zh_paths", "summary_paths", "comparison_path"]
    for key in key_paths:
        if key in payload:
            print(f"[Output:{key}] {payload[key]}")
    print()


def _chat_fallback(
    llm_client: LLMClient,
    model_selector: ModelSelector,
    user_text: str,
    reason: str,
    memory: ConversationMemory | None = None,
) -> str:
    """当没有匹配技能时，回退到通用对话模型。返回助手回复文本。"""
    system_prompt = (
        "你是论文助手。当前没有匹配到可执行技能时，请直接回答用户问题。"
        "回答要求：简洁、准确、对论文任务友好。"
    )
    if reason:
        system_prompt += f"\n附加上下文：未进入技能流原因={reason}"

    context_msgs = memory.get_context_messages() if memory else []
    messages = [
        {"role": "system", "content": system_prompt},
        *context_msgs,
        {"role": "user", "content": user_text},
    ]
    answer = llm_client.chat(messages, temperature=0.5, model=model_selector.get_model_for_chat())
    print(f"\n[ChatFallback] {answer}\n")
    return answer


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)

    # 1) 初始化基础设施（工作区 + LLM 客户端）
    workspace_manager = WorkspaceManager("papers")

    # ===== 从配置文件读取 LLM 配置 =====
    with open(Path(__file__).resolve().parents[2] / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    llm_config = LLMConfig(
        base_url=cfg["base_url"],
        model=cfg["model"],
        api_key=cfg.get("api_key"),
        timeout=cfg.get("timeout", 600),
    )

    llm_client = LLMClient(llm_config)

    if not llm_client.check_connection():
        if llm_config.api_key:
            print("警告：当前无法连接远程 LLM API。请检查 base_url 和 api_key 配置。")
        else:
            print("警告：当前无法连接本地 Ollama 服务。请先启动 Ollama 后再运行。")

    # 2) 模型路由配置：支持"规划/对话/技能"使用不同模型
    model_selector = _build_model_selector()

    # 3) 初始化执行代理（Executor Agent）
    agent = ResearchPaperAgent(
        workspace_manager=workspace_manager,
        llm_client=llm_client,
        skill_model_map=model_selector.skill_model_map,
    )

    # 4) 初始化规划代理（Planner Agent）
    router = IntentRouter(
        workspace_manager=workspace_manager,
        llm_client=llm_client,
        model_selector=model_selector,
        logger=logger,
    )

    # 5) 初始化对话记忆（自动从 llm_dialogue_logs/memory_state.json 加载历史）
    memory = ConversationMemory(
        llm_client=llm_client,
        persist_dir="llm_dialogue_logs",
        max_recent_rounds=10,
        compress_model=model_selector.get_model_for_chat(),
    )

    _print_welcome()

    # 6) 主循环：随机输入 -> 路由 -> 执行/回退 -> 记录记忆
    while True:
        user_text = input("用户> ").strip()
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if not user_text:
            continue

        try:
            decision: RouteDecision = router.route(user_text, memory_context=memory.get_context_messages())

            # 没有可用技能时：回退到通用对话模型
            if decision.mode != "skills":
                answer = _chat_fallback(llm_client, model_selector, user_text, decision.reason, memory=memory)
                memory.add_round(user_text, answer)
                continue

            # skills 模式下必须有论文 ID；没有就回退对话说明
            if not decision.paper_ids:
                answer = _chat_fallback(
                    llm_client,
                    model_selector,
                    user_text,
                    reason="skills_selected_but_no_paper_ids",
                    memory=memory,
                )
                memory.add_round(user_text, answer)
                continue

            # 7) 按动态 pipeline 执行技能
            result = agent.run_pipeline(
                paper_ids=decision.paper_ids,
                pipeline=decision.pipeline,
                initial_payload={
                    "_model_selector": model_selector,
                    "user_goal": user_text,
                    "route_reason": decision.reason,
                    "user_instruction": decision.user_instruction,
                },
            )
            _render_pipeline_result(result)

            # 记录本轮交互到记忆
            assistant_summary = _summarize_skill_result(result, user_text)
            memory.add_round(user_text, assistant_summary)

        except KeyboardInterrupt:
            print("\n已退出。")
            break
        except Exception as exc:
            print(f"\n[错误] {exc}\n请重试或输入 exit 退出。\n")


if __name__ == "__main__":
    main()
