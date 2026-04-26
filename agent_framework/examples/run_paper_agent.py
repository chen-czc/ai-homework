"""可交互运行示例：随机输入 -> 意图判断 -> 动态 pipeline -> 结果输出。

这个示例展示完整闭环：
1) 启动并初始化 Agent；
2) 接收用户自然语言输入；
3) 规划代理（IntentRouter）做意图识别；
4) 执行代理（ResearchPaperAgent）按动态 pipeline 执行技能；
5) 若无可用技能，则回退到通用 LLM 对话。
"""

import logging
from typing import Dict, Any

from agent_framework import IntentRouter, ModelSelector, ResearchPaperAgent, RouteDecision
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


def _build_model_selector() -> ModelSelector:
    """构建模型路由策略。

    你可以在这里为不同职责选择不同模型：
    - planner_model: 规划代理（意图识别）
    - chat_model: 通用对话回退
    - skill_model_map: 各技能执行模型
    """
    return ModelSelector(
        planner_model="qwen3.5-moe-128k:35b",
        chat_model="qwen3.5-moe-128k:35b",
        default_skill_model="qwen3.5-moe-128k:35b",
        skill_model_map={
            "translate": "qwen3.5-moe-128k:35b",
            "summarize": "qwen3.5-moe-128k:35b",
            "compare": "qwen3.5-moe-128k:35b",
            "pdf_parse": "qwen3.5-moe-128k:35b",
            # qwen3.5-moe-128k:35b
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


def _chat_fallback(llm_client: LLMClient, model_selector: ModelSelector, user_text: str, reason: str) -> None:
    """当没有匹配技能时，回退到通用对话模型。"""
    system_prompt = (
        "你是论文助手。当前没有匹配到可执行技能时，请直接回答用户问题。"
        "回答要求：简洁、准确、对论文任务友好。"
    )
    if reason:
        system_prompt += f"\n附加上下文：未进入技能流原因={reason}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    answer = llm_client.chat(messages, temperature=0.5, model=model_selector.get_model_for_chat())
    print(f"\n[ChatFallback] {answer}\n")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)

    # 1) 初始化基础设施（工作区 + LLM 客户端）
    workspace_manager = WorkspaceManager("papers")
    llm_client = LLMClient(
        # LLMConfig(
        #     base_url="http://localhost:11434/v1",
        #     model="qwen3.5-moe-128k:35b",
        #     timeout=1200,
        #     max_retries=3,
        #     retry_delay=2.0,
        # )
        LLMConfig(
            base_url="https://open.bigmodel.cn/api/anthropic",
            model="glm-5",
            timeout=1200,
            api_key="",
            max_retries=3,
            retry_delay=2.0,
        )
    )

    # 2) 模型路由配置：支持“规划/对话/技能”使用不同模型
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

    if not llm_client.check_connection():
        print("警告：当前无法连接 LLM 服务（Ollama）。可先启动服务后再运行。")

    _print_welcome()

    # 5) 主循环：随机输入 -> 路由 -> 执行/回退
    while True:
        user_text = input("用户> ").strip()
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if not user_text:
            continue

        decision: RouteDecision = router.route(user_text)

        # 没有可用技能时：回退到通用对话模型
        if decision.mode != "skills":
            _chat_fallback(llm_client, model_selector, user_text, decision.reason)
            continue

        # skills 模式下必须有论文 ID；没有就回退对话说明
        if not decision.paper_ids:
            _chat_fallback(
                llm_client,
                model_selector,
                user_text,
                reason="skills_selected_but_no_paper_ids",
            )
            continue

        # 6) 按动态 pipeline 执行技能
        result = agent.run_pipeline(
            paper_ids=decision.paper_ids,
            pipeline=decision.pipeline,
            initial_payload={
                "_model_selector": model_selector,
                "user_goal": user_text,
                "route_reason": decision.reason,
            },
        )
        _render_pipeline_result(result)


if __name__ == "__main__":
    main()
