"""对话记忆管理模块。

实现双层记忆架构：
- summary 层：超过上限的旧轮次被压缩为摘要文本
- recent_rounds 层：最近 N 轮完整对话原文

持久化文件：
- memory_state.json：当前记忆快照，下次启动自动加载
- memory_operations.log：操作审计日志，记录增加/压缩/加载等事件
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# 默认持久化文件名
STATE_FILENAME = "memory_state.json"
OPERATIONS_FILENAME = "memory_operations.log"


class ConversationMemory:
    """可持久化的对话记忆管理器。"""

    def __init__(
        self,
        llm_client: Any,
        persist_dir: str | Path = "llm_dialogue_logs",
        max_recent_rounds: int = 10,
        compress_model: Optional[str] = None,
    ):
        self.llm_client = llm_client
        self.persist_dir = Path(persist_dir)
        self.max_recent_rounds = max_recent_rounds
        self.compress_model = compress_model

        # 双层记忆
        self.summary: str = ""
        self.recent_rounds: List[Tuple[str, str]] = []  # [(user, assistant), ...]

        # 启动时尝试加载已有记忆
        self._load_state()

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def add_round(self, user_text: str, assistant_text: str) -> None:
        """记录一轮对话，超出上限时自动压缩旧轮次。"""
        self.recent_rounds.append((user_text, assistant_text))
        self._log_op("add_round", f"新增一轮对话，当前 recent_rounds={len(self.recent_rounds)}")

        if len(self.recent_rounds) > self.max_recent_rounds:
            self._compress_oldest()

        self._save_state()

    def get_context_messages(self) -> List[Dict[str, str]]:
        """返回可直接拼入 LLM messages 列表的上下文。"""
        messages: List[Dict[str, str]] = []

        if self.summary:
            messages.append({
                "role": "system",
                "content": f"[对话历史摘要]\n{self.summary}",
            })

        for user_text, assistant_text in self.recent_rounds:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})

        return messages

    def clear(self) -> None:
        """清空所有记忆并删除持久化文件。"""
        self.summary = ""
        self.recent_rounds = []
        self._log_op("clear", "已清空所有记忆")

        state_path = self.persist_dir / STATE_FILENAME
        if state_path.exists():
            state_path.unlink()
        self._save_state()

    # ------------------------------------------------------------------
    # 压缩
    # ------------------------------------------------------------------

    def _compress_oldest(self) -> None:
        """将最旧的一半轮次压缩为摘要。"""
        compress_count = max(1, self.max_recent_rounds // 2)
        old_rounds = self.recent_rounds[:compress_count]
        self.recent_rounds = self.recent_rounds[compress_count:]

        # 拼接待压缩的旧对话文本
        old_text = "\n\n".join(
            f"用户: {u}\n助手: {a}" for u, a in old_rounds
        )

        if self.summary:
            prompt = (
                "以下是一段已有的对话摘要和一段新的旧对话记录，请将它们合并为一个新的摘要。\n"
                "保留关键信息：涉及的论文、执行的操作、重要结论和用户偏好。\n\n"
                f"【已有摘要】\n{self.summary}\n\n"
                f"【新增旧对话】\n{old_text}"
            )
        else:
            prompt = (
                "请将以下对话历史压缩为简洁摘要，保留关键信息：涉及的论文、执行的操作、重要结论和用户偏好。\n\n"
                f"{old_text}"
            )

        try:
            new_summary = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": "你是对话摘要助手，负责将多轮对话压缩为一段简洁但信息完整的摘要。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                model=self.compress_model,
            )
            self.summary = new_summary
            self._log_op(
                "compress",
                f"压缩了 {compress_count} 轮旧对话 → 摘要长度 {len(self.summary)} 字符, "
                f"剩余 recent_rounds={len(self.recent_rounds)}",
            )
        except Exception as exc:
            # 压缩失败时回退：把旧轮次放回去，避免丢失
            self.recent_rounds = old_rounds + self.recent_rounds
            self._log_op("compress_failed", f"压缩失败 ({exc})，已回退 {compress_count} 轮对话")
            logger.warning("Memory compression failed, rolled back: %s", exc)

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _save_state(self) -> None:
        """将当前记忆快照写入 memory_state.json。"""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        state_path = self.persist_dir / STATE_FILENAME

        state = {
            "updated_at": datetime.now().isoformat(),
            "max_recent_rounds": self.max_recent_rounds,
            "summary": self.summary,
            "recent_rounds": self.recent_rounds,
        }
        try:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error("Failed to save memory state: %s", exc)

    def _load_state(self) -> None:
        """从 memory_state.json 加载已有记忆（如存在）。"""
        state_path = self.persist_dir / STATE_FILENAME
        if not state_path.exists():
            self._log_op("load", "无已有记忆文件，初始化为空")
            return

        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)

            self.summary = state.get("summary", "")
            raw_rounds = state.get("recent_rounds", [])
            self.recent_rounds = [tuple(r) for r in raw_rounds]
            self._log_op(
                "load",
                f"从 {state_path} 加载记忆: {len(self.recent_rounds)} 轮对话, "
                f"摘要长度 {len(self.summary)} 字符",
            )
        except Exception as exc:
            logger.error("Failed to load memory state: %s", exc)
            self._log_op("load_failed", f"加载记忆失败 ({exc})，初始化为空")

    # ------------------------------------------------------------------
    # 操作日志
    # ------------------------------------------------------------------

    def _log_op(self, op_type: str, detail: str) -> None:
        """追加一条操作记录到 memory_operations.log。"""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.persist_dir / OPERATIONS_FILENAME
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{timestamp}] [{op_type}] {detail}\n")
        except Exception as exc:
            logger.error("Failed to write operation log: %s", exc)
