"""快速测试 LLM 是否可用 —— 发送"你是谁"，打印回复。"""

import json
from pathlib import Path

from agent_framework.llm_client import LLMClient, LLMConfig

# ===== 从配置文件读取 =====
with open(Path(__file__).parent / "config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

config = LLMConfig(
    base_url=cfg["base_url"],
    model=cfg["model"],
    api_key=cfg.get("api_key"),
)

# ===== 测试 =====
client = LLMClient(config)

print(f"连接测试: {'通过' if client.check_connection() else '失败'}")

reply = client.chat([{"role": "user", "content": "你是谁"}], temperature=0.0)
print(f"模型回复: {reply}")
