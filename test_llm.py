"""快速测试 LLM 是否可用 —— 发送"你是谁"，打印回复。"""

from agent_framework.llm_client import LLMClient, LLMConfig

# ===== 配置（二选一）=====

# 方案 A：本地 Ollama
# config = LLMConfig(base_url="http://localhost:11434/v1", model="qwen3:8b")

# 方案 B：远程 API
config = LLMConfig(
    base_url="https://open.bigmodel.cn/api/coding/paas/v4",
    model="glm-5",
    api_key="",  # TODO: 填入你的 API Key
)

# ===== 测试 =====
client = LLMClient(config)

print(f"连接测试: {'通过' if client.check_connection() else '失败'}")

reply = client.chat([{"role": "user", "content": "你是谁"}], temperature=0.0)
print(f"模型回复: {reply}")
