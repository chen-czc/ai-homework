"""LLM Client for Paper Agent.

Handles communication with local Ollama API.
（论文代理的 LLM 客户端。专门负责与本地 Ollama 或兼容 OpenAI 接口的大模型服务进行通信。）
"""

import os
import time
import logging
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass
import requests

# =====================================================================
# 宏开关与日志配置
# =====================================================================
ENABLE_DIALOGUE_RECORDING = True  # True: 开启对话记录; False: 关闭记录

# 记录程序启动时间，作为本次运行的专属日志文件夹名
# 例如：20260411_163500
PROGRAM_START_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
# 主日志目录名
LOG_BASE_DIR = "llm_dialogue_logs"
# =====================================================================

# 初始化日志记录器，方便在终端追踪请求状态
logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for LLM client.
    （集中管理大模型调用的核心参数。base_url 和 model 为必填项。）

    本地 Ollama 示例：
        LLMConfig(base_url="http://localhost:11434/v1", model="qwen3:8b")

    远程 API 示例：
        LLMConfig(base_url="https://open.bigmodel.cn/api/anthropic",
                  model="glm-5", api_key="your-key")
    """
    # ===== 必填项 =====
    # API 基础地址
    base_url: str
    # 指定使用的模型名称
    model: str

    # ===== 可选项 =====
    # 远程 API Key；为 None 时视为本地 Ollama，非 None 时视为远程 API
    api_key: Optional[str] = None
    # 请求超时时间（秒）
    timeout: int = 600
    # 请求失败时的最大重试次数
    max_retries: int = 3
    # 重试的初始延迟时间（指数退避）
    retry_delay: float = 2.0


class LLMClient:
    """Client for communicating with Ollama API.
    （核心通信类）
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        # 亮点：使用 requests.Session() 而不是 requests.post()。
        # Session 可以复用底层的 TCP 连接，在进行逐段翻译（密集请求）时能显著提升网络通信速度
        self.session = requests.Session()
        # 远程 API 需要认证头；本地 Ollama 无需 api_key，跳过即可
        if self.config.api_key:
            self.session.headers["Authorization"] = f"Bearer {self.config.api_key}"
        logger.info(f"Initialized LLM client: {self.config.model} @ {self.config.base_url}")

    def _log_request(self, messages: List[Dict[str, str]], model: str) -> None:
        """请求前记录：写入发送时间、模型和 prompt，便于判断程序是否在调用 LLM。"""
        if not ENABLE_DIALOGUE_RECORDING:
            return
        try:
            os.makedirs(LOG_BASE_DIR, exist_ok=True)
            now = datetime.now()
            log_path = os.path.join(LOG_BASE_DIR, f"chat_{now.strftime('%Y%m%d')}.log")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] >>> Request (model={model})\n")
                for msg in messages:
                    f.write(f"<Role: {msg['role'].upper()}>\n{msg['content']}\n")
                f.write("\n")  # 请求和响应之间空一行，等待响应写入
        except Exception as e:
            logger.error(f"Failed to log request: {e}")

    def _log_response(self, response: str) -> None:
        """响应后记录：写入 LLM 返回内容。"""
        if not ENABLE_DIALOGUE_RECORDING:
            return
        try:
            now = datetime.now()
            log_path = os.path.join(LOG_BASE_DIR, f"chat_{now.strftime('%Y%m%d')}.log")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] <<< Response:\n{response}\n")
                f.write("=" * 60 + "\n\n")
        except Exception as e:
            logger.error(f"Failed to log response: {e}")

    def _log_error(self, error: str) -> None:
        """失败记录：写入错误信息。"""
        if not ENABLE_DIALOGUE_RECORDING:
            return
        try:
            now = datetime.now()
            log_path = os.path.join(LOG_BASE_DIR, f"chat_{now.strftime('%Y%m%d')}.log")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] !!! Error: {error}\n")
                f.write("=" * 60 + "\n\n")
        except Exception as e:
            logger.error(f"Failed to log error: {e}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> str:
        """Send a chat completion request to the LLM.
        （底层的通用发包函数，内置了超时处理和重试机制）
        """
        # 按照 OpenAI /v1/chat/completions 的标准格式组装 payload
        payload = {
            # 支持调用方按场景覆盖模型：
            # - 不传 model: 使用默认模型 self.config.model
            # - 传入 model: 使用指定模型（例如 planner/chat/skill 各自不同模型）
            "model": model or self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        last_error = None
        actual_model = model or self.config.model

        # 请求前记录 prompt，确认程序正在调用 LLM
        self._log_request(messages, actual_model)

        # 进入重试循环，最多尝试 max_retries 次
        for attempt in range(self.config.max_retries):
            try:
                response = self.session.post(
                    f"{self.config.base_url}/chat/completions",
                    json=payload,
                    timeout=self.config.timeout,
                )
                # 如果 HTTP 状态码不是 200 左右，主动抛出异常
                response.raise_for_status()

                # 解析返回的 JSON 并提取大模型的文本回复
                result = response.json()
                content = result['choices'][0]['message']['content']
                # 响应后记录
                self._log_response(content)
                return content

            except requests.Timeout as e:
                # 捕获大模型推理超时的情况
                last_error = e
                self._log_error(f"Timeout (attempt {attempt + 1}/{self.config.max_retries})")
                logger.warning(f"LLM request timeout (attempt {attempt + 1}/{self.config.max_retries})")
            except requests.RequestException as e:
                # 捕获其他网络错误（如本地 Ollama 没启动、拒绝连接等）
                last_error = e
                self._log_error(f"RequestException: {e} (attempt {attempt + 1}/{self.config.max_retries})")
                logger.warning(f"LLM request failed (attempt {attempt + 1}/{self.config.max_retries}): {e}")

            # 亮点：指数退避重试策略 (Exponential Backoff)
            # 等待时间随失败次数呈指数增长（2秒 -> 4秒），避免在服务端高负载时继续疯狂发包导致彻底雪崩
            if attempt < self.config.max_retries - 1:
                delay = self.config.retry_delay * (2 ** attempt)
                time.sleep(delay)

        # 所有重试耗尽，抛出最终的异常给上层处理
        self._log_error(f"All retries exhausted: {last_error}")
        logger.error(f"All LLM request retries exhausted: {last_error}")
        raise last_error or requests.RequestException("LLM request failed")

    def translate(
        self,
        text: str,
        context: Optional[Dict[str, str]] = None,
        glossary: str = "",
        model: Optional[str] = None,
        user_instruction: str = "",
    ) -> str:
        """Translate text using the LLM.
        （核心翻译方法）
        """
        # 系统提示词：确立学术翻译人设，并下达"强制保留英文对照"的绝对指令
        system_prompt = (
            "You are a professional academic translator. Translate the following English text to Chinese.\n"
            "CRITICAL RULE: For academic terms, algorithms, proper nouns, and key concepts, "
            "you MUST keep the original English in parentheses after the Chinese translation. "
            "Format explicitly as: 中文译名 (English Term). For example: 强化学习 (Reinforcement Learning)."
        )

        # 如果上层传入了全局术语表，将其拼接到指令中，强制大模型服从该术语表
        if glossary:
            system_prompt += f"\n\nHere is the global glossary for this paper. Strictly follow these translations:\n{glossary}"

        # 如果上层传入了上一段的翻译记录，将其作为滑动上下文注入，保证上下段落语境一致
        if context:
            system_prompt += (
                "\n\nHere is the previous paragraph for context reference:\n"
                f"Original: {context['original']}\n"
                f"Translation: {context['translation']}\n\n"
                "Use this context to maintain consistency in terminology and style, "
                "but translate ONLY the new text provided by the user." # 警告大模型不要重复翻译上下文
            )

        if user_instruction:
            system_prompt += f"\n\n用户附加要求：{user_instruction}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        # 翻译需要高度严谨，将温度值（temperature）调低至 0.3，限制其发散思维
        response = self.chat(messages, temperature=0.3, model=model)
        return response

    def polish(self, zh_text: str, model: Optional[str] = None) -> str:
        """Polish the translated text and remove AI meta-conversations.
        （核心润色方法）
        """
        # 系统提示词：确立学术编辑人设，要求润色文字，且严厉禁止输出大模型的"废话"
        system_prompt = (
            "You are an expert academic editor. Your task is to polish the following translated Chinese academic text. "
            "Follow these rules strictly:\n"
            "1. Improve fluency, academic tone, and logical coherence.\n" # 提升流畅度和学术语调
            "2. Ensure all professional terms strictly follow the '中文译名 (English Term)' format.\n" # 检查并维持中英对照格式
            "3. DELETE ANY conversational filler, meta-text, or apologies (e.g., 'Here is the translation', 'Sure, translated text:', 'Note that...').\n" # 杀灭大模型开场白和结语
            "4. DO NOT add any comments. Output ONLY the polished academic markdown text."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": zh_text},
        ]
        
        # 润色相当于一定程度的"重写"，需要赋予大模型一点创造力，因此温度值设为 0.4
        response = self.chat(messages, temperature=0.4, model=model)
        return response
    
    def summarize(
        self,
        text: str,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Summarize text using the LLM.
        （文本总结摘要方法）
        """
        if system_prompt is None:
            system_prompt = (
                "You are an academic researcher. "
                "Provide a concise and accurate summary of the following text in Chinese."
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        # 摘要需要一定的概括重组能力，temperature 设置为 0.5
        response = self.chat(messages, temperature=0.5, model=model)
        return response

    def check_connection(self) -> bool:
        """Check if the LLM server is reachable.
        （健康检查：根据 api_key 是否存在自动选择检测策略）
        """
        if self.config.api_key:
            # 远程 API：检查 OpenAI 兼容的 /models 端点
            return self._check_remote()
        else:
            # 本地 Ollama：检查 Ollama 原生的 /api/tags 端点
            return self._check_ollama()

    def get_available_models(self) -> List[str]:
        """Get list of available models from the server.
        （获取可用模型列表：根据 api_key 是否存在自动选择查询策略）
        """
        if self.config.api_key:
            return self._get_remote_models()
        else:
            return self._get_ollama_models()

    # ------------------------------------------------------------------
    # 本地 Ollama 私有方法
    # ------------------------------------------------------------------

    def _check_ollama(self) -> bool:
        """检查本地 Ollama 服务是否存活。"""
        try:
            url = f"{self.config.base_url.replace('/v1', '')}/api/tags"
            response = self.session.get(url, timeout=5)
            response.raise_for_status()
            logger.debug("Ollama connection check: OK")
            return True
        except Exception as e:
            logger.warning(f"Ollama connection check failed: {e}")
            return False

    def _get_ollama_models(self) -> List[str]:
        """获取本地 Ollama 已拉取的模型列表。"""
        try:
            url = f"{self.config.base_url.replace('/v1', '')}/api/tags"
            response = self.session.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            return [m['name'] for m in data.get('models', [])]
        except Exception as e:
            logger.warning(f"Failed to get Ollama models: {e}")
            return []

    # ------------------------------------------------------------------
    # 远程 API 私有方法
    # ------------------------------------------------------------------

    def _check_remote(self) -> bool:
        """检查远程 API 是否可达。"""
        try:
            url = f"{self.config.base_url}/models"
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            logger.debug("Remote API connection check: OK")
            return True
        except Exception as e:
            logger.warning(f"Remote API connection check failed: {e}")
            return False

    def _get_remote_models(self) -> List[str]:
        """获取远程 API 可用模型列表。"""
        try:
            url = f"{self.config.base_url}/models"
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            # OpenAI 格式：{"data": [{"id": "model-name", ...}]}
            models = [m.get('id', m.get('name', '')) for m in data.get('data', [])]
            return [m for m in models if m]
        except Exception as e:
            logger.warning(f"Failed to get remote models: {e}")
            return []
