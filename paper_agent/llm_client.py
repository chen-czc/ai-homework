"""LLM Client for Paper Agent.

Handles communication with local Ollama API.
"""

import time
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import requests

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for LLM client."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:32b"
    timeout: int = 600  # seconds
    max_retries: int = 3
    retry_delay: float = 2.0  # seconds


class LLMClient:
    """Client for communicating with Ollama API."""

    def __init__(self, config: Optional[LLMConfig] = None):
        """Initialize the LLM client.

        Args:
            config: LLMConfig instance, defaults to preset values
        """
        self.config = config or LLMConfig()
        self.session = requests.Session()
        logger.info(f"Initialized LLM client: {self.config.model} @ {self.config.base_url}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send a chat completion request to the LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response

        Raises:
            requests.RequestException: If all retries are exhausted
        """
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        last_error = None

        for attempt in range(self.config.max_retries):
            try:
                response = self.session.post(
                    f"{self.config.base_url}/chat/completions",
                    json=payload,
                    timeout=self.config.timeout,
                )
                response.raise_for_status()
                result = response.json()
                content = result['choices'][0]['message']['content']
                logger.debug(f"LLM response: {len(content)} chars")
                return content

            except requests.Timeout as e:
                last_error = e
                logger.warning(f"LLM request timeout (attempt {attempt + 1}/{self.config.max_retries})")
            except requests.RequestException as e:
                last_error = e
                logger.warning(f"LLM request failed (attempt {attempt + 1}/{self.config.max_retries}): {e}")

            # Exponential backoff
            if attempt < self.config.max_retries - 1:
                delay = self.config.retry_delay * (2 ** attempt)
                logger.debug(f"Retrying in {delay}s...")
                time.sleep(delay)

        logger.error(f"All LLM request retries exhausted: {last_error}")
        raise last_error or requests.RequestException("LLM request failed")

    def translate(self, text: str, context: Optional[str] = None) -> str:
        """Translate text using the LLM.

        Args:
            text: Text to translate
            context: Optional context for better translation (previous paragraphs)

        Returns:
            Translated text
        """
        system_prompt = "You are a professional academic translator. Translate the following English text to Chinese."

        if context:
            system_prompt += (
                "\n\nHere is the previous paragraph for context reference:\n"
                f"Original: {context['original']}\n"
                f"Translation: {context['translation']}\n\n"
                "Use this context to maintain consistency in terminology and style, "
                "but translate ONLY the new text provided by the user."
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        return self.chat(messages, temperature=0.3)

    def summarize(self, text: str) -> str:
        """Summarize text using the LLM.

        Args:
            text: Text to summarize

        Returns:
            Summary text
        """
        messages = [
            {
                "role": "system",
                "content": "You are an academic researcher. Provide a concise and accurate summary of the following text in Chinese.",
            },
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.5)

    def check_connection(self) -> bool:
        """Check if the LLM server is reachable.

        Returns:
            True if connection succeeds, False otherwise
        """
        try:
            response = self.session.get(
                f"{self.config.base_url.replace('/v1', '')}/api/tags",
                timeout=5,
            )
            response.raise_for_status()
            logger.debug("LLM server connection check: OK")
            return True
        except Exception as e:
            logger.warning(f"LLM server connection check failed: {e}")
            return False

    def get_available_models(self) -> List[str]:
        """Get list of available models from the server.

        Returns:
            List of model names
        """
        try:
            response = self.session.get(
                f"{self.config.base_url.replace('/v1', '')}/api/tags",
                timeout=5,
            )
            response.raise_for_status()
            data = response.json()
            models = [m['name'] for m in data.get('models', [])]
            return models
        except Exception as e:
            logger.warning(f"Failed to get available models: {e}")
            return []
