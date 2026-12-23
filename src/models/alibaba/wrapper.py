"""Hosted Qwen models, called through Alibaba's OpenAI-compatible API."""

import os
from typing import Dict

from src.models.inference_controls import alibaba_thinking_control
from src.models.openai.wrapper import LLMInterface as OpenAIInterface

SINGAPORE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


class LLMInterface(OpenAIInterface):
    provider_name = "Alibaba"
    api_key_variable = "DASHSCOPE_API_KEY"

    def _base_url(self) -> str:
        return os.getenv("DASHSCOPE_BASE_URL") or SINGAPORE_BASE_URL

    def build_request(self, prompt: str, max_new_tokens: int, temperature: float,
                      return_logprobs: bool = False) -> Dict:
        if return_logprobs:
            raise ValueError("log probabilities are not supported for Alibaba models")
        kwargs = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        thinking = alibaba_thinking_control(self.model_id)
        if thinking is not None:
            # The client library sends ``extra_body`` keys at the top level.
            kwargs["extra_body"] = {"enable_thinking": thinking}
        return kwargs
