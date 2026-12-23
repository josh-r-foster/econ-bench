"""xAI models, called through the OpenAI-compatible Chat Completions API."""

from typing import Dict

from src.models.inference_controls import xai_reasoning_effort
from src.models.openai.wrapper import LLMInterface as OpenAIInterface


class LLMInterface(OpenAIInterface):
    provider_name = "xAI"
    api_key_variable = "XAI_API_KEY"

    def _base_url(self) -> str:
        return "https://api.x.ai/v1"

    def build_request(self, prompt: str, max_new_tokens: int, temperature: float,
                      return_logprobs: bool = False) -> Dict:
        if return_logprobs:
            raise ValueError("log probabilities are not supported for xAI models")
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": max_new_tokens,
            "temperature": temperature,
            "reasoning_effort": xai_reasoning_effort(self.model_id),
        }
