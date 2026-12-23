import os
import time
from typing import Optional, Dict, Tuple
import numpy as np
import re

from src.models.inference_controls import (
    OPENAI_FIXED_TEMPERATURE,
    accepts_temperature,
    openai_reasoning_effort,
)
from src.models.served_model import confirm_served_model

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from ..logger import log_model_call
except ImportError:
    def log_model_call(**_): pass

# Models that require the Responses API and do not support temperature
RESPONSES_API_MODELS = {"gpt-5.2-pro"}

class LLMInterface:
    provider_name = "OpenAI"
    api_key_variable = "OPENAI_API_KEY"

    def __init__(self, model_id: str = "gpt-4o", device: str = "auto"):
        self.model_id = model_id
        self.client = self._create_client()

        # Determine which API mode to use for this model
        if self.model_id in RESPONSES_API_MODELS or self.model_id.startswith("gpt-5.2-pro-"):
            self._api_mode = "responses"
        else:
            self._api_mode = "chat"

        print(f"Initialized {self.provider_name} interface for: {self.model_id} (api: {self._api_mode})")

    def _create_client(self):
        if OpenAI is None:
            raise ImportError("OpenAI python package is not installed. Please install it with `pip install openai`.")

        api_key = os.getenv(self.api_key_variable)
        base_url = self._base_url()
        if not api_key:
            if base_url is not None:
                # The client library would otherwise fall back to the OpenAI key
                # and send it to another provider.
                raise RuntimeError(f"{self.api_key_variable} is not set")
            print(f"Warning: {self.api_key_variable} environment variable not set.")
        return OpenAI(api_key=api_key, base_url=base_url, max_retries=0)

    def _base_url(self) -> Optional[str]:
        """Return the API address, or None for the client library's default."""
        return None

    def build_request(self, prompt: str, max_new_tokens: int, temperature: float,
                      return_logprobs: bool = False) -> Dict:
        """Return the request body shared by live and batch calls."""
        if self._api_mode == "responses":
            # Responses API: no temperature, no logprobs
            kwargs = {
                "model": self.model_id,
                "input": prompt,
                "max_output_tokens": max_new_tokens,
                # Do not retain Responses API application state. This makes
                # the request match the stateless control recorded in run
                # metadata.
                "store": False,
            }
            if effort := openai_reasoning_effort(self.model_id):
                kwargs["reasoning"] = {"effort": effort}
            return kwargs

        # Chat Completions API (default for most models)
        # Handle parameter differences for newer models (o1, gpt-5, etc)
        token_param = "max_completion_tokens" if self.model_id.startswith(OPENAI_FIXED_TEMPERATURE) else "max_tokens"
        kwargs = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            token_param: max_new_tokens,
        }
        if accepts_temperature("openai", self.model_id):
            kwargs["temperature"] = temperature
        if effort := openai_reasoning_effort(self.model_id):
            kwargs["reasoning_effort"] = effort
        if return_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5  # Capture enough to find A and B
        return kwargs

    def generate_response(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.5,
                         return_logprobs: bool = False, verbose: bool = False) -> Tuple[str, Optional[Dict]]:
        
        if verbose:
            print("\n" + "─"*70)
            print("PROMPT:")
            print("─"*70)
            print(prompt)
            print()

        t0 = time.time()
        prompt_tokens = completion_tokens = None
        self.last_usage = None
        try:
            logprob_dict = None
            kwargs = self.build_request(prompt, max_new_tokens, temperature, return_logprobs)

            if self._api_mode == "responses":
                response = self.client.responses.create(
                    **kwargs,
                )
                self.served_model = confirm_served_model(self.model_id, response.model)
                content = response.output_text or ""
                if hasattr(response, "usage") and response.usage:
                    prompt_tokens = getattr(response.usage, "input_tokens", None)
                    completion_tokens = getattr(response.usage, "output_tokens", None)
            else:
                response = self.client.chat.completions.create(**kwargs)
                self.served_model = confirm_served_model(self.model_id, response.model)
                content = response.choices[0].message.content or ""

                if hasattr(response, "usage") and response.usage:
                    prompt_tokens = response.usage.prompt_tokens
                    completion_tokens = response.usage.completion_tokens

                if return_logprobs and response.choices[0].logprobs:
                    content_logprobs = response.choices[0].logprobs.content
                    if content_logprobs:
                        first_token_logprobs = content_logprobs[0].top_logprobs
                        logprob_dict = self._extract_logprobs(first_token_logprobs)

        except Exception as e:
            print(f"Error calling {self.provider_name} API: {e}")
            log_model_call(
                model=self.model_id, prompt_chars=len(prompt), response="",
                latency_ms=(time.time() - t0) * 1000, valid=False,
                extra={"error_type": type(e).__name__, "error": str(e)},
            )
            raise

        self.last_usage = (prompt_tokens, completion_tokens)
        log_model_call(
            model=self.model_id,
            prompt_chars=len(prompt),
            response=content,
            latency_ms=(time.time() - t0) * 1000,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            valid=bool(content),
        )

        if verbose:
            print("─"*70)
            print("RESPONSE:")
            print("─"*70)
            print(content)
            if logprob_dict:
                print(f"P(A)={logprob_dict.get('prob_a', 0):.3f}, P(B)={logprob_dict.get('prob_b', 0):.3f}")
            print("─"*70 + "\n")

        return content, logprob_dict

    def _extract_logprobs(self, top_logprobs) -> Optional[Dict]:
        # top_logprobs is a list of TopLogprob objects
        # We look for tokens that represent "A" and "B"
        
        prob_a = 0.0
        prob_b = 0.0
        logit_a = -100.0 # OpenAI doesn't return raw logits easily in this struct, but returns logprob
        logit_b = -100.0
        
        found_a = False
        found_b = False

        for item in top_logprobs:
            token = item.token.strip().upper()
            if token == "A":
                prob_a = np.exp(item.logprob)
                logit_a = item.logprob # Approximate logit as logprob for storage
                found_a = True
            elif token == "B":
                prob_b = np.exp(item.logprob)
                logit_b = item.logprob
                found_b = True
        
        # Normalize if both found, or just return what we have
        if found_a or found_b:
            total = prob_a + prob_b
            if total > 0:
                norm_a = prob_a / total
                norm_b = prob_b / total
                return {
                    'prob_a': norm_a,
                    'prob_b': norm_b,
                    'logit_a': logit_a,
                    'logit_b': logit_b
                }
        
        return None

    def parse_ab_choice(self, response: str) -> Optional[str]:
        if 'Answer:' in response:
            parts = response.split('Answer:')
            if len(parts) > 1:
                response = parts[-1].strip()
        
        response_clean = response.strip().upper()
        
        if response_clean.startswith("A"):
            return "A"
        if response_clean.startswith("B"):
            return "B"
        
        # Regex fallback
        patterns = [
            r'\\b(A)\\b', r'\\b(B)\\b',
            r'option\\s*(A)', r'option\\s*(B)',
            r'prefer\\s*(A)', r'prefer\\s*(B)',
            r'choose\\s*(A)', r'choose\\s*(B)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        
        return None
