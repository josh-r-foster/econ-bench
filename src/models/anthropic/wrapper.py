import os
import re
import time
from typing import Optional, Dict, Tuple
import numpy as np

try:
    import anthropic
except ImportError:
    anthropic = None

from src.models.inference_controls import (
    accepts_temperature,
    anthropic_reasoning_parameters,
)
from src.models.served_model import confirm_served_model

from dotenv import load_dotenv
load_dotenv()


try:
    from ..logger import log_model_call
except ImportError:
    def log_model_call(**_): pass

class LLMInterface:
    def __init__(self, model_id: str = "claude-3-5-sonnet-latest", device: str = "auto"):
        # Map generic shorthand names to full Anthropic model IDs
        model_aliases = {
            "claude-3-5-sonnet": "claude-3-5-sonnet-latest",
            "claude-3-5-haiku": "claude-3-5-haiku-latest",
            "claude-3-opus": "claude-3-opus-latest",
            "claude-3-sonnet": "claude-3-sonnet-20240229", # 3.0 sonnet might not have latest but 3.5 does
            "claude-3-haiku": "claude-3-haiku-20240307",
            "claude-sonnet-4-5": "claude-3-5-sonnet-latest", # Re-map the generic 4-5 test strings just in case
            "claude-opus-4-5": "claude-3-opus-latest",
            "claude-haiku-4-5": "claude-3-5-haiku-latest",
        }
        self.model_id = model_aliases.get(model_id, model_id)
        
        if anthropic is None:
            raise ImportError("Anthropic python package is not installed. Please install it with `pip install anthropic`.")
        
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("Warning: ANTHROPIC_API_KEY environment variable not set.")
            
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        print(f"Initialized Anthropic interface for: {self.model_id}")

    def build_request(self, prompt: str, max_new_tokens: int, temperature: float) -> Dict:
        """Return the request parameters shared by live and batch calls."""
        # Anthropic uses max_tokens, not max_new_tokens
        kwargs = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
        }
        if accepts_temperature("anthropic", self.model_id):
            kwargs["temperature"] = temperature
        kwargs.update(anthropic_reasoning_parameters(self.model_id))
        return kwargs

    @staticmethod
    def message_text(message) -> str:
        """Return the first text block, skipping any reasoning blocks before it."""
        for block in message.content or []:
            if block.type == "text":
                return block.text or ""
        return ""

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
            kwargs = self.build_request(prompt, max_new_tokens, temperature)

            # Note: Anthropic API doesn't support logprobs in the same way OpenAI does for public release yet
            # or it requires specific beta headers/flags if available.
            # For now, we will ignore return_logprobs for Anthropic or handle it if it becomes standard.
            # If logprobs are strictly required, this might be a limitation.

            if "output_config" in kwargs:
                # The pinned client library has no argument for this field.
                kwargs["extra_body"] = {"output_config": kwargs.pop("output_config")}
            response = self.client.messages.create(**kwargs)
            self.served_model = confirm_served_model(self.model_id, response.model)

            content = self.message_text(response)

            if hasattr(response, "usage") and response.usage:
                prompt_tokens = response.usage.input_tokens
                completion_tokens = response.usage.output_tokens

            logprob_dict = None
            # Logprobs extraction not implemented for Anthropic in this basic wrapper
            if return_logprobs:
                if verbose:
                    print("Note: Logprobs not supported for Anthropic models in this wrapper.")

        except Exception as e:
            print(f"Error calling Anthropic API: {e}")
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
            print("─"*70 + "\n")

        return content, logprob_dict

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
