"""The two built-in models, their prices, and calls with a retry and fallback."""
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # Prices are below, so skip a download at startup.

# Windows can lose a second or more on "localhost" for every connection. Docker sets its own address.
os.environ.setdefault("OLLAMA_API_BASE", "http://127.0.0.1:11434")

import litellm  # noqa: E402  Reads its keys from the environment, so .env comes first.

from .router import TIERS  # noqa: E402

litellm.suppress_debug_info = True

# Prices are US dollars per million tokens, checked in December 2026.
# The page can put other models in these two places while the app runs: see external.py.
# Current Claude models reject temperature, so only the local model sets it.
MODELS = {
    "small": {"name": "Llama 3.2 3B", "id": "ollama_chat/llama3.2:3b", "in": 0, "out": 0,
              "params": {"max_tokens": 1000, "temperature": 0}},
    "large": {"name": "Haiku 5.5", "id": "openrouter/anthropic/claude-haiku-5.5", "in": 0.1, "out": 0.5,
              "params": {"max_tokens": 4000}},
}
TIMEOUT = 60
# Trying again helps with these. A timeout is left out: waiting a second minute is worse than falling back.
RETRY = (litellm.RateLimitError, litellm.InternalServerError, litellm.ServiceUnavailableError, litellm.APIConnectionError)


class NoAnswer(Exception):
    def __init__(self, trace, cost):
        super().__init__("No model could answer")
        self.trace, self.cost = trace, cost


def price(model, tokens_in, tokens_out):
    return (tokens_in * model["in"] + tokens_out * model["out"]) / 1e6


def cost_of(tier, tokens_in, tokens_out):
    return price(MODELS[tier], tokens_in, tokens_out)


def free_tiers():
    return [tier for tier in TIERS if MODELS[tier]["in"] == MODELS[tier]["out"] == 0]


def ask(tier, prompt, timeout=TIMEOUT):
    return call(MODELS[tier], prompt, timeout)


def call(model, prompt, timeout):
    """One call. Raises LiteLLM's errors."""
    start = time.perf_counter()
    response = litellm.completion(
        model=model["id"], messages=[{"role": "user", "content": prompt}],
        timeout=timeout, num_retries=0, max_retries=0, **model["params"],
    )
    tokens_in, tokens_out = response.usage.prompt_tokens, response.usage.completion_tokens
    return {
        "text": response.choices[0].message.content or "", "input_tokens": tokens_in, "output_tokens": tokens_out,
        "cost_usd": price(model, tokens_in, tokens_out), "ms": round(1000 * (time.perf_counter() - start)),
    }


def explain(error):
    """A short reason that is safe to show: LiteLLM's own message can contain request details."""
    if "requires more credits" in str(error):
        return "The account needs more credit"
    for kind, reason in (
        (litellm.AuthenticationError, "The API key was rejected"),
        (litellm.NotFoundError, "Model not found. If it is local, download it"),
        (litellm.Timeout, f"No reply within {TIMEOUT} seconds"),
        (litellm.RateLimitError, "Too many requests, or out of credit"),
        (litellm.APIConnectionError, "Could not connect"),
    ):
        if isinstance(error, kind):
            return reason
    return f"Error ({type(error).__name__})"


def answer(prompt, first, only_free=False):
    """Try the chosen model, then the other one. Returns (tier, reply, trace, total cost)."""
    chain = free_tiers() if only_free else [first, *(tier for tier in TIERS if tier != first)]
    trace, cost = [], 0.0
    for tier in chain:
        for attempt in range(2):
            start = time.perf_counter()
            again = False
            try:
                reply = ask(tier, prompt)
                cost += reply["cost_usd"]
                if reply["text"].strip():
                    trace.append({"step": MODELS[tier]["name"], "ms": reply["ms"], "failed": False,
                                  "info": f"{reply['input_tokens']} tokens in, {reply['output_tokens']} out"})
                    return tier, reply, trace, cost
                reason = "Empty reply"
            except Exception as error:  # Any provider failure must lead to the next model, not a crash.
                again = isinstance(error, RETRY) and attempt == 0
                if isinstance(error, litellm.Timeout):  # It may still be billed, so count the most it can cost.
                    cost += cost_of(tier, len(prompt), MODELS[tier]["params"]["max_tokens"])
                reason = explain(error) + (", trying again" if again else "")
            trace.append({"step": MODELS[tier]["name"], "ms": round(1000 * (time.perf_counter() - start)), "failed": True, "info": reason})
            if not again:
                break
    if not chain:
        trace.append({"step": "Budget", "ms": 0, "failed": True, "info": "The budget is spent and neither model is free"})
    raise NoAnswer(trace, cost)
