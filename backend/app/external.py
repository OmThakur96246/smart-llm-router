"""Models added on the page with an API key, and which model has which job."""
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import litellm

from . import models
from .router import TIERS

# Holds API keys, so Git ignores it. Never send its keys to the page.
PATH = Path(os.getenv("CUSTOM_MODELS") or Path(__file__).parent.parent / "custom_models.json")
LOCK = threading.Lock()
BUILT_IN = dict(models.MODELS)

# LiteLLM provider name -> (name to show, URL that lists its models, page that gives out keys)
PROVIDERS = {
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1", "https://openrouter.ai/keys"),
    "anthropic": ("Claude (Anthropic)", "https://api.anthropic.com/v1", "https://platform.claude.com"),
    "openai": ("OpenAI", "https://api.openai.com/v1", "https://platform.openai.com/api-keys"),
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "https://aistudio.google.com/apikey"),
    "groq": ("Groq", "https://api.groq.com/openai/v1", "https://console.groq.com/keys"),
    "mistral": ("Mistral", "https://api.mistral.ai/v1", "https://console.mistral.ai/api-keys"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com", "https://platform.deepseek.com/api_keys"),
    "together_ai": ("Together AI", "https://api.together.xyz/v1", "https://api.together.ai/settings/api-keys"),
    "xai": ("xAI (Grok)", "https://api.x.ai/v1", "https://console.x.ai"),
}


def load():
    """{"added": [models with keys], "use": {tier: model name}}"""
    return json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {"added": [], "use": {}}


def save(data):
    """Write a full copy first, so a crash cannot leave a half-written file."""
    temp = PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, PATH)
    apply(data)


def settings(added):
    """The same shape as the entries in models.MODELS."""
    params = {"max_tokens": 4000}
    if added["provider"]:
        if added["key"]:
            params["api_key"] = added["key"]
    else:
        params.update(api_base=added["url"], api_key=added["key"] or "no-key")
    return {"name": added["name"], "id": f"{added['provider'] or 'litellm_proxy'}/{added['model']}",
            "in": added["in"], "out": added["out"], "params": params}


def everything(data):
    return {**{m["name"]: m for m in BUILT_IN.values()}, **{a["name"]: settings(a) for a in data["added"]}}


def in_use(data):
    return {tier: data["use"].get(tier, BUILT_IN[tier]["name"]) for tier in TIERS}


def apply(data):
    known = everything(data)
    for tier, name in in_use(data).items():
        models.MODELS[tier] = known[name]


def saved_key(provider, data):
    return next((a["key"] for a in reversed(data["added"]) if a["provider"] == provider and a["key"]), "")


def clean(body, data):
    """Check where the model is and its key. Returns provider, url and key."""
    provider, url, key = body["provider"].strip(), body["url"].strip().rstrip("/"), body["key"].strip()
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("The key contains characters a key cannot have. Copy it again")
    if provider == "other":
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("The URL must start with http:// or https://")
        return {"provider": "", "url": url, "key": key}
    if provider not in PROVIDERS:
        raise ValueError("Unknown provider")
    key = key or saved_key(provider, data)
    # The OpenRouter key in .env is used by LiteLLM itself, so there is no need to copy it.
    if not key and not (provider == "openrouter" and os.getenv("OPENROUTER_API_KEY")):
        raise ValueError(f"Enter your {PROVIDERS[provider][0]} API key")
    return {"provider": provider, "url": "", "key": key}


def complete(body, data):
    model = body["model"].strip()
    if not model:
        raise ValueError("Enter the model name")
    return {**clean(body, data), "model": model, "name": body["name"].strip() or model, "in": body["pin"], "out": body["pout"]}


def add(body):
    with LOCK:
        data = load()
        added = complete(body, data)
        if added["name"].casefold() in (name.casefold() for name in everything(data)):
            raise ValueError(f"There is already a model called {added['name']}")
        save({**data, "added": [*data["added"], added]})


def remove(name):
    """A removed model's job goes back to the built-in model."""
    with LOCK:
        data = load()
        use = {tier: used for tier, used in data["use"].items() if used != name}
        if len(set(in_use({"use": use}).values())) < len(TIERS):
            use = {}
        save({"added": [a for a in data["added"] if a["name"] != name], "use": use})


def use(tier, name):
    with LOCK:
        data = load()
        if name not in everything(data):
            raise ValueError("There is no model with this name")
        chosen = {**in_use(data), tier: name}
        if len(set(chosen.values())) < len(TIERS):
            raise ValueError(f"{name} already has the other job. Give that job to another model first")
        save({**data, "use": chosen})


def listing():
    """Everything the page may know. No keys."""
    data = load()
    added = {a["name"] for a in data["added"]}
    return {
        "models": [{"name": m["name"], "id": m["id"].split("/", 1)[1], "pin": m["in"], "pout": m["out"], "added": m["name"] in added,
                    "via": {"ollama_chat": "on your laptop", "litellm_proxy": "your URL"}.get(
                        (provider := m["id"].split("/")[0]), PROVIDERS.get(provider, (provider,))[0])}
                   for m in everything(data).values()],
        "use": in_use(data),
        "providers": [{"id": i, "name": name, "keys": keys,
                       "saved": bool(saved_key(i, data) or i == "openrouter" and os.getenv("OPENROUTER_API_KEY"))}
                      for i, (name, _, keys) in PROVIDERS.items()],
    }


def price(provider, model):
    """Dollars per million tokens, or None. LiteLLM lists some paid models as 0, so 0 is not trusted."""
    pricing = model.get("pricing") or {}
    try:
        if provider == "openrouter":
            pair = float(pricing["prompt"]), float(pricing["completion"])
            return None if min(pair) < 0 else [round(1e6 * p, 4) for p in pair]
        info = litellm.get_model_info(f"{provider}/{model['id'].removeprefix('models/')}")
        pair = info["input_cost_per_token"], info["output_cost_per_token"]
        return [round(1e6 * p, 4) for p in pair] if min(pair) > 0 else None
    except Exception:  # A missing price is normal: the person types it.
        return None


def find(body):
    """The models a provider offers. Raises ValueError with a reason a person can act on."""
    data = load()
    place = clean(body, data)
    provider = place["provider"]
    key = place["key"] or (os.getenv("OPENROUTER_API_KEY") if provider == "openrouter" else "") or "no-key"
    url = PROVIDERS[provider][1] if provider else place["url"]
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"} if provider == "anthropic" else {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(headers=headers, timeout=20) as client:
            if provider == "openrouter":  # Its model list is public, so this is what checks the key.
                client.get(url + "/key").raise_for_status()
            reply = client.get(url + "/models", params={"limit": 1000} if provider == "anthropic" else None).raise_for_status().json()
        found = reply if isinstance(reply, list) else reply["data"]
        rows = [{"id": m["id"].removeprefix("models/"), "price": price(provider, m) if provider else None} for m in found if "*" not in m["id"]]
    except httpx.HTTPStatusError as error:
        code = error.response.status_code
        raise ValueError("The API key was rejected" if code in (400, 401, 403) else f"The server replied with error {code}") from None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Could not get a model list. Check the URL. You can still type a model name") from None
    return {"models": sorted(rows, key=lambda m: m["id"]), "key_checked": bool(provider)}


def test(body):
    """One real, very short call. Never raises for model errors."""
    model = settings(complete(body, load()))
    try:
        reply = models.call(model, "Reply with only the word OK.", 60)
    except Exception as error:
        # A timed-out call may still be billed, so count the most it can cost.
        cost = models.price(model, 100, model["params"]["max_tokens"]) if isinstance(error, litellm.Timeout) else 0
        return {"ok": False, "reason": models.explain(error), "cost": cost}
    return {"ok": True, "text": reply["text"][:200], "seconds": reply["ms"] / 1000, "cost": reply["cost_usd"]}
