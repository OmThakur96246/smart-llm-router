import json
import re
import shutil
import subprocess

import litellm
import pytest
from fastapi.testclient import TestClient

from app import db, external, main, models, router

EASY = "What is the capital of Karnataka?"
HARD = "Compare SQL and NoSQL for a payments app, then explain which one you would choose and why."


@pytest.fixture
def api(tmp_path, monkeypatch):
    """The API with an empty database and fake models. api.fail maps a tier to the errors it raises, in order."""
    monkeypatch.setattr(db, "PATH", tmp_path / "test.db")
    monkeypatch.setattr(external, "PATH", tmp_path / "custom_models.json")
    monkeypatch.setattr(models, "MODELS", dict(external.BUILT_IN))
    client = TestClient(main.app, base_url="http://localhost")
    client.calls, client.fail = [], {}

    def ask(tier, prompt, timeout=60):
        client.calls.append(tier)
        if client.fail.get(tier):
            raise client.fail[tier].pop(0)
        return {"text": f"{tier} answer", "input_tokens": 10, "output_tokens": 100, "ms": 5,
                "cost_usd": models.cost_of(tier, 10, 100)}

    monkeypatch.setattr(models, "ask", ask)
    return client


def error(kind, message="sk-secret"):
    return kind(message=message, model="m", llm_provider="p")


def chat(api, message=EASY, **settings):
    return api.post("/chat", json={"message": message, "strategy": "rules", **settings})


def test_easy_goes_small_and_hard_goes_large(api):
    assert chat(api).json()["model"] == "small"
    hard = chat(api, HARD).json()
    assert (hard["model"], hard["route"], hard["fallback"]) == ("large", "large", False)
    assert hard["cost_usd"] == pytest.approx((10 * 0.1 + 100 * 0.5) / 1e6)


def test_pick_limits():
    assert [router.pick(n, 30) for n in (29, 30)] == ["small", "large"]
    assert router.pick(100, 101) == "small"


def test_repeat_is_cached_but_other_settings_are_not(api):
    chat(api, HARD)
    again = chat(api, HARD).json()
    assert again["cached"] and again["cost_usd"] == 0 and again["answer"] == "large answer"
    chat(api, HARD, large_from=101)
    chat(api, HARD, use_cache=False)
    assert api.calls == ["large", "small", "large"]


def test_saved_answers_expire(api, monkeypatch):
    chat(api)
    assert chat(api).json()["cached"]
    monkeypatch.setattr(db, "CACHE_HOURS", 0)
    assert not chat(api).json()["cached"]


def test_classifier_is_the_default(api):
    reply = api.post("/chat", json={"message": EASY}).json()
    assert reply["model"] == "small" and api.get("/api/logs").json()[0]["strategy"] == "learned"


def test_changed_model_does_not_reuse_old_answers(api, monkeypatch):
    chat(api)
    monkeypatch.setitem(models.MODELS, "small", {**models.MODELS["small"], "id": "ollama_chat/other"})
    assert not chat(api).json()["cached"]


def test_temporary_error_is_retried(api):
    api.fail["small"] = [error(litellm.RateLimitError)]
    reply = chat(api).json()
    assert reply["model"] == "small" and api.calls == ["small", "small"]


def test_fallback_uses_the_other_model_and_is_not_cached(api):
    api.fail["large"] = [error(litellm.Timeout), error(litellm.Timeout)]
    reply = chat(api, HARD).json()
    assert (reply["route"], reply["model"], reply["fallback"]) == ("large", "small", True)
    assert reply["cost_usd"] == pytest.approx(models.cost_of("large", len(HARD), 4000))  # The timeout may be billed.
    assert not chat(api, HARD).json()["cached"]
    api.fail["small"] = [error(litellm.AuthenticationError)]
    assert chat(api).json()["model"] == "large"
    assert api.calls == ["large", "small", "large", "small", "small", "large"]


def test_all_models_down_is_logged_and_hides_details(api):
    for tier in router.TIERS:
        api.fail[tier] = [error(litellm.AuthenticationError)]
    reply = chat(api)
    assert reply.status_code == 502 and "sk-secret" not in reply.text
    assert api.get("/api/logs").json()[0]["error"] is True
    assert chat(api).json()["cached"] is False


def test_spent_budget_uses_only_the_free_model(api, monkeypatch):
    monkeypatch.setattr(main, "BUDGET", 0.00001)
    chat(api, HARD)
    assert chat(api, HARD + " Again?").json()["over_budget"] is True
    api.fail["small"] = [error(litellm.Timeout)]
    assert chat(api, HARD + " And again?").status_code == 502
    assert api.calls == ["large", "small", "small"]


def test_empty_reply_is_paid_for_and_falls_back(api, monkeypatch):
    fake = models.ask
    monkeypatch.setattr(models, "ask", lambda tier, prompt: {**fake(tier, prompt), **({"text": ""} if tier == "large" else {})})
    reply = chat(api, HARD).json()
    assert reply["model"] == "small"
    assert reply["cost_usd"] == pytest.approx(models.cost_of("large", 10, 100))


def test_bad_input_is_rejected(api):
    assert chat(api, "   ").status_code == 422
    assert chat(api, "x" * 8001).status_code == 422
    assert chat(api, strategy="cascade").status_code == 422
    assert api.calls == []


def test_other_websites_are_refused(api):
    body = json.dumps({"message": EASY})
    assert api.post("/chat", content=body, headers={"Host": "evil.example", "Content-Type": "application/json"}).status_code == 400
    # A page on another site can only send this type without asking the browser first.
    assert api.post("/chat", content=body, headers={"Content-Type": "text/plain"}).status_code == 422
    assert api.calls == []


def test_classifier_needs_training(api, monkeypatch, tmp_path):
    monkeypatch.setattr(router, "WEIGHTS", tmp_path / "none.json")
    assert chat(api, strategy="learned").status_code == 409


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_page_scores_prompts_like_the_api():
    page = main.PAGE.read_text(encoding="utf-8")
    code = "\n".join(re.search(pattern, page, re.M).group() for pattern in (
        r"^const RULES=.*$", r"^const words=.*$", r"^function rules\(.*$", r"^const feat=.*$"))
    prompts = [EASY, HARD, "", "What is 15% of 240?", "one two three four five", "naïve café 3 + 4", "Why?\nThen ```x```",
               "Prove it: 2^10 = 1024", "word " * 60, "Define API", "code_review de la classe", "५ + ५"]
    prompts += [json.loads(line)["q"] for path in (main.BACKEND / "eval").glob("*.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
    script = f"{code}\nconsole.log(JSON.stringify({json.dumps(prompts)}.map(q=>[rules(q).n,feat(q)])))"
    output = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    for prompt, (score, features) in zip(prompts, json.loads(output), strict=True):
        assert router.rules_score(prompt) == score, prompt
        assert router.features(prompt) == pytest.approx(features), prompt
