import httpx
import litellm
import pytest

from app import external, main, models
from tests.test_api import HARD, api, chat  # noqa: F401  api is a fixture

NEW = {"provider": "openai", "key": "sk-private", "model": "big-model", "name": "Big", "pin": 2, "pout": 8}


def post(api, path, **body):
    return api.post(f"/api/models/{path}", json=body)


def test_added_model_can_take_a_job_and_its_key_stays_private(api):
    assert post(api, "add", **NEW).status_code == 200
    reply = post(api, "use", tier="large", name="Big")
    assert reply.json()["use"] == {"small": "Llama 3.2 3B", "large": "Big"}
    for path in ("/api/models", "/api/state"):
        assert "sk-private" not in api.get(path).text
    assert models.MODELS["large"]["id"] == "openai/big-model" and models.MODELS["large"]["params"]["api_key"] == "sk-private"
    answer = chat(api, HARD).json()
    assert answer["model_name"] == "Big" and answer["cost_usd"] == pytest.approx((10 * 2 + 100 * 8) / 1e6)
    assert "sk-private" not in api.get("/api/logs").text


def test_removing_a_model_gives_the_job_back(api):
    post(api, "add", **NEW)
    post(api, "use", tier="large", name="Big")
    chat(api, HARD)
    assert post(api, "remove", name="Big").json()["use"]["large"] == "Haiku 5.5"
    assert models.MODELS["large"]["name"] == "Haiku 5.5" and "sk-private" not in external.PATH.read_text()
    assert chat(api, HARD).json()["cached"] is False
    assert api.get("/api/logs").json()[0]["model_name"] == "Big"  # The log keeps who really answered.


def test_removing_never_leaves_one_model_with_both_jobs(api):
    post(api, "add", **NEW)
    post(api, "use", tier="large", name="Big")
    post(api, "use", tier="small", name="Haiku 5.5")
    assert post(api, "remove", name="Big").json()["use"] == {"small": "Llama 3.2 3B", "large": "Haiku 5.5"}


def test_one_model_cannot_have_both_jobs(api):
    assert post(api, "use", tier="small", name="Haiku 5.5").status_code == 400
    assert post(api, "use", tier="small", name="Nobody").status_code == 400


def test_spent_budget_never_uses_a_paid_model(api, monkeypatch):
    post(api, "add", **NEW)
    post(api, "use", tier="small", name="Big")
    monkeypatch.setattr(main, "BUDGET", 0)
    assert chat(api).status_code == 502
    assert api.calls == []


@pytest.mark.parametrize("change, reason", [
    ({"key": ""}, "Enter your OpenAI API key"),
    ({"key": "sk with space"}, "characters"),
    ({"provider": "nobody"}, "Unknown provider"),
    ({"provider": "other", "url": "file:///c:/x"}, "http://"),
    ({"model": " "}, "model name"),
    ({"name": "haiku 5.5"}, "already"),
])
def test_bad_models_are_refused(api, change, reason):
    reply = post(api, "add", **{**NEW, **change})
    assert reply.status_code == 400 and reason in reply.json()["detail"]
    assert not external.PATH.exists()


def test_saved_key_is_reused_only_for_the_same_provider(api):
    post(api, "add", **NEW)
    assert post(api, "add", **{**NEW, "key": "", "name": "Second"}).status_code == 200
    assert external.load()["added"][1]["key"] == "sk-private"
    assert post(api, "add", **{**NEW, "provider": "groq", "key": "", "name": "Third"}).status_code == 400
    post(api, "add", **{**NEW, "provider": "other", "url": "http://localhost:1234/v1", "key": "", "name": "Local"})
    assert external.settings(external.load()["added"][2])["params"]["api_key"] == "no-key"


def test_find_reads_prices_and_checks_the_key(api, monkeypatch):
    def server(request):
        if request.headers["authorization"] != "Bearer good":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"id": "a/b", "pricing": {"prompt": "0.000004", "completion": "0.00002"}},
                                                  {"id": "auto", "pricing": {"prompt": "-1", "completion": "-1"}}]})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(server), **kw))
    found = post(api, "find", provider="openrouter", key="good").json()
    assert found == {"models": [{"id": "a/b", "price": [4, 20]}, {"id": "auto", "price": None}], "key_checked": True}
    assert post(api, "find", provider="openrouter", key="bad").json()["detail"] == "The API key was rejected"


def test_failed_test_call_hides_details(api, monkeypatch):
    def refuse(**kwargs):
        raise litellm.AuthenticationError(message=f"bad key {kwargs['api_key']}", model="m", llm_provider="p")

    monkeypatch.setattr(litellm, "completion", refuse)
    assert post(api, "test", **NEW).json() == {"ok": False, "reason": "The API key was rejected", "cost": 0}


def test_model_tests_count_in_the_budget(api, monkeypatch):
    monkeypatch.setattr(models, "call", lambda *args: {"text": "OK", "ms": 5, "cost_usd": 0.5})
    monkeypatch.setattr(main, "BUDGET", 0.5)
    assert post(api, "test", **NEW).json()["ok"]
    assert api.get("/api/state").json()["spent"] == 0.5 and api.get("/api/logs").json() == []
    assert post(api, "test", **NEW).status_code == 400
    assert post(api, "test", **{**NEW, "pin": 0, "pout": 0}).status_code == 200
