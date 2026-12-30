"""The API and the page: uvicorn app.main:app"""
import json
import os
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db, external, models, router

BACKEND = Path(__file__).parent.parent
PAGE = BACKEND.parent / "ui" / "smart-llm-router-ui.html"
RESULTS = BACKEND / "eval" / "results.json"
BUDGET = float(os.getenv("BUDGET_USD") or 5)
external.apply(external.load())

app = FastAPI(title="Smart LLM Router")
# No CORS on purpose: together with this host check, it stops other websites from spending your money.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


class Chat(BaseModel):
    message: str = Field(max_length=8000)
    strategy: Literal["rules", "learned", "large"] = "learned"
    large_from: int = Field(30, ge=0, le=101)
    use_cache: bool = True

    @field_validator("message")
    @classmethod
    def not_blank(cls, message):
        if not message.strip():
            raise ValueError("Enter a prompt")
        return message.strip()


class NewModel(BaseModel):
    provider: str = Field(max_length=40)  # A key of external.PROVIDERS, or "other" for a URL
    url: str = Field("", max_length=500)
    key: str = Field("", max_length=500)
    model: str = Field("", max_length=200)
    name: str = Field("", max_length=40)
    pin: float = Field(0, ge=0, allow_inf_nan=False)
    pout: float = Field(0, ge=0, allow_inf_nan=False)


class Use(BaseModel):
    tier: Literal["small", "large"]
    name: str


class Name(BaseModel):
    name: str


def cache_key(body, weights):
    """Settings and models are part of the key, so changing them never returns an answer from another setup."""
    used = [[m["id"], m["params"].get("api_base")] for m in models.MODELS.values()]
    return json.dumps([body.message, body.strategy, body.large_from, weights, used])


def since(start):
    return round(1000 * (time.perf_counter() - start))


@app.post("/chat")
def chat(body: Chat):
    start = time.perf_counter()
    trace = []
    weights = router.load_weights() if body.strategy == "learned" else None
    if body.strategy == "learned" and not weights:
        raise HTTPException(409, "The classifier is not trained yet. Run eval/run_eval.py first")
    score = router.learned_score(body.message, weights) if weights else router.rules_score(body.message)

    key = cache_key(body, weights)
    if body.use_cache:
        saved = db.get_cached(key)
        trace.append({"step": "Cache lookup", "ms": since(start), "info": "Same prompt found" if saved else "Nothing saved", "failed": False})
        if saved:
            return finish(body, start, {**saved, "score": score, "cached": True, "fallback": False, "cost_usd": 0, "trace": trace})

    # shortcut: requests running at the same moment can pass the budget slightly, use a lock if that ever matters
    tight = db.spent() >= BUDGET
    route = (models.free_tiers() or ["small"])[0] if tight else "large" if body.strategy == "large" else router.pick(score, body.large_from)
    trace.append({"step": "Router", "ms": 0, "failed": False,
                  "info": "Budget spent, using free models only" if tight else f"Difficulty {score}, chose {models.MODELS[route]['name']}"})
    try:
        model, reply, steps, cost = models.answer(body.message, route, only_free=tight)
    except models.NoAnswer as error:
        failed = finish(body, start, {"route": route, "score": score, "cost_usd": error.cost, "trace": trace + error.trace, "error": True})
        return JSONResponse({**failed, "detail": "Every model failed. Last error: " + error.trace[-1]["info"]}, 502)
    result = {"answer": reply["text"], "model": model, "model_name": models.MODELS[model]["name"], "route": route,
              "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"]}
    # The last check is for a model that was swapped on the page while this request was running.
    if body.use_cache and model == route and not tight and key == cache_key(body, weights):  # A stand-in's answer must not outlive the outage.
        db.save_cached(key, result)
    return finish(body, start, {**result, "score": score, "cached": False, "fallback": model != route,
                                "over_budget": tight, "cost_usd": cost, "trace": trace + steps})


def finish(body, start, result):
    result["latency_ms"] = since(start)
    if not result.get("error"):  # Saved now, because the large model and its price can change later.
        result["always_large_usd"] = models.cost_of("large", result["input_tokens"], result["output_tokens"])
    db.add_log(result["cost_usd"], {**result, "message": body.message, "strategy": body.strategy})
    return result


@app.get("/api/state")
def state():
    return {
        "models": {tier: {"name": m["name"], "pin": m["in"], "pout": m["out"]} for tier, m in models.MODELS.items()},
        "budget": BUDGET, "spent": db.spent(),
        "tested": {tier: m["name"] for tier, m in external.BUILT_IN.items()}, "weights": router.load_weights(),
    }


def checked(action, *args):
    try:
        return action(*args)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None


@app.get("/api/models")
def list_models():
    return external.listing()


@app.post("/api/models/find")
def find_models(body: NewModel):
    return checked(external.find, body.model_dump())


@app.post("/api/models/test")
def test_model(body: NewModel):
    if (body.pin or body.pout) and db.spent() >= BUDGET:
        raise HTTPException(400, "The budget is spent, so paid models cannot be tested")
    result = checked(external.test, body.model_dump())
    db.add_log(result["cost"], {"test": True})
    return result


@app.post("/api/models/add")
def add_model(body: NewModel):
    checked(external.add, body.model_dump())
    return external.listing()


@app.post("/api/models/remove")
def remove_model(body: Name):
    checked(external.remove, body.name)
    return external.listing()


@app.post("/api/models/use")
def use_model(body: Use):
    checked(external.use, body.tier, body.name)
    return external.listing()


@app.get("/api/logs")
def logs():
    return db.logs()


@app.get("/api/eval")
def evaluation():
    """Null until eval/run_eval.py has answers from both models."""
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else None


@app.get("/")
def page():
    return FileResponse(PAGE, headers={"Cache-Control": "no-cache"})
