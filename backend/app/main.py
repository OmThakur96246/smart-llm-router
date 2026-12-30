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

from . import db, models, router

BACKEND = Path(__file__).parent.parent
PAGE = BACKEND.parent / "ui" / "smart-llm-router-ui.html"
RESULTS = BACKEND / "eval" / "results.json"
BUDGET = float(os.getenv("BUDGET_USD") or 5)

app = FastAPI(title="Smart LLM Router")
# No CORS on purpose: together with this host check, it stops other websites from spending your money.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


class Chat(BaseModel):
    message: str = Field(max_length=8000)
    strategy: Literal["rules", "learned", "large"] = "rules"
    large_from: int = Field(30, ge=0, le=101)
    use_cache: bool = True

    @field_validator("message")
    @classmethod
    def not_blank(cls, message):
        if not message.strip():
            raise ValueError("Enter a prompt")
        return message.strip()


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

    # Settings and models are part of the key, so changing them never returns an answer from another setup.
    key = json.dumps([body.message, body.strategy, body.large_from, weights,
                      [m["id"] for m in models.MODELS.values()]])
    if body.use_cache:
        saved = db.get_cached(key)
        trace.append({"step": "Cache lookup", "ms": since(start), "info": "Same prompt found" if saved else "Nothing saved", "failed": False})
        if saved:
            return finish(body, start, {**saved, "score": score, "cached": True, "fallback": False, "cost_usd": 0, "trace": trace})

    # shortcut: requests running at the same moment can pass the budget slightly, use a lock if that ever matters
    tight = db.spent() >= BUDGET
    route = "small" if tight else "large" if body.strategy == "large" else router.pick(score, body.large_from)
    trace.append({"step": "Router", "ms": 0, "failed": False,
                  "info": "Budget spent, using small" if tight else f"Difficulty {score}, chose {models.MODELS[route]['name']}"})
    try:
        model, reply, steps, cost = models.answer(body.message, route, only_small=tight)
    except models.NoAnswer as error:
        failed = finish(body, start, {"route": route, "score": score, "cost_usd": error.cost, "trace": trace + error.trace, "error": True})
        return JSONResponse({**failed, "detail": "Every model failed. Last error: " + error.trace[-1]["info"]}, 502)
    result = {"answer": reply["text"], "model": model, "route": route,
              "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"]}
    if body.use_cache and model == route and not tight:  # A stand-in's answer must not outlive the outage.
        db.save_cached(key, result)
    return finish(body, start, {**result, "score": score, "cached": False, "fallback": model != route,
                                "over_budget": tight, "cost_usd": cost, "trace": trace + steps})


def finish(body, start, result):
    result["latency_ms"] = since(start)
    db.add_log(result["cost_usd"], {**result, "message": body.message, "strategy": body.strategy})
    return result


@app.get("/api/state")
def state():
    return {
        "models": {tier: {"name": m["name"], "pin": m["in"], "pout": m["out"]} for tier, m in models.MODELS.items()},
        "budget": BUDGET, "spent": db.spent(), "weights": router.load_weights(),
    }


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
