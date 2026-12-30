"""Decide which model size a prompt needs. The page scores prompts the same way: keep the two in step."""
import json
import math
import re
from pathlib import Path

TIERS = ("small", "large")
WEIGHTS = Path(__file__).parent.parent / "eval" / "weights.json"

# re.ASCII makes \b and \d mean what they mean in the page's JavaScript.
FLAGS = re.IGNORECASE | re.ASCII
RULES = [
    ("Contains code", 25, re.compile(r"```|\b(def|function|class|sql|regex|python|javascript|bug|code|api|query|algorithm)\b", FLAGS)),
    ("Needs maths", 25, re.compile(r"\d\s*[-+*/^%=]\s*\d|\b(calculate|probability|percent|prove|equation|average|interest)\b|\d%", FLAGS)),
    ("Several steps", 22, re.compile(r"\b(then|compare|step by step|plan|design|first|after that|each of)\b", FLAGS)),
    ("Asks for reasoning", 20, re.compile(r"\b(why|explain|trade-?offs?|analy[sz]e|evaluate|recommend|debug|choose)\b", FLAGS)),
    ("Simple lookup", -15, re.compile(r"^(what is|what's|who|when|where|define|translate|spell|name)\b", FLAGS)),
]


def half_up(x):
    return math.floor(x + 0.5)  # Like Math.round. Python's round() sends .5 to the even number.


def rules_score(prompt):
    points = sum(points for _, points, pattern in RULES if pattern.search(prompt.strip()))
    return max(0, min(100, min(25, half_up(len(prompt.split()) * 0.7)) + points))


def features(prompt):
    return [
        1, min(2, len(prompt.split()) / 20),
        *(int(bool(pattern.search(prompt.strip()))) for _, _, pattern in RULES),
        int(bool(re.search(r"\d", prompt, re.ASCII))),
    ]


def load_weights():
    """None until eval/run_eval.py has trained the classifier."""
    return json.loads(WEIGHTS.read_text(encoding="utf-8")) if WEIGHTS.exists() else None


def learned_score(prompt, weights):
    """The chance, 0 to 100, that the small model gets this wrong."""
    return half_up(100 / (1 + math.exp(-sum(w * x for w, x in zip(weights, features(prompt), strict=True)))))


def pick(score, large_from):
    return "large" if score >= large_from else "small"
