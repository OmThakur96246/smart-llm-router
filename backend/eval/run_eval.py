"""Ask the questions, train the classifier and compare the strategies: python eval/run_eval.py [small] [large]

Every reply is saved in eval/replies, so running again only asks what is missing.
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from app import models, router  # noqa: E402

REPLIES = HERE / "replies"
MAX_USD = 0.50  # For all paid replies ever saved.
LIMIT = 30  # Chosen before the test. Tuning them on the test questions would flatter the router.
SUFFIX = "\n\nWork it out briefly if you need to. End with one line: Answer: <only the answer>"
LOCK = threading.Lock()
MARK = re.compile(r"answer(?: is)?:", re.IGNORECASE)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def numbers(text):
    """Every number in the text, as values: 1,350 and 24/5 and "six" all count."""
    text = re.sub(r"[a-z]+", lambda m: str(WORDS.index(m[0])) if m[0] in WORDS else m[0], text.casefold())
    text = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text.replace("\u2212", "-"))
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)
    found = re.findall(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?", text)
    parts = [f.replace(" ", "").partition("/") for f in found]
    return [float(Fraction(top) / Fraction(bottom or 1)) if int(bottom or 1) else float("nan") for top, _, bottom in parts]


def plain(text):
    text = re.sub(r"\s+", " ", text.replace(", ", ",")).strip(" .*`'\"$")
    return re.sub(r"^(the|a|an) ", "", text.casefold())


def final_answer(reply):
    """What follows the last "Answer:", or the last line if the model left it out."""
    text = re.sub(r"[*`$]", "", reply)
    after = MARK.split(text)[-1].strip() or text.strip()
    lines = after.splitlines() or [""]
    return (lines[0] if MARK.search(text) else lines[-1]).strip()


def correct(reply, accepted):
    given = final_answer(reply)
    if re.fullmatch(r"-?[\d.]+(/\d+)?", accepted[0]):
        want = numbers(accepted[0])[0]
        # Whole numbers must match. Fractions and decimals may be rounded. "24/5 (4.8)" says the same thing twice.
        margin = 1e-6 if want == int(want) else abs(want) * 0.005
        # "300 km / 5 hours = 60 km/h" is fine too: what counts is the end of the sum.
        return any(got and all(abs(n - want) <= margin for n in got)
                   for got in (numbers(given), numbers(given.rpartition("=")[2])))
    given = plain(given)
    # Small models sometimes answer first, then write a sentence after "Answer:".
    before = plain(MARK.split(re.sub(r"[*`$]", "", reply))[0])
    if {given, before} & set(map(plain, accepted)):
        return True
    # "The second oldest is Ravi" is fine, a list of several options is not.
    if len(given.split()) > 6 and given.startswith(tuple(f"{plain(a)} " for a in accepted) + tuple(f"{plain(a)}," for a in accepted)):
        return True  # "Mount Everest, located in the Himalayas between..."
    return len(given.split()) <= 15 and given.count(",") <= 1 and any(
        re.search(rf"(?<!\w){re.escape(plain(a))}(?!\w)", given) for a in accepted)


def show_unclear(tier, questions, answers):
    """List every wrong answer and every loosely accepted one, for a person to check."""
    for q in questions:
        text = answers[q["id"]]["text"]
        ok = correct(text, q["answers"])
        if not ok or plain(final_answer(text)) not in map(plain, q["answers"]):
            print(f"  {'ok   ' if ok else 'WRONG'} {tier} {q['id']} want {q['answers'][0]!r}, got {final_answer(text)[:110]!r}")


def paid():
    return sum(r["cost_usd"] for path in REPLIES.glob("*.jsonl") for r in read(path))


def collect(tier, questions, name):
    """Answers by question id. Returns None if some are still missing."""
    path = REPLIES / f"{name}-{tier}.jsonl"
    saved = {r["id"]: r for r in read(path)}
    todo = [q for q in questions if q["id"] not in saved]
    problems = []
    local = models.MODELS[tier]["out"] == 0

    def one(question):
        if problems:
            return
        with LOCK:
            if not local and paid() >= MAX_USD:
                problems.append(f"Stopped at the ${MAX_USD} limit")
                return
        try:
            reply = models.ask(tier, question["q"] + SUFFIX, timeout=600 if local else 120)
        except Exception as error:  # Stop asking: the same problem would repeat for every question.
            problems.append(models.explain(error))
            return
        with LOCK, path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps({"id": question["id"], **reply}, ensure_ascii=False) + "\n")
            saved[question["id"]] = reply
            print(f"{name} {tier}: {len(saved)}/{len(questions)}", flush=True)

    if todo and local:
        models.ask(tier, "Say hello.", timeout=600)  # Load the model first, so loading is not counted.
    # The laptop answers one at a time, or the local times would be wrong.
    with ThreadPoolExecutor(1 if local else 4) as pool:
        list(pool.map(one, todo))
    if len(saved) < len(questions):
        print(f"{name} {tier}: {len(saved)} of {len(questions)} answered. {problems[0] if problems else ''}")
        return None
    return saved


def train(questions, replies):
    """Predict whether the small model gets a question wrong."""
    from sklearn.linear_model import LogisticRegression

    wrong = [not correct(replies[q["id"]]["text"], q["answers"]) for q in questions]
    model = LogisticRegression().fit([router.features(q["q"])[1:] for q in questions], wrong)
    weights = [round(float(w), 4) for w in (model.intercept_[0], *model.coef_[0])]
    router.WEIGHTS.write_text(json.dumps(weights), encoding="utf-8")
    print(f"Classifier trained. The small model got {sum(wrong)} of {len(wrong)} training questions wrong.")
    return weights


def compare(rows):
    """One summary for each strategy, from the same saved replies."""
    summary = {}
    for strategy in ("small", "rules", "learned", "large"):
        used = [strategy if strategy in router.TIERS else router.pick(r[strategy], LIMIT) for r in rows]
        times = sorted(r["ms"][t] for r, t in zip(rows, used))
        low = sum(not r[t] and any(r[u] for u in router.TIERS[router.TIERS.index(t) + 1:]) for r, t in zip(rows, used))
        high = sum(r[t] and any(r[u] for u in router.TIERS[:router.TIERS.index(t)]) for r, t in zip(rows, used))
        summary[strategy] = {
            "correct": sum(r[t] for r, t in zip(rows, used)), "usd": sum(r["cost"][t] for r, t in zip(rows, used)),
            "too_low": low, "too_high": high, "average_s": sum(times) / len(times) / 1000,
            "p95_s": times[-(-len(times) * 95 // 100) - 1] / 1000, "used": {t: used.count(t) for t in router.TIERS},
        }
    return summary


def main(tiers):
    REPLIES.mkdir(exist_ok=True)
    test, training = read(HERE / "questions.jsonl"), read(HERE / "train.jsonl")
    replies = {tier: collect(tier, test, "test") for tier in tiers}
    for tier, answers in replies.items():
        if answers:
            show_unclear(tier, test, answers)
            print(f"{tier}: {sum(correct(answers[q['id']]['text'], q['answers']) for q in test)} of {len(test)} correct")
    trained = collect("small", training, "train") if "small" in tiers else None
    if trained:
        show_unclear("small", training, trained)
    weights = train(training, trained) if trained else None
    print(f"Paid so far: ${paid():.4f}")
    if not weights or not all(replies.get(tier) for tier in router.TIERS):
        raise SystemExit("Not finished: the comparison needs every model's answers. Run this again to continue.")

    rows = [{
        "q": q["q"], "level": q["level"], "rules": router.rules_score(q["q"]), "learned": router.learned_score(q["q"], weights),
        **{t: correct(replies[t][q["id"]]["text"], q["answers"]) for t in router.TIERS},
        "cost": {t: replies[t][q["id"]]["cost_usd"] for t in router.TIERS},
        "ms": {t: replies[t][q["id"]]["ms"] for t in router.TIERS},
    } for q in test]
    summary = compare(rows)
    (HERE / "results.json").write_text(json.dumps(
        {"date": str(date.today()), "trained_on": len(training), "limit": LIMIT, "summary": summary, "questions": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    top = summary["large"]["usd"]
    print("\n| Strategy | Correct | USD per 1,000 | Saved | Too low | Too high | Average s | p95 s |\n|---|---|---|---|---|---|---|---|")
    for name, s in summary.items():
        print(f"| {name} | {s['correct']} of {len(rows)} | {1000 * s['usd'] / len(rows):.2f} | {100 * (1 - s['usd'] / top):.0f}% | "
              f"{s['too_low']} | {s['too_high']} | {s['average_s']:.1f} | {s['p95_s']:.1f} |")


if __name__ == "__main__":
    main(sys.argv[1:] or router.TIERS)
