import pytest

from app import router
from eval.run_eval import compare, correct


@pytest.mark.parametrize("reply, accepted, expected", [
    ("Work: 5 + 5\nAnswer: 1,350 rupees", ["1350"], True),
    ("**Answer:** 12.", ["12"], True),
    ("Answer: 12 or 13", ["12"], False),
    ("Answer: 121", ["12"], False),
    ("Answer: 0.1515", ["5/33"], True),
    ("Answer: \\frac{5}{33}", ["5/33"], True),
    ("Answer: \u221286", ["-86"], True),
    ("Answer: 86", ["-86"], False),
    ("Answer: The second oldest is Ravi.", ["Ravi"], True),
    ("Answer: cherry, fig, lemon", ["cherry"], False),
    ("Answer: [2,6]", ["[2, 6]"], True),
    ("Answer: `O(log n)`", ["O(log n)"], True),
    ("Mount Everest, located in the Himalayas between Nepal and Tibet, stands at a height of 8,849 metres, more or less", ["Mount Everest"], True),
    ("First find 142 - 12. Therefore, the answer is: 130.", ["130"], True),
    ("Answer: unhappy", ["happy"], False),
    ("Answer:\nMars", ["Mars"], True),
    ("It is Mars", ["Mars"], True),
    ("Answer: 1/0", ["12"], False),
    ("Answer: 300 km / 5 hours = 60 km/h", ["60"], True),
    ("Answer: 60 km = 5 hours", ["60"], False),
    ("Negative.\n\nAnswer: The product has quality issues.", ["negative"], True),
    ("Answer: 24/5 hours (4.8 hours)", ["24/5"], True),
    ("Answer: 24/5 hours (5 hours)", ["24/5"], False),
    ("A hexagon has six sides.", ["6"], True),
    ("Green, as the wavelengths of light combine to create a shade of green.", ["green"], True),
    ("", ["12"], False),
])
def test_grading(reply, accepted, expected):
    assert correct(reply, accepted) is expected


def test_compare_counts_wrong_routes():
    def row(score, small, large):
        return {"rules": score, "learned": score, "small": small, "large": large,
                "cost": {"small": 0, "large": 10}, "ms": {"small": 1000, "large": 3000}}

    # Sent too low, sent too high, right size, and one that nobody can answer.
    result = compare([row(29, False, True), row(90, True, True), row(30, False, True), row(0, False, False)])
    assert {k: result["rules"][k] for k in ("correct", "usd", "too_low", "too_high", "p95_s")} == {
        "correct": 2, "usd": 20, "too_low": 1, "too_high": 1, "p95_s": 3}
    assert result["rules"]["used"] == dict(zip(router.TIERS, (2, 2)))
