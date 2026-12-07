import ast
import math
import random
from pathlib import Path

import pytest

from tests.helpers import make_info
from tests.test_decision import clip, encoded
from vqa import encoders
from vqa.config import Settings
from vqa.decision import aggregate, decide, point_passes
from vqa.search import find_optimum

S = Settings()
C_LO, C_HI = 10, 40                       # x264's range


def make_point(c, passes, valid=True):
    scores = [clip(96, 92) if passes else clip(80, 70)] * 3 if valid else [None]
    got = aggregate(c, c, scores, [encoded()] * len(scores), S)
    got.passed = point_passes(got, S)
    return got


def run(curve, lo=C_LO, hi=C_HI):
    """curve(c) -> True (pass), False (fail) or None (invalid)."""
    calls = []

    def evaluate(c):
        calls.append(c)
        result = curve(c)
        return make_point(c, bool(result), valid=result is not None)

    return find_optimum(lo, hi, evaluate), calls


def optimum(points, lo=C_LO, hi=C_HI):
    return decide(points, encoders.get("x264"), make_info(), S)


@pytest.mark.parametrize("last_pass", [10, 11, 25, 39])
def test_finds_the_crossover(last_pass):
    points, calls = run(lambda c: c <= last_pass)
    assert optimum(points).optimal_q == last_pass
    assert any(p.c == last_pass + 1 and not p.passed for p in points)
    assert len(calls) == len(set(calls))


def test_all_pass_takes_two_evaluations():
    points, calls = run(lambda c: True)
    assert calls == [10, 40] and optimum(points).status == "range_limited"


def test_all_fail_takes_one_evaluation():
    points, calls = run(lambda c: False)
    assert calls == [10] and optimum(points).status == "unreachable"


def test_confirmation_repeats_the_search_when_the_neighbour_fails():
    # c=24 fails although c=25 passes: the answer must stay below the failure.
    points, calls = run(lambda c: c <= 25 and c != 24)
    assert optimum(points).optimal_q == 23
    assert len(calls) == len(set(calls))


def test_p1_matches_brute_force_on_monotone_curves():
    rng = random.Random(1234)
    for _ in range(500):
        lo = rng.randint(-120, 40)
        hi = lo + rng.randint(1, 200)
        last = rng.randint(lo - 1, hi)           # lo - 1 means nothing passes
        points, calls = run(lambda c: c <= last, lo, hi)
        passing = [p.c for p in points if p.passed]
        assert (max(passing) if passing else lo - 1) == last
        assert len(calls) == len(set(calls))
        assert len(calls) <= math.ceil(math.log2(hi - lo)) + 4 if hi - lo > 1 else len(calls) <= 2


def test_p2_never_beyond_a_failure_with_noise():
    rng = random.Random(99)
    for _ in range(500):
        last = rng.randint(C_LO, C_HI - 2)
        noise = {rng.randint(C_LO + 1, C_HI): None for _ in range(rng.randint(0, 2))}
        noise[rng.randint(last + 2, C_HI)] = True          # one out-of-order pass
        points, calls = run(lambda c: noise.get(c, c <= last))
        assert len(calls) == len(set(calls))
        got = optimum(points)
        if got.optimal_q is not None:
            failures = [p.c for p in points if p.valid and not p.passed]
            assert all(got.optimal_q < c for c in failures)


def test_search_depends_only_on_models():
    tree = ast.parse(Path("vqa/search.py").read_text())
    imported = [node.module for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.level]
    assert imported == ["models"]
