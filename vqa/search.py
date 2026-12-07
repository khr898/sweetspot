"""Bisection over the compression index: larger c means a smaller, lower-quality file."""
from collections.abc import Callable

from .models import SweepPoint


def find_optimum(c_lo: int, c_hi: int,
                 evaluate: Callable[[int], SweepPoint]) -> list[SweepPoint]:
    """Return every evaluated point. An invalid point counts as a failure."""
    seen: dict[int, SweepPoint] = {}

    def passes(c: int) -> bool:
        if c not in seen:
            seen[c] = evaluate(c)
        return seen[c].passed

    def bisect(lo: int, hi: int) -> int:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if passes(mid):
                lo = mid
            else:
                hi = mid
        return lo

    if passes(c_lo) and not passes(c_hi):
        best = bisect(c_lo, c_hi)
        # A single noisy pass must not become the answer: check its better-quality side.
        if best - 1 >= c_lo and best - 1 not in seen and not passes(best - 1):
            bisect(c_lo, best - 1)
    return list(seen.values())
