"""
osa/budget.py: the solution evaluation counter.

Why this exists. The original protocol gave IIA and SA 20,000 iterations and
GA and IGA 3,000 generations. One IIA iteration evaluates a single solution,
while one GA generation evaluates several hundred (population 50, plus the
recomputation in selection, crossover and mutation), so the two budgets differ
by a factor of tens. A comparison made under those budgets does not say which
algorithm is better.

Instead, every algorithm is given the same number of solution evaluations. The
counter is incremented whenever a penalty value is actually computed; a cache
hit does not count. Evaluation count is independent of machine speed, language
and implementation detail, which is what makes the comparison reproducible.

[NEW] This module is new. Neither source work has the concept.
"""

_evaluations: int = 0


def count_evaluation(n: int = 1) -> None:
    """Record one evaluation, or n of them. Called from Solution.fitness() and from the constructive heuristics."""
    global _evaluations
    _evaluations += n


def reset_evaluations() -> None:
    """Zero the counter. Called at the start of every run."""
    global _evaluations
    _evaluations = 0


def evaluations() -> int:
    """Return the running total."""
    return _evaluations
