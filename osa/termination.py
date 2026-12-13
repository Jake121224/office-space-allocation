"""
osa/termination.py: configurable stopping conditions.

The design follows Zhang's osa.termination package, rewritten in Python so that
stopping conditions can be composed. It replaces the 20,000 iterations Saxena
hard-coded into the while loop.

[ZHANG]  Design after TerminationInterface / TerminationCollection.
[NEW]    Python implementation using ABC and dataclass.

Five conditions are provided:
  MaxIterations       stop after N iterations
  MaxEvaluations      stop after N solution evaluations (the fair-comparison budget)
  MaxTime             stop after N seconds
  NoImprovement       stop after N iterations without improvement
  CombinedTermination combine several conditions, either "any" or "all"

For example:
  stop = CombinedTermination([
      MaxIterations(20000),
      NoImprovement(5000),
  ], strategy="any")
  # stop at 20,000 iterations, or after 5,000 with no improvement
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from . import budget
from .instance import Solution


# [NEW] SearchContext: the state a stopping condition looks at

@dataclass
class SearchContext:
    """
        State of the search in progress.

        The main loop of a metaheuristic updates this object once per iteration and
        the stopping conditions read it.

        [ZHANG] Corresponds to startTime / currentTime / currentNoImprovements in
        Algorithm.java.
        """
    iteration: int = 0
    elapsed_time: float = 0.0           # seconds since the search started
    no_improvement_count: int = 0       # consecutive iterations without improvement
    best_fitness: float = float("inf")  # best penalty so far
    current_fitness: float = float("inf")  # penalty this iteration

    # internal, not visible to stopping conditions
    _start_time: float = field(default=0.0, repr=False)
    _last_best: float = field(default=float("inf"), repr=False)

    def start_timer(self):
        """Start the clock."""
        self._start_time = time.time()

    def update(self, current_fitness: float):
        """
                Call once at the end of each iteration. Updates the iteration count,
                the clock and the no-improvement counter.
                """
        self.iteration += 1
        self.elapsed_time = time.time() - self._start_time
        self.current_fitness = current_fitness

        if current_fitness < self.best_fitness:
            self.best_fitness = current_fitness
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1


# [ZHANG] the stopping-condition interface, after TerminationInterface.java

class TerminationCriterion(ABC):
    """
        Abstract stopping condition.

        [ZHANG] Corresponds to TerminationInterface. A concrete condition only has
        to implement should_stop(context) -> bool.
        """

    @abstractmethod
    def should_stop(self, context: SearchContext) -> bool:
        """Decide whether the search should stop."""
        ...


# the concrete conditions

class MaxIterations(TerminationCriterion):
    """
        Stop at iteration N.

        [NEW] Replaces Saxena's while(num_iterations != 20000).
        """

    def __init__(self, max_iter: int):
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.max_iter = max_iter

    def should_stop(self, context: SearchContext) -> bool:
        return context.iteration >= self.max_iter

    def __repr__(self) -> str:
        return f"MaxIterations({self.max_iter})"


class MaxTime(TerminationCriterion):
    """
        Stop after N seconds.

        [ZHANG] Corresponds to TerminationTime.
        """

    def __init__(self, max_seconds: float):
        if max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        self.max_seconds = max_seconds

    def should_stop(self, context: SearchContext) -> bool:
        return context.elapsed_time >= self.max_seconds

    def __repr__(self) -> str:
        return f"MaxTime({self.max_seconds}s)"


class MaxEvaluations(TerminationCriterion):
    """
        Stop after N solution evaluations.

        [NEW] Neither source work has this condition.

        MaxIterations is unfair across algorithm types: one IIA iteration evaluates
        a single solution, one GA generation evaluates several hundred. Counting
        evaluations instead puts single-solution and population algorithms on the
        same scale. It is the usual choice in empirical work on metaheuristics, and
        it is independent of machine speed and language, so results can be
        reproduced.

        The counter is global, so budget.reset_evaluations() must be called before
        every run.
        """

    def __init__(self, max_evaluations: int):
        if max_evaluations < 1:
            raise ValueError("max_evaluations must be >= 1")
        self.max_evaluations = max_evaluations

    def should_stop(self, context: SearchContext) -> bool:
        return budget.evaluations() >= self.max_evaluations

    def __repr__(self) -> str:
        return f"MaxEvaluations({self.max_evaluations})"


class NoImprovement(TerminationCriterion):
    """
        Stop after N iterations without a better solution.

        [ZHANG] Corresponds to TerminationNoImprovement.
        """

    def __init__(self, max_stagnant: int):
        if max_stagnant < 1:
            raise ValueError("max_stagnant must be >= 1")
        self.max_stagnant = max_stagnant

    def should_stop(self, context: SearchContext) -> bool:
        return context.no_improvement_count >= self.max_stagnant

    def __repr__(self) -> str:
        return f"NoImprovement({self.max_stagnant})"


class CombinedTermination(TerminationCriterion):
    """
        Combine several stopping conditions.

        [ZHANG] Corresponds to TerminationCollection, a Composite.

        strategy:
          "any" stop as soon as one condition is met (default)
          "all" stop only when all of them are
        """

    def __init__(self, criteria: list[TerminationCriterion], strategy: str = "any"):
        if not criteria:
            raise ValueError("at least one termination condition is required")
        if strategy not in ("any", "all"):
            raise ValueError("strategy must be 'any' or 'all'")
        self.criteria = criteria
        self.strategy = strategy

    def should_stop(self, context: SearchContext) -> bool:
        if self.strategy == "any":
            return any(c.should_stop(context) for c in self.criteria)
        else:
            return all(c.should_stop(context) for c in self.criteria)

    def __repr__(self) -> str:
        return f"Combined({self.strategy}: {self.criteria})"
