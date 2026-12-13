"""
osa/metaheuristics.py: iterative improvement and simulated annealing.

Saxena's IIA and SA, reorganised as configurable classes built from the parts
defined earlier (neighbourhood operators and stopping conditions). Changing the
move or the stopping rule is a matter of changing an argument.

[SAXENA] IIA from IIARnd_Rnd.py and IIARnd_BestRnd.py.
         SA from SAARnd_Rnd.py and SAARnd_BestRnd.py. The cooling schedule and
         the Metropolis criterion are unchanged.
[ZHANG]  The strategy pattern follows Algorithm.java.
[NEW]    The common interface.

IIA (iterative improvement):
  each iteration picks a neighbourhood operator at random and applies one move.
  A better solution is accepted, a worse one is rejected. It only ever goes
  downhill, which is why it gets stuck in local optima.

SA (simulated annealing):
  the same, with a temperature. A better solution is always accepted; a worse
  one is accepted with a probability that falls as the temperature falls. The
  analogy is annealing in metallurgy: much random movement while hot, settling
  as it cools. Accepting worse solutions is what lets SA escape local optima.
"""

import random
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from .instance import Solution, Fitness
from .fitness import FitnessCalculator
from .neighbourhood import NeighbourhoodOperator
from . import budget
from .termination import TerminationCriterion, SearchContext


# [NEW] the search result

@dataclass
class SearchResult:
    """
        What a search returns, with the statistics of the run.

        [NEW] Saxena's version had no structured return type.
        """
    best_solution: Solution
    initial_solution: Solution
    iterations_run: int
    elapsed_time: float
    best_fitness: Fitness
    # [SAXENA] convergence trace: the penalty of the solution that would be
    # reported, as it stands after each sample
    convergence: list[float] = field(default_factory=list)
    # [NEW] the cumulative evaluation count matching each convergence sample, used
    #       as the x axis. It has to be evaluations rather than iterations: IIA
    #       evaluates one solution per iteration and GA several hundred per
    #       generation, so an iteration axis would make the population algorithms
    #       look far faster than they are.
    convergence_evals: list[int] = field(default_factory=list)
    # [NEW] evaluations consumed by this search
    evaluations_used: int = 0


# [NEW] convergence sampling

#: one convergence point is recorded every this many evaluations.
#: Recording every iteration would give half a million points under the
#: 500,000 budget, which is neither storable nor plottable.
CONVERGENCE_SAMPLE_INTERVAL = 500


class _ConvergenceRecorder:
    """
        Sample the convergence trace at equal intervals of evaluation count.

        [NEW] What is recorded is the solution that would be reported: the best
              feasible one if any feasible solution has been found, otherwise the
              one with the lowest total penalty. The end of the trace therefore
              equals the number in the results table. Recording the lowest total
              penalty regardless of feasibility, as the first version did, left the
              two disagreeing.
        """

    def __init__(self, interval: int = CONVERGENCE_SAMPLE_INTERVAL):
        self.interval = interval
        self.values: list[float] = []
        self.evals: list[int] = []
        self._next_at = 0

    def record(self, reported_best: float, force: bool = False) -> None:
        used = budget.evaluations()
        if force or used >= self._next_at:
            self.values.append(reported_best)
            self.evals.append(used)
            self._next_at = used + self.interval


# [ZHANG] the metaheuristic base class

class Metaheuristic(ABC):
    """
        Abstract metaheuristic.

        [ZHANG] After Algorithm.java, where the algorithm takes its stopping
        condition as an argument.
        [NEW]   Generalised a step further: it takes the operator list as well.

        A concrete algorithm implements solve(initial_solution, termination) ->
        SearchResult.
        """

    @abstractmethod
    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        """Optimise the initial solution and return the result."""
        ...


# [SAXENA] iterative improvement

class IterativeImprovement(Metaheuristic):
    """
        Iterative improvement, that is, hill climbing.

        [SAXENA] The logic is iia_rnd_rnd() in IIARnd_Rnd.py, lines 205-245. Each
                iteration picks an operator at random and applies one move; better
                is accepted, worse is rejected.

        Configured as:
          iia = IterativeImprovement(
              operators=[Relocate("random"), Swap("random")],
          )
          result = iia.solve(initial_sol, MaxIterations(20000))

        The operator list is what selects which of Saxena's variants this is:
          [Relocate("random"), Swap("random")]                 -> IIA Rnd_Rnd
          [Relocate("best_of_subset"), Swap("best_of_subset")] -> IIA Rnd_BestRnd
        The order does not matter, since the choice each iteration is random.
        """

    def __init__(self, operators: list[NeighbourhoodOperator]):
        if not operators:
            raise ValueError("at least one neighbourhood operator is required")
        self.operators = operators

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        """[SAXENA] the IIA main loop, from iia_rnd_rnd()"""
        current = Solution(list(initial_solution.allocation), initial_solution.instance)
        best = Solution(list(initial_solution.allocation), initial_solution.instance)
        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")

        ctx = SearchContext()
        ctx.start_timer()

        # initial penalty
        current_fit = current.fitness()
        ctx.update(current_fit.total)
        best_fit = current_fit

        # [NEW] if the starting solution is already feasible, record it as the best
        # feasible one
        if current_fit.is_feasible:
            best_feasible = Solution(list(current.allocation), current.instance)
            best_feasible_penalty = current_fit.total

        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fit.total,
            force=True,
        )

        # [SAXENA] main loop
        while not termination.should_stop(ctx):
            # [SAXENA] pick an operator, as neighbourhood_structure = random.choice([...])
            op = random.choice(self.operators)

            # [SAXENA] apply it; the entity and the room are chosen inside the operator
            neighbour, info = op.apply(current)

            # [SAXENA] evaluate the neighbour
            neighbour_fit = neighbour.fitness()

            # [SAXENA] hill-climbing acceptance: better only
            improved = neighbour_fit.total < current_fit.total

            if improved:
                current = neighbour
                current_fit = neighbour_fit

                # [SAXENA] track the best solution
                if neighbour_fit.total < best_fit.total:
                    best = Solution(list(neighbour.allocation), neighbour.instance)
                    best_fit = neighbour_fit

                # [SAXENA] track the best feasible solution
                if neighbour_fit.is_feasible and neighbour_fit.total < best_feasible_penalty:
                    best_feasible = Solution(list(neighbour.allocation), neighbour.instance)
                    best_feasible_penalty = neighbour_fit.total

            # [SAXENA] update the context
            ctx.update(current_fit.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fit.total
            )

        # [SAXENA] report the best feasible solution if there is one, otherwise the best
        final_best = best_feasible if best_feasible is not None else best
        final_fit = final_best.fitness()
        recorder.record(final_fit.total, force=True)

        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_solution,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_fit,
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )


# [SAXENA] simulated annealing

class SimulatedAnnealing(Metaheuristic):
    """
        Simulated annealing.

        [SAXENA] The logic is saa_rnd_rnd() in SAARnd_Rnd.py, lines 246-296. The
                parts specific to SA, linear cooling and the Metropolis criterion,
                are unchanged.

        Compared with IIA:
        - there is a temperature. While it is high, worse solutions are accepted
          readily, which explores; as it falls, they are not, which converges.
        - the temperature falls linearly from initial_temp to zero.

        Configured as:
          sa = SimulatedAnnealing(
              operators=[Relocate("random"), Swap("random")],
              initial_temp=500,
          )
          result = sa.solve(initial_sol, MaxIterations(20000))
        """

    def __init__(
        self,
        operators: list[NeighbourhoodOperator],
        initial_temp: float = 500.0,
        max_iterations: int = 20000,
    ):
        """
                operators: neighbourhood operators, one chosen at random each iteration
                initial_temp: starting temperature (Saxena's default is 500)
                max_iterations: the iteration count the cooling rate is computed from.
                                Saxena had it fixed inside the while loop. When the run
                                stops on MaxIterations(N) this should be N.
                """
        if not operators:
            raise ValueError("at least one neighbourhood operator is required")
        if initial_temp <= 0:
            raise ValueError("initial_temp must be > 0")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.operators = operators
        self.initial_temp = initial_temp
        self.max_iterations = max_iterations

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        """[SAXENA] the SA main loop, from saa_rnd_rnd()"""
        current = Solution(list(initial_solution.allocation), initial_solution.instance)
        best = Solution(list(initial_solution.allocation), initial_solution.instance)
        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")

        ctx = SearchContext()
        ctx.start_timer()

        current_fit = current.fitness()
        ctx.update(current_fit.total)
        best_fit = current_fit
        best_penalty = current_fit.total  # [SAXENA] SA keeps its own best_penalty

        # [NEW] if the starting solution is already feasible, record it as the best
        # feasible one
        if current_fit.is_feasible:
            best_feasible = Solution(list(current.allocation), current.instance)
            best_feasible_penalty = current_fit.total

        # [SAXENA] SA parameters
        temperature = self.initial_temp
        max_iter_estimate = self.max_iterations

        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fit.total,
            force=True,
        )

        # [SAXENA] main loop
        while not termination.should_stop(ctx):
            # [SAXENA] pick an operator
            op = random.choice(self.operators)

            # [SAXENA] apply it
            neighbour, info = op.apply(current)

            # [SAXENA] evaluate
            neighbour_fit = neighbour.fitness()

            # [SAXENA] SA acceptance
            accepted = False
            if neighbour_fit.total < current_fit.total:
                # better is always accepted
                if neighbour_fit.total < best_penalty:
                    best_penalty = neighbour_fit.total
                current = neighbour
                current_fit = neighbour_fit
                accepted = True

            elif neighbour_fit.total > current_fit.total:
                # [SAXENA] worse is accepted with a probability, the Metropolis criterion
                if temperature > 0:
                    acc_prob = math.exp(
                        (current_fit.total - neighbour_fit.total) / temperature
                    )
                else:
                    acc_prob = 0.0

                if acc_prob > random.random():
                    current = neighbour
                    current_fit = neighbour_fit
                    accepted = True

            # [SAXENA] track the best
            if current_fit.total < best_fit.total:
                best = Solution(list(current.allocation), current.instance)
                best_fit = current_fit

            # [SAXENA] track the best feasible
            if current_fit.is_feasible and current_fit.total < best_feasible_penalty:
                best_feasible = Solution(list(current.allocation), current.instance)
                best_feasible_penalty = current_fit.total

            # [SAXENA] linear cooling, from update_temperature() in SAARnd_Rnd.py
            # temperature = temperature - (5 * initial_temperature) / max_iterations
            temperature = temperature - (5.0 * self.initial_temp) / max_iter_estimate

            # [SAXENA] update the context
            ctx.update(current_fit.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fit.total
            )

        # result
        final_best = best_feasible if best_feasible is not None else best
        final_fit = final_best.fitness()
        recorder.record(final_fit.total, force=True)

        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_solution,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_fit,
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )
