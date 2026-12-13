"""
osa/swarm.py: two nature-inspired population algorithms, artificial bee colony
and harmony search.

[NEW] This module is new.

Why these two
-------------
Saxena (2023) proposes two things in his future work: adding population
algorithms to the library, which evolutionary.py does, and adding
nature-inspired ones. He notes in particular that artificial bee colony (Bolaji,
Michael and Shola, 2017) and harmony search (Awadallah et al., 2012) do well on
nott but have never been tested on the PNe150 and SVe150 families. This module
adds both.

They matter to the dissertation for more than completeness. Section 7.3.1
concludes that population methods lose to single-solution methods on this
problem, but before these two were added every population algorithm behind that
conclusion came from one family (GA, IGA, IGA-Fixed), sharing roulette or rank
selection, one-point crossover and Relocate mutation. A conclusion drawn from
that family alone says "this genetic algorithm does not work", not "population
methods do not work". ABC and HS are structurally different: ABC has no
crossover and passes information between solutions through the onlooker and
scout roles, while HS recombines a memory one decision variable at a time and
never pairs parents. Three families pointing the same way is a far broader
result.

Parameter values
----------------
Both algorithms take the usual defaults from their own literature and, like the
inherited algorithms, are not tuned (the reasoning is in Chapter 6). The
population is 50 throughout, matching GA and IGA, and the initial population
comes from GreedyBestOfSubset(15) as theirs does, so that the comparison holds.
"""

import random
from typing import Optional

from .instance import Instance, Solution
from .constructive import ConstructiveHeuristic, RandomAllocation
from .neighbourhood import NeighbourhoodOperator, Relocate
from . import budget
from .termination import TerminationCriterion, SearchContext
from .metaheuristics import Metaheuristic, SearchResult, _ConvergenceRecorder


# [NEW] artificial bee colony

class ArtificialBeeColony(Metaheuristic):
    """
        Artificial bee colony.

        [NEW] The framework is Karaboga (2005); for office space allocation see
              Bolaji, Michael and Shola (2017). This implementation is new.

        ABC was designed for continuous optimisation, and its neighbourhood formula
        v_ij = x_ij + phi (x_ij - x_kj) means nothing on integer room ids, between
        which there is no distance. The standard discretisation for combinatorial
        problems is used instead: borrow one entity's room from another randomly
        chosen food source, v_ij = x_kj. That keeps what ABC is about, namely
        information passing between solutions one decision variable at a time rather
        than in blocks as crossover does.

        [NEW] One correction to the implementation. The first version applied an
              extra Relocate after borrowing the variable. That step is not part of
              the standard discrete form and was added by this implementation. Three
              runs on each of three instances showed the mean penalty falling from
              10369.0 / 7595.8 / 7303.2 to 8852.7 / 5912.4 / 6262.0 once it was
              removed, an improvement of 14 to 22 per cent, so it was removed. The
              same measurements showed that cutting the number of food sources from
              50 to 5 made things 11 to 20 per cent worse, so "the budget is spread
              too thin across the population" does not explain the algorithm's
              showing.

        Each iteration runs three phases:

          1. Employed bees: generate a neighbour of every food source and keep the
             better of the two. A source that does not improve has its trial counter
             incremented.
          2. Onlooker bees: choose sources by roulette on fitness, generate a
             neighbour and again keep the better. Good sources are chosen more
             often, which concentrates the search on them.
          3. Scout bees: a source that has not improved for limit iterations is
             abandoned and generated afresh. This is ABC's only source of diversity.

        Parameters:
          colony_size:  number of food sources (default 50, as GA and IGA)
          limit:        iterations without improvement before a source is abandoned
                        (default 50)
          constructive: heuristic that builds the initial sources (the same one GA
                        and IGA use, so the comparison holds)
          scout:        how an abandoned source is regenerated. Karaboga's scouts
                        produce uniformly random solutions, so the default is
                        RandomAllocation rather than a constructive heuristic. This
                        is not only a matter of faithfulness: a greedy construction
                        on nott costs 2,371 evaluations, so greedy scouting would
                        consume most of the budget and leave the main loop barely
                        running.
          operator:     no longer used. Before the correction the implementation
                        applied a relocate after copying the partner's value, which
                        is not the mechanism Karaboga describes (see Section 5.6.1).
                        The parameter is kept so as not to break the call signature;
                        _neighbour does not refer to it.
        """

    def __init__(
        self,
        colony_size: int = 50,
        limit: int = 50,
        constructive: Optional[ConstructiveHeuristic] = None,
        operator: Optional[NeighbourhoodOperator] = None,
        scout: Optional[ConstructiveHeuristic] = None,
    ):
        if colony_size < 2:
            raise ValueError("colony_size must be >= 2")
        self.colony_size = colony_size
        self.limit = limit
        self.constructive = constructive or RandomAllocation()
        # kept but unused, as described under operator above; _neighbour only copies
        # from the partner
        self.operator = operator or Relocate("random")
        self.scout = scout or RandomAllocation()

    # neighbour: borrow one entity's room from another food source
    def _neighbour(self, source: Solution, partner: Solution) -> Solution:
        inst = source.instance
        alloc = list(source.allocation)
        j = random.randrange(inst.num_entities)      # pick a decision variable
        alloc[j] = partner.allocation[j]             # v_ij = x_kj
        return Solution(alloc, inst)

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        inst = initial_solution.instance

        # 1. initialise the food sources. As with GA and IGA these are built
        #    independently by the constructive heuristic, and the cost counts against
        #    the budget.
        sources = [self.constructive.construct(inst) for _ in range(self.colony_size)]
        fits = [s.fitness().total for s in sources]
        trials = [0] * self.colony_size

        best_idx = fits.index(min(fits))
        best = Solution(list(sources[best_idx].allocation), inst)
        best_fit = best.fitness()
        initial_best = Solution(list(best.allocation), inst)

        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")
        if best_fit.is_feasible:
            best_feasible = Solution(list(best.allocation), inst)
            best_feasible_penalty = best_fit.total

        ctx = SearchContext()
        ctx.start_timer()
        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fit.total,
            force=True,
        )

        def consider(i: int, cand: Solution) -> None:
            """Keep the better of the two; if the source did not improve, add one to its trial count."""
            nonlocal best, best_fit, best_feasible, best_feasible_penalty
            cf = cand.fitness()

            # [NEW] a feasible solution has to be recorded outside the acceptance test. A
            #       candidate can be feasible and better than the best feasible solution so
            #       far and still be rejected, because its total penalty is above that of
            #       its own food source, which may be infeasible but cheaper overall. Inside
            #       the acceptance branch such a solution would be lost and the count of
            #       feasible solutions understated. lns.py records it outside for the same
            #       reason.
            if cf.is_feasible and cf.total < best_feasible_penalty:
                best_feasible = Solution(list(cand.allocation), inst)
                best_feasible_penalty = cf.total

            if cf.total < fits[i]:
                sources[i] = cand
                fits[i] = cf.total
                trials[i] = 0
                if cf.total < best_fit.total:
                    best = Solution(list(cand.allocation), inst)
                    best_fit = cf
            else:
                trials[i] += 1

        n = self.colony_size
        while not termination.should_stop(ctx):
            # 1. employed bees
            for i in range(n):
                k = random.randrange(n)
                while k == i and n > 1:
                    k = random.randrange(n)
                consider(i, self._neighbour(sources[i], sources[k]))

            # 2. onlooker bees: roulette on 1/penalty, so good sources are visited more
            inv = [1.0 / max(f, 1e-10) for f in fits]
            total_inv = sum(inv)
            cumulative = []
            acc = 0.0
            for v in inv:
                acc += v / total_inv
                cumulative.append(acc)
            for _ in range(n):
                r = random.random()
                i = next((idx for idx, c in enumerate(cumulative) if r <= c), n - 1)
                k = random.randrange(n)
                while k == i and n > 1:
                    k = random.randrange(n)
                consider(i, self._neighbour(sources[i], sources[k]))

            # 3. scout bees: abandon a stalled source and build a new one
            for i in range(n):
                if trials[i] > self.limit:
                    sources[i] = self.scout.construct(inst)
                    fits[i] = sources[i].fitness().total
                    trials[i] = 0

            ctx.update(best_fit.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fit.total
            )

        final_best = best_feasible if best_feasible is not None else best
        final_fit = final_best.fitness()
        recorder.record(final_fit.total, force=True)
        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_best,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_fit,
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )


# [NEW] harmony search

class HarmonySearch(Metaheuristic):
    """
        Harmony search.

        [NEW] The framework is Geem, Kim and Loganathan (2001); for office space
              allocation see Awadallah et al. (2012). This implementation is new.

        The metaphor is a band improvising: each musician (here, each entity) either
        plays what they remember, adjusts it slightly, or plays something new. As an
        algorithm:

          for each entity j:
            with probability HMCR take its room from a random harmony in the memory,
              and then with probability PAR adjust the pitch, that is, move it to
              another random room;
            otherwise, with probability 1 - HMCR, give it a random room.

          If the new harmony beats the worst one in the memory, it replaces it.

        The important difference from a genetic algorithm is that harmony search
        draws each decision variable from the whole memory independently, so one new
        harmony can inherit fragments of dozens of others, whereas one-point
        crossover takes one contiguous stretch from each of two parents. It is a
        structurally different form of recombination.

        Parameters (the usual defaults from Geem and others):
          memory_size:      harmony memory size HMS (default 50, as GA and IGA)
          hmcr:             harmony memory considering rate (default 0.99)
          par:              pitch adjustment rate (default 0.05)
          constructive:     heuristic that builds the initial memory

        On the values of HMCR and PAR. The ranges usually quoted are 0.9 to 0.99 for
        HMCR and 0.01 to 0.3 for PAR, but they have to be read together with the
        number of decision variables. The chance that an entity is reassigned at
        random is (1 - HMCR) + HMCR x PAR, and nott has 158 entities, so HMCR = 0.9
        with PAR = 0.3 resets 58 entities (37 per cent) in the average new harmony.
        At that rate the algorithm degenerates into random restart: over 379,079
        iterations on nott the best solution in the memory was never once improved.
        The more conservative HMCR = 0.99 and PAR = 0.05 are used instead, still
        inside the same recommended ranges, which resets 9.4 entities (6 per cent) on
        average. The choice rests on the dimensionality, not on tuning against
        results: the candidate values were not run and compared across the
        instances.
        """

    def __init__(
        self,
        memory_size: int = 50,
        hmcr: float = 0.99,
        par: float = 0.05,
        constructive: Optional[ConstructiveHeuristic] = None,
    ):
        if memory_size < 2:
            raise ValueError("memory_size must be >= 2")
        if not 0.0 <= hmcr <= 1.0 or not 0.0 <= par <= 1.0:
            raise ValueError("hmcr and par must lie in [0, 1]")
        self.memory_size = memory_size
        self.hmcr = hmcr
        self.par = par
        self.constructive = constructive or RandomAllocation()

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        inst = initial_solution.instance
        n_ent = inst.num_entities
        room_ids = [r.id for r in inst.rooms]

        # initialise the memory with the same constructive heuristic as the other
        # population algorithms
        memory = [self.constructive.construct(inst) for _ in range(self.memory_size)]
        fits = [s.fitness().total for s in memory]

        best_idx = fits.index(min(fits))
        best = Solution(list(memory[best_idx].allocation), inst)
        best_fit = best.fitness()
        initial_best = Solution(list(best.allocation), inst)

        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")
        if best_fit.is_feasible:
            best_feasible = Solution(list(best.allocation), inst)
            best_feasible_penalty = best_fit.total

        ctx = SearchContext()
        ctx.start_timer()
        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fit.total,
            force=True,
        )

        while not termination.should_stop(ctx):
            # improvise a new harmony
            alloc = [0] * n_ent
            for j in range(n_ent):
                if random.random() < self.hmcr:
                    alloc[j] = memory[random.randrange(self.memory_size)].allocation[j]
                    if random.random() < self.par:
                        alloc[j] = random.choice(room_ids)   # pitch adjustment
                else:
                    alloc[j] = random.choice(room_ids)
            candidate = Solution(alloc, inst)
            cf = candidate.fitness()

            # [NEW] as in ABC, a feasible solution is recorded outside the acceptance test,
            #       or a feasible candidate that never enters the memory would be missed
            if cf.is_feasible and cf.total < best_feasible_penalty:
                best_feasible = Solution(list(candidate.allocation), inst)
                best_feasible_penalty = cf.total

            # replace the worst harmony in the memory if this one beats it
            worst_idx = fits.index(max(fits))
            if cf.total < fits[worst_idx]:
                memory[worst_idx] = candidate
                fits[worst_idx] = cf.total
                if cf.total < best_fit.total:
                    best = Solution(list(candidate.allocation), inst)
                    best_fit = cf

            ctx.update(best_fit.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fit.total
            )

        final_best = best_feasible if best_feasible is not None else best
        final_fit = final_best.fitness()
        recorder.record(final_fit.total, force=True)
        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_best,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_fit,
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )
