"""
osa/lns.py: large neighbourhood search.

The two algorithms added on the supervisor's suggestion: LNS and its adaptive
form, ALNS.

Why these two. Under a common evaluation budget the single-solution algorithms
(IIA, SA) clearly beat the population ones (GA, IGA), and the two kinds of
operator behave differently:
  - Relocate and Swap change one or two entities at a time. The change is small,
    it leaves the structure of the solution intact, and it works well.
  - GA's one-point crossover changes n/2 entities on average. The change is
    large but blind, and it tears apart whatever constraint structure the parent
    had.
LNS sits between the two: a large change, but one that is repaired. It destroys
part of the solution and then rebuilds that part with a heuristic, so it can
leave a local optimum without wrecking feasibility the way crossover does.

[NEW]  This module is new. Neither source work has LNS. The framework is Shaw
       (1998) and the adaptive weights are Ropke and Pisinger (2006).

In one line:
    solution -> destroy k entities -> repair them -> accept if better, else
    usually revert. The adaptive version also records how each operator did and
    picks the successful ones more often.
"""

import math
import random
from abc import ABC, abstractmethod
from typing import Optional

from . import budget
from .instance import Instance, Solution
from .fitness import FitnessCalculator
from .termination import TerminationCriterion, SearchContext
from .metaheuristics import Metaheuristic, SearchResult, _ConvergenceRecorder


# destroy operators: take a group of entities out of the solution

class DestroyOperator(ABC):
    """
        The destroy interface.

        Given a solution and a count k, return the ids of the entities to remove.
        Those entities are marked UNALLOCATED for the repair operator to place
        again.
        """

    name: str = "destroy"

    @abstractmethod
    def select(self, solution: Solution, k: int) -> list[int]:
        """Choose k entities to remove and return their ids."""
        ...


class RandomRemoval(DestroyOperator):
    """
        Random removal: k entities chosen uniformly at random.

        [NEW] The basic random removal of Shaw (1998). It diversifies and nothing
        else, with no preference of any kind.
        """

    name = "random"

    def select(self, solution: Solution, k: int) -> list[int]:
        n = solution.instance.num_entities
        return random.sample(range(n), min(k, n))


class WorstRemoval(DestroyOperator):
    """
        Worst removal: take out the entities currently costing the most penalty.

        [NEW] The worst removal of Ropke and Pisinger (2006). An entity's cost is
        how far the total penalty falls when it is taken out; the further it falls,
        the worse its current position. Removing the same entities every time would
        make the search rigid, so the entities are ranked and then drawn with a
        roulette-like rule rather than simply taking the top k.
        """

    name = "worst"

    def __init__(self, determinism: float = 3.0):
        # larger determinism biases the draw further towards the worst; 1 is uniform
        self.determinism = determinism

    def select(self, solution: Solution, k: int) -> list[int]:
        inst = solution.instance
        alloc = solution.allocation

        # what each entity costs: how far the penalty falls when it is removed
        contributions: list[tuple[float, int]] = []
        base = solution.fitness().total
        for eid in range(inst.num_entities):
            if alloc[eid] == Solution.UNALLOCATED:
                continue
            temp = list(alloc)
            temp[eid] = Solution.UNALLOCATED
            drop = base - Solution(temp, inst).fitness().total
            contributions.append((drop, eid))

        # worst first
        contributions.sort(reverse=True)

        chosen: list[int] = []
        pool = contributions[:]
        while pool and len(chosen) < k:
            # the rule from Ropke and Pisinger: raise a uniform [0,1) draw to the power of
            # determinism and map it onto the ranking. The power biases the draw towards
            # the front of the list, that is, the worst, while keeping it random.
            y = random.random() ** self.determinism
            idx = int(y * len(pool))
            chosen.append(pool.pop(idx)[1])
        return chosen


class RoomRemoval(DestroyOperator):
    """
        Room removal: pick rooms at random and empty them until k entities have been
        removed.

        [NEW] Shaw's (1998) related removal: remove a group of related elements, so
        that the repair has the chance to recombine them into something better. In
        OSA the occupants of one room are related by construction, since they share
        its capacity, and several of the constraints (NOTSHARING, SAMEROOM,
        CAPACITY) are defined over rooms.
        """

    name = "room"

    def select(self, solution: Solution, k: int) -> list[int]:
        inst = solution.instance
        alloc = solution.allocation

        # room to the entities in it
        by_room: dict[int, list[int]] = {}
        for eid, rid in enumerate(alloc):
            if rid != Solution.UNALLOCATED:
                by_room.setdefault(rid, []).append(eid)

        room_ids = list(by_room)
        random.shuffle(room_ids)

        chosen: list[int] = []
        for rid in room_ids:
            if len(chosen) >= k:
                break
            chosen.extend(by_room[rid])
        return chosen[:max(k, 1)]


class ConstraintRemoval(DestroyOperator):
    """
        Violation removal: take out the entities involved in violated constraints.

        [NEW] An operator written for OSA rather than one from the LNS literature.
        The motivation is this project's own results: what the population algorithms
        fail at is feasibility (GA was feasible in 3 of 70 runs). Since feasibility
        is the bottleneck, the destroy operator is aimed at the entities causing
        infeasibility. Any shortfall is made up at random.
        """

    name = "constraint"

    def select(self, solution: Solution, k: int) -> list[int]:
        inst = solution.instance
        alloc = solution.allocation

        guilty: set[int] = set()
        # hard violations first, then soft
        for hard_first in (True, False):
            for c in inst.constraints:
                if c.is_hard != hard_first:
                    continue
                if _violates(c, alloc, inst):
                    if 0 <= c.subject < inst.num_entities:
                        guilty.add(c.subject)
                    if c.type in (4, 5, 7, 8, 9) and 0 <= c.target < inst.num_entities:
                        guilty.add(c.target)
            if len(guilty) >= k:
                break

        chosen = list(guilty)
        random.shuffle(chosen)
        chosen = chosen[:k]

        # make up the shortfall at random
        if len(chosen) < k:
            rest = [e for e in range(inst.num_entities) if e not in set(chosen)]
            random.shuffle(rest)
            chosen.extend(rest[:k - len(chosen)])
        return chosen


def _violates(c, alloc: list[int], inst: Instance) -> bool:
    """[NEW] Is this constraint violated under the current allocation? Uses the test in fitness.py."""
    from .fitness import _check_single_constraint
    return _check_single_constraint(c, alloc, inst)


# repair operators: put the removed entities back

def _insertion_cost(alloc: list[int], eid: int, rid: int, inst: Instance,
                    room_used: dict[int, float]) -> float:
    """
        [NEW] The cost of putting unallocated entity eid into room rid.

        Why this function exists. A repair operator tries many candidate rooms for
        each entity it has to place. Evaluating each candidate with
        Solution.fitness() would mean thousands of full evaluations per repair, and
        under a 500,000 evaluation budget LNS would manage a dozen iterations, which
        is no run at all.

        Only what changes is computed:
          - space: only rid's occupancy changes, so no other room is touched
          - constraints: only those involving eid can change state, so every other
            constraint contributes zero

        It differs from the delta_* functions in fitness.py in that those assume the
        entity is already in some room, whereas here it is unallocated (-2).

        Each call counts as one evaluation. The arithmetic is incremental, but what
        is being evaluated is a candidate solution, and leaving it out of the budget
        would give LNS an advantage over the other algorithms.
        """
    budget.count_evaluation()

    from .fitness import _check_single_constraint

    space = inst.get_entity_space(eid)
    cap = inst.get_room(rid).capacity
    used = room_used.get(rid, 0.0)

    before = max(2.0 * (used - cap), cap - used)
    after = max(2.0 * (used + space - cap), cap - used - space)
    delta = after - before

    # only the constraints whose state can change:
    #   - those involving eid itself
    #   - the CAPACITY constraint whose subject is rid
    #   - [FIX] the NOTSHARING constraints of the room's existing occupants.
    #     Inserting a new occupant means an entity that had the room to itself
    #     no longer does, so that constraint changes state. It was missed before
    #     the fix; see Sections 5.5.3 and 7.3.4.
    temp = alloc[eid]
    for c in inst.constraints:
        relevant = (c.subject == eid or c.target == eid
                    or (c.type == 3 and c.subject == rid)
                    or (c.type == 6 and alloc[c.subject] == rid))
        if not relevant:
            continue
        alloc[eid] = Solution.UNALLOCATED
        was = _check_single_constraint(c, alloc, inst)
        alloc[eid] = rid
        now = _check_single_constraint(c, alloc, inst)
        if was and not now:
            delta -= c.penalty
        elif now and not was:
            delta += c.penalty
    alloc[eid] = temp
    return delta


def _room_usage(alloc: list[int], inst: Instance) -> dict[int, float]:
    """[NEW] Current occupancy of each room, shared by the insertion cost calls."""
    usage = {r.id: 0.0 for r in inst.rooms}
    for eid, rid in enumerate(alloc):
        if rid != Solution.UNALLOCATED:
            usage[rid] += inst.get_entity_space(eid)
    return usage


class RepairOperator(ABC):
    """
        The repair interface.

        Given a solution with holes in it (some entities UNALLOCATED) and the list
        of those holes, fill them all and return the complete solution.
        """

    name: str = "repair"

    @abstractmethod
    def repair(self, solution: Solution, removed: list[int]) -> Solution:
        ...


class GreedyRepair(RepairOperator):
    """
        Greedy repair: place each entity in turn in its cheapest candidate room.

        [NEW] The most direct repair there is.

        The candidates are a random subset (15 rooms by default) rather than every
        room, for two reasons. First, it matches Saxena's GreedyBestOfSubset
        constructive heuristic already in this framework. Second, trying all 131
        rooms would make one repair cost thousands of evaluations, leaving LNS a
        dozen iterations under the common budget and no chance to show what the
        algorithm can do.

        Its weakness is short-sightedness: the entities placed first take the good
        rooms and the rest make do. RegretRepair exists to soften that.
        """

    name = "greedy"

    def __init__(self, candidate_rooms: int = 15):
        self.candidate_rooms = candidate_rooms

    def repair(self, solution: Solution, removed: list[int]) -> Solution:
        inst = solution.instance
        alloc = list(solution.allocation)
        room_ids = [r.id for r in inst.rooms]
        usage = _room_usage(alloc, inst)

        for eid in removed:
            subset = random.sample(room_ids, min(self.candidate_rooms, len(room_ids)))
            best_room, best_cost = subset[0], float("inf")
            for rid in subset:
                cost = _insertion_cost(alloc, eid, rid, inst, usage)
                if cost < best_cost:
                    best_cost, best_room = cost, rid
            alloc[eid] = best_room
            usage[best_room] = usage.get(best_room, 0.0) + inst.get_entity_space(eid)

        return Solution(alloc, inst)


class RegretRepair(RepairOperator):
    """
        Regret repair: place first the entity that stands to lose the most by
        waiting.

        [NEW] The regret-k insertion of Ropke and Pisinger (2006).

        For each entity still to be placed, take the difference between its best and
        second-best room. That difference is its regret. A large regret means the
        entity is fussy about rooms and will suffer badly if its best room is taken,
        so it should go first. An entity with a small regret can go anywhere and can
        wait.

        One implementation trade-off. The full version recomputes the whole cost
        table after every insertion, which is O(k^2 m) and too expensive. Here only
        the column of the room whose occupancy just changed is recomputed and the
        rest is carried over. This is the standard incremental form; it brings the
        cost down to O(km + k^2) at the price of a slightly stale table, and it is
        stated as such in the dissertation.
        """

    name = "regret"

    def __init__(self, candidate_rooms: int = 15):
        self.candidate_rooms = candidate_rooms

    def repair(self, solution: Solution, removed: list[int]) -> Solution:
        inst = solution.instance
        alloc = list(solution.allocation)
        room_ids = [r.id for r in inst.rooms]
        usage = _room_usage(alloc, inst)

        pending = list(removed)
        if not pending:
            return Solution(alloc, inst)

        # fix a candidate subset per entity and build the initial cost table
        subsets = {eid: random.sample(room_ids,
                                      min(self.candidate_rooms, len(room_ids)))
                   for eid in pending}
        costs = {eid: {rid: _insertion_cost(alloc, eid, rid, inst, usage)
                       for rid in subsets[eid]}
                 for eid in pending}

        while pending:
            best_entity, best_room, best_regret = pending[0], None, -float("inf")

            for eid in pending:
                ordered = sorted(costs[eid].items(), key=lambda kv: kv[1])
                cheapest_room, cheapest = ordered[0]
                regret = (ordered[1][1] - cheapest) if len(ordered) > 1 else 0.0
                if regret > best_regret:
                    best_regret = regret
                    best_entity = eid
                    best_room = cheapest_room

            alloc[best_entity] = best_room
            usage[best_room] = usage.get(best_room, 0.0) + \
                inst.get_entity_space(best_entity)
            pending.remove(best_entity)
            costs.pop(best_entity, None)

            # only the affected column needs recomputing: the room just filled
            for eid in pending:
                if best_room in costs[eid]:
                    costs[eid][best_room] = _insertion_cost(
                        alloc, eid, best_room, inst, usage)

        return Solution(alloc, inst)


# LNS, non-adaptive

class LargeNeighbourhoodSearch(Metaheuristic):
    """
        Large neighbourhood search.

        [NEW] The framework is Shaw (1998).

        Each iteration does three things:
          1. destroy: remove k entities, k drawn between min_destroy and max_destroy
          2. repair: put them back with a repair operator
          3. accept: take the new solution if it is better, otherwise take it with a
             simulated-annealing probability. Accepting nothing worse makes LNS
             stall quickly, as Shaw and the later work both note.

        Non-adaptive means the destroy and repair operators are drawn uniformly each
        iteration, with no regard to how they have performed. For the adaptive form
        see AdaptiveLargeNeighbourhoodSearch.

        Parameters:
          destroy_operators: the destroy operators
          repair_operators:  the repair operators
          min_destroy_rate:  smallest fraction of entities removed (default 0.05)
          max_destroy_rate:  largest fraction removed (default 0.20)
          initial_temp:      starting temperature for accepting worse solutions
          cooling_rate:      temperature multiplier per iteration (default 0.9995)
        """

    def __init__(
        self,
        destroy_operators: Optional[list[DestroyOperator]] = None,
        repair_operators: Optional[list[RepairOperator]] = None,
        min_destroy_rate: float = 0.05,
        max_destroy_rate: float = 0.20,
        initial_temp: float = 500.0,
        cooling_rate: float = 0.9995,
    ):
        self.destroy_operators = destroy_operators or [
            RandomRemoval(), WorstRemoval(), RoomRemoval(), ConstraintRemoval()
        ]
        self.repair_operators = repair_operators or [GreedyRepair(), RegretRepair()]
        if not self.destroy_operators or not self.repair_operators:
            raise ValueError("at least one destroy and one repair operator are required")
        if not 0 < min_destroy_rate <= max_destroy_rate <= 1:
            raise ValueError("destroy rates must satisfy 0 < min <= max <= 1")
        self.min_destroy_rate = min_destroy_rate
        self.max_destroy_rate = max_destroy_rate
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate

    # two hooks a subclass can override; this is how the adaptive version works

    def _choose_operators(self) -> tuple[DestroyOperator, RepairOperator]:
        """[NEW] Non-adaptive: uniform choice."""
        return (random.choice(self.destroy_operators),
                random.choice(self.repair_operators))

    def _update_weights(self, destroy, repair, outcome: str) -> None:
        """[NEW] Non-adaptive: nothing to do. The values of outcome are listed in solve()."""
        return

    # main loop

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        inst = initial_solution.instance
        n = inst.num_entities

        current = Solution(list(initial_solution.allocation), inst)
        current_fit = current.fitness()

        best = Solution(list(current.allocation), inst)
        best_fit = current_fit

        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")
        if current_fit.is_feasible:
            best_feasible = Solution(list(current.allocation), inst)
            best_feasible_penalty = current_fit.total

        k_min = max(1, int(self.min_destroy_rate * n))
        k_max = max(k_min, int(self.max_destroy_rate * n))

        temperature = self.initial_temp

        ctx = SearchContext()
        ctx.start_timer()
        ctx.update(current_fit.total)

        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fit.total,
            force=True,
        )

        while not termination.should_stop(ctx):
            destroy, repair = self._choose_operators()

            # 1. destroy
            k = random.randint(k_min, k_max)
            removed = destroy.select(current, k)
            if not removed:
                ctx.update(current_fit.total)
                continue

            partial_alloc = list(current.allocation)
            for eid in removed:
                partial_alloc[eid] = Solution.UNALLOCATED
            partial = Solution(partial_alloc, inst)

            # 2. repair
            candidate = repair.repair(partial, removed)
            cand_fit = candidate.fitness()

            # 3. accept, recording how the iteration went for the adaptive version
            #    The four outcomes are Ropke and Pisinger's (2006):
            #      "new_best"    a new global best
            #      "better"      better than the current solution
            #      "accepted"    worse, but accepted
            #      "rejected"    rejected
            if cand_fit.total < best_fit.total:
                outcome = "new_best"
                current, current_fit = candidate, cand_fit
                best = Solution(list(candidate.allocation), inst)
                best_fit = cand_fit
            elif cand_fit.total < current_fit.total:
                outcome = "better"
                current, current_fit = candidate, cand_fit
            else:
                delta = cand_fit.total - current_fit.total
                if temperature > 1e-9 and random.random() < math.exp(-delta / temperature):
                    outcome = "accepted"
                    current, current_fit = candidate, cand_fit
                else:
                    outcome = "rejected"

            if cand_fit.is_feasible and cand_fit.total < best_feasible_penalty:
                best_feasible = Solution(list(candidate.allocation), inst)
                best_feasible_penalty = cand_fit.total

            self._update_weights(destroy, repair, outcome)

            temperature *= self.cooling_rate
            ctx.update(current_fit.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fit.total
            )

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


# ALNS, adaptive

class AdaptiveLargeNeighbourhoodSearch(LargeNeighbourhoodSearch):
    """
        Adaptive large neighbourhood search.

        [NEW] The adaptive weights are Ropke and Pisinger (2006).

        The only difference from the non-adaptive version is that operators are
        drawn by weight rather than uniformly, and the weights follow how the
        operators have performed. The algorithm works out for itself which operator
        to use.

        Three parts:

          1. Scoring. At the end of each iteration the destroy and repair operators
             it used are given points:
               new global best    +sigma1 (default 33)
               better than current +sigma2 (default 9)
               worse but accepted  +sigma3 (default 13)
               rejected            +0
             Note that sigma3 > sigma2. That is the original design, and the
             intention is to reward operators that produce useful worse solutions,
             because those provide diversity.

          2. Segments. Weights are held fixed for segment_length iterations and only
             the scores accumulate, so an update rests on a stretch of evidence
             rather than a single result.

          3. Update. At the end of a segment:
               new weight = (1 - r) * old weight + r * (score / times chosen)
             r is the reaction factor (default 0.1) and sets how fast weights move.
             A large r reacts quickly to recent performance but oscillates; a small
             one is steady but slow to adapt.

        This is worth comparing with Zhang's "adaptive" fitness in the dissertation:
        what Zhang describes is an empty shell in his code (Section 5.4.1), whereas
        this mechanism actually runs, and the weight trajectories can be plotted.
        """

    def __init__(
        self,
        destroy_operators: Optional[list[DestroyOperator]] = None,
        repair_operators: Optional[list[RepairOperator]] = None,
        min_destroy_rate: float = 0.05,
        max_destroy_rate: float = 0.20,
        initial_temp: float = 500.0,
        cooling_rate: float = 0.9995,
        sigma1: float = 33.0,
        sigma2: float = 9.0,
        sigma3: float = 13.0,
        reaction_factor: float = 0.1,
        segment_length: int = 100,
    ):
        super().__init__(destroy_operators, repair_operators,
                         min_destroy_rate, max_destroy_rate,
                         initial_temp, cooling_rate)
        self.sigma = {"new_best": sigma1, "better": sigma2,
                      "accepted": sigma3, "rejected": 0.0}
        self.reaction_factor = reaction_factor
        self.segment_length = segment_length

        # all weights start at 1.0, so no operator is favoured to begin with
        self._d_weight = [1.0] * len(self.destroy_operators)
        self._r_weight = [1.0] * len(self.repair_operators)
        self._d_score = [0.0] * len(self.destroy_operators)
        self._r_score = [0.0] * len(self.repair_operators)
        self._d_count = [0] * len(self.destroy_operators)
        self._r_count = [0] * len(self.repair_operators)
        self._since_update = 0

        # weight history for the plots: [(iteration, [destroy weights], [repair weights])]
        self.weight_history: list[tuple[int, list[float], list[float]]] = []
        self._iteration = 0

    @staticmethod
    def _roulette(weights: list[float]) -> int:
        """Roulette-wheel draw over the weights; returns the chosen index."""
        total = sum(weights)
        if total <= 0:
            return random.randrange(len(weights))
        r = random.random() * total
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                return i
        return len(weights) - 1

    def _choose_operators(self) -> tuple[DestroyOperator, RepairOperator]:
        """[NEW] Adaptive: draw the operator by weight."""
        self._d_idx = self._roulette(self._d_weight)
        self._r_idx = self._roulette(self._r_weight)
        self._d_count[self._d_idx] += 1
        self._r_count[self._r_idx] += 1
        return (self.destroy_operators[self._d_idx],
                self.repair_operators[self._r_idx])

    def _update_weights(self, destroy, repair, outcome: str) -> None:
        """[NEW] Accumulate scores; at the end of each segment update the weights and reset."""
        score = self.sigma.get(outcome, 0.0)
        self._d_score[self._d_idx] += score
        self._r_score[self._r_idx] += score

        self._since_update += 1
        self._iteration += 1
        if self._since_update < self.segment_length:
            return

        r = self.reaction_factor
        for i in range(len(self._d_weight)):
            if self._d_count[i] > 0:
                avg = self._d_score[i] / self._d_count[i]
                self._d_weight[i] = (1 - r) * self._d_weight[i] + r * avg
                self._d_weight[i] = max(self._d_weight[i], 0.01)  # keep weights off zero
        for i in range(len(self._r_weight)):
            if self._r_count[i] > 0:
                avg = self._r_score[i] / self._r_count[i]
                self._r_weight[i] = (1 - r) * self._r_weight[i] + r * avg
                self._r_weight[i] = max(self._r_weight[i], 0.01)

        self.weight_history.append(
            (self._iteration, list(self._d_weight), list(self._r_weight)))

        self._d_score = [0.0] * len(self.destroy_operators)
        self._r_score = [0.0] * len(self.repair_operators)
        self._d_count = [0] * len(self.destroy_operators)
        self._r_count = [0] * len(self.repair_operators)
        self._since_update = 0
