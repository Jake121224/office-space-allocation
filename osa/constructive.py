"""
osa/constructive.py: the constructive heuristics.

Five heuristics, all behind one interface:
    construct(instance) -> Solution

Each is a class deriving from ConstructiveHeuristic, so changing how a run is
initialised means passing a different object rather than editing a copy of the
file.

[ZHANG]   The strategy pattern follows Initialize.java, one interface with
          several implementations, but with dependency injection instead of
          Zhang's string switch.
[SAXENA]  The greedy logic of every heuristic is Saxena's, unchanged.
[NEW]     The common interface and the class structure.

The five, simplest first:
  1. RandomAllocation            random entity into a random room
  2. GreedyBestOfSubset          random entity, best of N random rooms
  3. WeightedBestOfSubset        largest entity first, best of N random rooms
  4. ExhaustiveBestAll           the best (entity, room) pair over all of them
  5. ConstraintFirstBestOfSubset NOTSHARING entities first, then as (2)
"""

import random
import numpy as np
from collections import Counter
from abc import ABC, abstractmethod
from typing import Optional

from . import budget
from .instance import Instance, Solution, Entity, Room


# [SAXENA] the penalty used during construction.
# This is not the same as FitnessCalculator in fitness.py. During construction
# the allocation is incomplete, with many entities still at -2, so the penalty
# function has to cope with partial solutions.

def _singleton_rooms(allocation) -> set:
    """
        The rooms with at most one occupant, which NOTSHARING needs.

        [SAXENA] Equivalent to np.unique(allocation, return_counts=True) filtered on
                counts == 1, including counting the unallocated placeholder -2 as a
                room, as the original does.
        [NEW]   collections.Counter instead: pure Python, avoiding the array
                conversion and sort. On a list of 150 it is an order of magnitude
                faster than np.unique.
        """
    counts = Counter(allocation)
    return {room for room, n in counts.items() if n == 1}


class _PartialEvaluator:
    """
        The penalty evaluator used inside the constructive heuristics.

        [SAXENA] The formulae are from AllocateRnd_Rnd.py, AllocateBestAll.py and
                the rest. They work from current_room_size, the space left in each
                room, rather than recomputing, and they treat unallocated entities
                (-2) specially.

        Note that Saxena sorts constraints_df by ['type', 'id'] before construction.
        The order matters, because ADJACENCY, NEARBY and AWAYFROM break out of the
        loop as soon as they meet an unallocated entity, so the penalty of a partial
        solution depends on it. The same sort is applied here.
        """

    # [SAXENA] cache of the sorted constraints, keyed by id(instance)
    _sorted_constraints_cache: dict = {}

    @staticmethod
    def _get_sorted_constraints(instance: Instance) -> list:
        """
                The constraints sorted by (type, id), cached so that each Instance is
                sorted once.

                [SAXENA] From Input.py: sort_values(by=['type', 'id']).
                """
        key = id(instance)
        if key not in _PartialEvaluator._sorted_constraints_cache:
            _PartialEvaluator._sorted_constraints_cache[key] = sorted(
                instance.constraints, key=lambda c: (c.type, c.id)
            )
        return _PartialEvaluator._sorted_constraints_cache[key]

    @staticmethod
    def space_misuse(
        current_room_size: list[float],
    ) -> float:
        """
                Space misuse computed from the space left in each room.

                [SAXENA] From calc_penalty_spacemisuse in AllocateRnd_Rnd.py, lines
                        6-17. current_room_size[i] is capacity minus used: positive is
                        wasted space, negative is overuse. Waste costs its own amount,
                        overuse costs twice.
                """
        total = 0.0
        for remaining in current_room_size:
            if remaining >= 0:
                total += remaining           # waste: 1x
            else:
                total += (-2.0 * remaining)  # overuse: 2x
        return total

    @staticmethod
    def constraint_violation(
        allocation: list[int],
        current_room_size: list[float],
        instance: Instance,
    ) -> float:
        """
                Constraint violation during construction.

                [SAXENA] From calc_penalty_cstrviol in AllocateRnd_Rnd.py, lines 19-80.
                        Two things differ from the metaheuristic version:
                        1. hard and soft are added into one figure, as in the original
                        2. unallocated entities (-2) are handled specially:
                           ADJACENCY, NEARBY and AWAYFROM count as violated when they
                           involve one, and the original breaks out of the loop at that
                           point rather than checking the remaining constraints

                Returns the total, soft and hard together.
                """
        UNALLOCATED = Solution.UNALLOCATED
        total = 0.0

        # [SAXENA] the sorted list, matching sort_values(by=['type','id'])
        sorted_constraints = _PartialEvaluator._get_sorted_constraints(instance)

        # [NEW] NOTSHARING (type 6) needs the rooms with a single occupant. The
        #       allocation does not change during this loop, so it is computed once.
        #       It used to sit inside the loop and be recomputed for every type 6
        #       constraint; nott has about a hundred of them, so the same count was
        #       being done a hundred times, which measured at 75 per cent of the
        #       construction time. The result is the same either way.
        singletons = None

        for c in sorted_constraints:
            # [SAXENA] the original tests hardness == 0 or 1, that is, every constraint
            violated = False

            # type 0: ALLOCATION
            if c.type == 0:
                if allocation[c.subject] != c.target:
                    violated = True

            # type 1: NONALLOCATION
            elif c.type == 1:
                if allocation[c.subject] == c.target:
                    violated = True

            # type 2: ONE_OF, not used
            elif c.type == 2:
                pass

            # type 3: CAPACITY
            # subject is a room id; over capacity when the space left is negative
            elif c.type == 3:
                if current_room_size[c.subject] < 0:
                    violated = True

            # type 4: SAMEROOM
            elif c.type == 4:
                if allocation[c.subject] != allocation[c.target]:
                    violated = True

            # type 5: NOTSAMEROOM
            elif c.type == 5:
                if allocation[c.subject] == allocation[c.target]:
                    violated = True

            # type 6: NOTSHARING
            elif c.type == 6:
                if singletons is None:   # [NEW] computed lazily, once per call
                    singletons = _singleton_rooms(allocation)
                if allocation[c.subject] not in singletons:
                    violated = True

            # type 7: ADJACENCY
            # [SAXENA] an unallocated target (-2) counts as violated, then break
            elif c.type == 7:
                if allocation[c.target] == UNALLOCATED:
                    total += c.penalty
                    break  # [SAXENA] the original leaves the constraint loop here
                elif (allocation[c.subject] not in
                      instance.get_room(allocation[c.target]).adjacent_rooms):
                    violated = True

            # type 8: NEARBY
            # [SAXENA] either entity unallocated (-2) counts as violated, then break
            elif c.type == 8:
                if (allocation[c.subject] == UNALLOCATED or
                    allocation[c.target] == UNALLOCATED):
                    total += c.penalty
                    break  # [SAXENA] the original leaves the constraint loop here
                elif (instance.get_room(allocation[c.subject]).floor !=
                      instance.get_room(allocation[c.target]).floor):
                    violated = True

            # type 9: AWAYFROM
            # [SAXENA] either entity unallocated (-2) counts as violated, then break
            elif c.type == 9:
                if (allocation[c.subject] == UNALLOCATED or
                    allocation[c.target] == UNALLOCATED):
                    total += c.penalty
                    break  # [SAXENA] the original leaves the constraint loop here
                elif (instance.get_room(allocation[c.subject]).floor ==
                      instance.get_room(allocation[c.target]).floor):
                    violated = True

            if violated:
                total += c.penalty

        return total

    @staticmethod
    def total_penalty(
        allocation: list[int],
        current_room_size: list[float],
        instance: Instance,
    ) -> float:
        """
                Total penalty: space misuse plus constraint violation.

                [SAXENA] As combined in the Allocate*.py scripts:
                        penalty = penalty_spacemisuse + penalty_cstrviol
                """
        # [NEW] candidate evaluations during construction count against the budget as
        #       well. GA and IGA build fifty initial solutions this way, and leaving
        #       that out would be unfair to IIA and SA.
        budget.count_evaluation()

        space = _PartialEvaluator.space_misuse(current_room_size)
        cstr = _PartialEvaluator.constraint_violation(
            allocation, current_room_size, instance
        )
        return space + cstr


# [ZHANG] the strategy pattern, one interface
# [NEW] with a Python ABC

class ConstructiveHeuristic(ABC):
    """
        Abstract constructive heuristic.

        [ZHANG] After Initialize.java, where every initialisation method is called
                the same way. Python uses dependency injection where Java used a
                string switch.

        A subclass implements construct(instance) -> Solution and nothing else.
        """

    @abstractmethod
    def construct(self, instance: Instance) -> Solution:
        """
                Build a complete initial solution, with every entity placed.

                Parameters:
                  instance: the problem
                Returns:
                  a Solution in which every entity has a room
                """
        ...


# 1. RandomAllocation
# [SAXENA] from allocate_rnd_rnd in AllocateRnd_Rnd.py, lines 129-157

class RandomAllocation(ConstructiveHeuristic):
    """
        The plainest construction: repeatedly take a random unplaced entity and put
        it in a random room.

        [SAXENA] The logic is AllocateRnd_Rnd.py.
        It is very fast and the solutions are poor, which makes it useful mainly as
        a baseline.
        """

    def construct(self, instance: Instance) -> Solution:
        """[SAXENA] AllocateRnd_Rnd.py allocate_rnd_rnd()"""
        allocation = [Solution.UNALLOCATED] * instance.num_entities
        unallocated = list(range(instance.num_entities))
        room_ids = [r.id for r in instance.rooms]

        # [SAXENA] current_room_size: space left in each room, starting at capacity and
        # reduced by each entity placed
        current_room_size = [r.capacity for r in instance.rooms]

        while unallocated:
            # a random entity and a random room
            entity = random.choice(unallocated)
            room = random.choice(room_ids)

            # place it
            allocation[entity] = room
            current_room_size[room] -= instance.get_entity_space(entity)
            unallocated.remove(entity)

        return Solution(allocation, instance)


# 2. GreedyBestOfSubset
# [SAXENA] from allocate_rnd_bestrnd in AllocateRnd_BestRnd.py, lines 125-170

class GreedyBestOfSubset(ConstructiveHeuristic):
    """
        Take a random entity, try N random candidate rooms and keep the one with
        the lowest penalty.

        [SAXENA] The logic is AllocateRnd_BestRnd.py.
        Clearly better than random placement, because each entity is at least tried
        in a few rooms. Only a subset is examined (15 by default) rather than every
        room, so it is much faster than ExhaustiveBestAll and slightly worse.

        subset_size: how many rooms to try; Saxena's default is 15.
        """

    def __init__(self, subset_size: int = 15):
        self.subset_size = subset_size  # [SAXENA] from random.sample(..., 15)

    def construct(self, instance: Instance) -> Solution:
        """[SAXENA] AllocateRnd_BestRnd.py allocate_rnd_bestrnd()"""
        allocation = [Solution.UNALLOCATED] * instance.num_entities
        unallocated = list(range(instance.num_entities))
        room_ids = [r.id for r in instance.rooms]
        current_room_size = [r.capacity for r in instance.rooms]

        while unallocated:
            entity = random.choice(unallocated)

            # [SAXENA] draw the random subset
            subset = random.sample(
                room_ids,
                min(self.subset_size, len(room_ids))
            )

            # [SAXENA] best room in the subset
            best_cost = float("inf")
            best_room = -1
            for room in subset:
                # try the entity in this room
                allocation[entity] = room
                size_copy = current_room_size.copy()
                size_copy[room] -= instance.get_entity_space(entity)

                cost = _PartialEvaluator.total_penalty(
                    allocation, size_copy, instance
                )
                if cost < best_cost:
                    best_cost = cost
                    best_room = room

            # place it
            allocation[entity] = best_room
            current_room_size[best_room] -= instance.get_entity_space(entity)
            unallocated.remove(entity)

        return Solution(allocation, instance)


# 3. WeightedBestOfSubset
# [SAXENA] from allocate_wgt_bestrnd in AllocateWgt_BestRnd.py, lines 126-176

class WeightedBestOfSubset(ConstructiveHeuristic):
    """
        Sort the entities largest first, then place each in the best of N random
        candidate rooms.

        [SAXENA] The logic is AllocateWgt_BestRnd.py.
        The idea is that large entities are the hard ones to place, since they
        overfill rooms, so they should be dealt with while there is still room to
        choose from. The small ones then fill the gaps, and the total penalty is
        usually below GreedyBestOfSubset's.
        """

    def __init__(self, subset_size: int = 15):
        self.subset_size = subset_size

    def construct(self, instance: Instance) -> Solution:
        """[SAXENA] AllocateWgt_BestRnd.py allocate_wgt_bestrnd()"""
        allocation = [Solution.UNALLOCATED] * instance.num_entities
        room_ids = [r.id for r in instance.rooms]
        current_room_size = [r.capacity for r in instance.rooms]

        # [SAXENA] entities sorted by space, largest first
        sorted_entities = sorted(
            range(instance.num_entities),
            key=lambda eid: instance.get_entity_space(eid),
            reverse=True,
        )

        for entity in sorted_entities:
            # [SAXENA] draw the random subset
            subset = random.sample(
                room_ids,
                min(self.subset_size, len(room_ids))
            )

            best_cost = float("inf")
            best_room = -1
            for room in subset:
                allocation[entity] = room
                size_copy = current_room_size.copy()
                size_copy[room] -= instance.get_entity_space(entity)

                cost = _PartialEvaluator.total_penalty(
                    allocation, size_copy, instance
                )
                if cost < best_cost:
                    best_cost = cost
                    best_room = room

            allocation[entity] = best_room
            current_room_size[best_room] -= instance.get_entity_space(entity)

        return Solution(allocation, instance)


# 4. ExhaustiveBestAll
# [SAXENA] from allocate_bestall in AllocateBestAll.py, lines 127-192

class ExhaustiveBestAll(ConstructiveHeuristic):
    """
        Each round, try every (unplaced entity, room) pair and take the pair with
        the lowest penalty.

        [SAXENA] The logic is AllocateBestAll.py.
        It gives the best solutions of the five, being the greedy optimum, and it is
        also the slowest, at n_entities x n_rooms trials per round. Fine on the
        small instances, slow on the large ones.
        """

    def construct(self, instance: Instance) -> Solution:
        """[SAXENA] AllocateBestAll.py allocate_bestall()"""
        allocation = [Solution.UNALLOCATED] * instance.num_entities
        unallocated = list(range(instance.num_entities))
        room_ids = [r.id for r in instance.rooms]
        current_room_size = [r.capacity for r in instance.rooms]

        while unallocated:
            best_cost = float("inf")
            best_entity = -1
            best_room = -1

            # [SAXENA] every unplaced entity against every room
            for entity in unallocated:
                if allocation[entity] != Solution.UNALLOCATED:
                    continue  # defensive

                for room in room_ids:
                    # try the pair
                    allocation[entity] = room
                    size_copy = current_room_size.copy()
                    size_copy[room] -= instance.get_entity_space(entity)

                    cost = _PartialEvaluator.total_penalty(
                        allocation, size_copy, instance
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_room = room
                        best_entity = entity

                # [SAXENA] undo, so the next room can be tried
                allocation[entity] = Solution.UNALLOCATED

            # place the best pair of this round
            allocation[best_entity] = best_room
            current_room_size[best_room] -= instance.get_entity_space(best_entity)
            unallocated.remove(best_entity)

        return Solution(allocation, instance)


# 5. ConstraintFirstBestOfSubset
# [SAXENA] from allocate_cstr_bestrnd in AllocateCstr_BestRnd.py, lines 160-204

class ConstraintFirstBestOfSubset(ConstructiveHeuristic):
    """
        Construction in two phases:
        first, every entity with a NOTSHARING constraint (type 6) is given a room of
        its own, and that room is then closed to everyone else;
        second, the remaining entities are placed as in GreedyBestOfSubset.

        [SAXENA] The logic is AllocateCstr_BestRnd.py.
        The reasoning is that NOTSHARING demands a room to itself, so it is cheaper
        to reserve one at the start than to evict a room-mate later.
        """

    def __init__(self, subset_size: int = 15):
        self.subset_size = subset_size

    def construct(self, instance: Instance) -> Solution:
        """[SAXENA] AllocateCstr_BestRnd.py allocate_cstr_bestrnd()"""
        allocation = [Solution.UNALLOCATED] * instance.num_entities
        unallocated = list(range(instance.num_entities))
        available_rooms = [r.id for r in instance.rooms]
        current_room_size = [r.capacity for r in instance.rooms]

        # phase one: the NOTSHARING entities
        # [SAXENA] from allocate_cstr_6_entities(), lines 127-156.
        # The original uses while with random.choice rather than a for loop, and the
        # calls to random.choice consume the random stream, so the loop form matters.
        notsharing_entities = [
            c.subject for c in instance.constraints if c.type == 6
        ]

        while notsharing_entities:
            # [SAXENA] a random NOTSHARING entity
            entity = random.choice(notsharing_entities)

            # [SAXENA] best of a subset of the rooms still available
            subset = random.sample(
                available_rooms,
                min(self.subset_size, len(available_rooms))
            )
            best_cost = float("inf")
            best_room = -1

            for room in subset:
                allocation[entity] = room
                size_copy = current_room_size.copy()
                size_copy[room] -= instance.get_entity_space(entity)
                cost = _PartialEvaluator.total_penalty(
                    allocation, size_copy, instance
                )
                if cost < best_cost:
                    best_cost = cost
                    best_room = room

            allocation[entity] = best_room
            current_room_size[best_room] -= instance.get_entity_space(entity)
            unallocated.remove(entity)
            notsharing_entities.remove(entity)
            # [SAXENA] this room is now closed to everyone else
            available_rooms.remove(best_room)

        # phase two: the remaining entities, as GreedyBestOfSubset
        # [SAXENA] from the main loop of allocate_cstr_bestrnd(), lines 169-191
        while unallocated:
            entity = random.choice(unallocated)
            subset = random.sample(
                available_rooms,
                min(self.subset_size, len(available_rooms))
            )

            best_cost = float("inf")
            best_room = -1
            for room in subset:
                allocation[entity] = room
                size_copy = current_room_size.copy()
                size_copy[room] -= instance.get_entity_space(entity)
                cost = _PartialEvaluator.total_penalty(
                    allocation, size_copy, instance
                )
                if cost < best_cost:
                    best_cost = cost
                    best_room = room

            allocation[entity] = best_room
            current_room_size[best_room] -= instance.get_entity_space(entity)
            unallocated.remove(entity)

        return Solution(allocation, instance)
