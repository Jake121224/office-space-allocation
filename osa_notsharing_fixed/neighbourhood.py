"""
osa/neighbourhood.py: neighbourhood operators.

The moves inside Saxena's metaheuristics (relocate and swap), pulled out as
operators in their own right. An operator picks the entity and the room, applies
the move and returns the neighbour.

[SAXENA] The move logic comes from relocate_rnd_rnd / swap_rnd_rnd in
        IIARnd_Rnd.py, and relocate_rnd_bestrnd / swap_rnd_bestrnd in
        IIARnd_BestRnd.py.
[ZHANG]  The strategy pattern follows Move.java.
[NEW]    The common interface, and folding selection and application into one
        class.

Relocate offers three selection strategies:
  "random"                random entity, random room (Saxena's Rnd_Rnd)
  "best_of_subset"        random entity, best room in a subset by delta
                          evaluation (Saxena's Rnd_BestRnd)
  "worst_entity_best_room" worst entity moved to its best room (Zhang's
                          PntyBestRoom)
"""

import random
from abc import ABC, abstractmethod
from typing import Optional

from .instance import Instance, Solution
from .fitness import FitnessCalculator


# [NEW] the operator interface

class NeighbourhoodOperator(ABC):
    """
        Abstract neighbourhood operator.

        Takes a solution and returns a neighbour of it, that is, the result of one
        small change. Selection and application are both inside the operator, so a
        metaheuristic only calls apply(solution) and does not need to know how the
        move was chosen.

        [ZHANG] After findMove() in Move.java.
        """

    @abstractmethod
    def apply(self, solution: Solution) -> tuple[Solution, dict]:
        """
                Apply one move and return (new solution, move record).

                The move record describes what changed, for example
                {'type': 'relocate', 'entity': 5, 'old_room': 3, 'new_room': 7}
                """
        ...


# [SAXENA] Relocate: move one entity to a different room

class Relocate(NeighbourhoodOperator):
    """
        Relocate: take an entity and move it from its current room to another.

        [SAXENA] The move itself is relocate_rnd_rnd, IIARnd_Rnd.py line 144:
                potential_solution[entity] = new_room

        Selection strategies:
        - "random": random entity, random room
        - "best_of_subset": random entity, best room in a subset by delta evaluation
        - "worst_entity_best_room": the entity contributing most penalty, moved to
          its best room
        """

    def __init__(self, selection: str = "random", subset_size: int = 7):
        """
                selection: "random" | "best_of_subset" | "worst_entity_best_room"
                subset_size: used by best_of_subset only (Saxena's default is 7)
                """
        self.selection = selection
        self.subset_size = subset_size

    def apply(self, solution: Solution) -> tuple[Solution, dict]:
        inst = solution.instance
        alloc = solution.allocation
        entity_ids = list(range(inst.num_entities))
        room_ids = [r.id for r in inst.rooms]

        if self.selection == "random":
            # [SAXENA] random entity and room, IIA main loop lines 222-223
            entity = random.choice(entity_ids)
            new_room = random.choice(room_ids)

        elif self.selection == "best_of_subset":
            # [SAXENA] random entity, then delta evaluation of every room in the subset,
            # keeping the best (IIARnd_BestRnd.py lines 430-434)
            entity = random.choice(entity_ids)
            subset = random.sample(
                room_ids,
                min(self.subset_size, len(room_ids))
            )
            best_delta = float("inf")
            new_room = alloc[entity]  # unchanged by default

            for room in subset:
                if room == alloc[entity]:
                    continue  # moving into its own room does nothing
                delta_space = FitnessCalculator.delta_space_misuse(
                    solution, entity, alloc[entity], room
                )
                delta_soft, delta_hard = FitnessCalculator.delta_constraint_violation(
                    solution, entity, room
                )
                delta_total = delta_space + delta_soft + delta_hard
                if delta_total < best_delta:
                    best_delta = delta_total
                    new_room = room

        elif self.selection == "worst_entity_best_room":
            # [ZHANG] after MovePntyBestRoom
            # find the entity contributing the most penalty
            worst_entity = 0
            worst_penalty = -1.0
            for eid in entity_ids:
                # trying every room is too slow, so the space penalty of the
                # entity's current room is used as a proxy for how badly it sits
                dummy_room = alloc[eid]
                room = alloc[eid]
                used = 0.0
                for e2, r2 in enumerate(alloc):
                    if r2 == room and r2 != Solution.UNALLOCATED:
                        used += inst.get_entity_space(e2)
                entity_space = inst.get_entity_space(eid)
                room_cap = inst.get_room(room).capacity
                # what this room costs now
                overuse = 2.0 * (used - room_cap)
                underuse = room_cap - used
                current = max(overuse, underuse)
                # what it would cost with the entity removed
                after_used = used - entity_space
                overuse_a = 2.0 * (after_used - room_cap)
                underuse_a = room_cap - after_used
                after = max(overuse_a, underuse_a)
                improvement = current - after  # positive means removing it helps
                if improvement > worst_penalty:
                    worst_penalty = improvement
                    worst_entity = eid

            # pick the best destination
            entity = worst_entity
            best_fitness = float("inf")
            new_room = alloc[entity]
            for room in room_ids:
                if room == alloc[entity]:
                    continue
                delta_space = FitnessCalculator.delta_space_misuse(
                    solution, entity, alloc[entity], room
                )
                delta_soft, delta_hard = FitnessCalculator.delta_constraint_violation(
                    solution, entity, room
                )
                delta_total = delta_space + delta_soft + delta_hard
                if delta_total < best_fitness:
                    best_fitness = delta_total
                    new_room = room

        else:
            raise ValueError(f"unknown selection strategy: {self.selection}")

        # [SAXENA] apply the move: copy the allocation array and change one position
        new_alloc = list(alloc)
        old_room = new_alloc[entity]
        new_alloc[entity] = new_room

        new_sol = Solution(new_alloc, inst)
        return new_sol, {
            "type": "relocate",
            "entity": entity,
            "old_room": old_room,
            "new_room": new_room,
        }


# [SAXENA] Swap: exchange the rooms of two entities

class Swap(NeighbourhoodOperator):
    """
        Swap: take two entities and exchange their rooms.

        [SAXENA] The move itself is swap_rnd_rnd, IIARnd_Rnd.py line 175:
                allocation[e1], allocation[e2] = allocation[e2], allocation[e1]

        Selection strategies:
        - "random": two random entities
        - "best_of_subset": random entity, best partner in a subset by delta
          evaluation
        """

    def __init__(self, selection: str = "random", subset_size: int = 7):
        """
                selection: "random" | "best_of_subset"
                subset_size: used by best_of_subset only (Saxena's default is 7)
                """
        self.selection = selection
        self.subset_size = subset_size

    def apply(self, solution: Solution) -> tuple[Solution, dict]:
        inst = solution.instance
        alloc = solution.allocation
        entity_ids = list(range(inst.num_entities))

        if self.selection == "random":
            # [SAXENA] two random entities, IIA main loop lines 228-229
            e1 = random.choice(entity_ids)
            e2 = random.choice(entity_ids)

        elif self.selection == "best_of_subset":
            # [SAXENA] random first entity, then delta evaluation of every candidate swap
            # in the subset (IIARnd_BestRnd.py swap_approx_cost_change)
            e1 = random.choice(entity_ids)
            # candidates: a random subset, excluding entities already in the same room
            other_entities = [
                eid for eid in entity_ids
                if alloc[eid] != alloc[e1]
            ]
            subset = random.sample(
                other_entities,
                min(self.subset_size, len(other_entities))
            )
            best_delta = float("inf")
            e2 = e1  # default
            for candidate in subset:
                # delta of the simulated swap, taken as the change in the two rooms
                old_r1, old_r2 = alloc[e1], alloc[candidate]
                delta_space = (
                    FitnessCalculator.delta_space_misuse(solution, e1, old_r1, old_r2) +
                    FitnessCalculator.delta_space_misuse(solution, candidate, old_r2, old_r1)
                )
                # the constraint part is approximate; exact would mean re-checking every
                # constraint after the swap
                delta_soft = 0.0
                delta_hard = 0.0
                ds1, dh1 = FitnessCalculator.delta_constraint_violation(solution, e1, old_r2)
                ds2, dh2 = FitnessCalculator.delta_constraint_violation(solution, candidate, old_r1)
                delta_soft = ds1 + ds2
                delta_hard = dh1 + dh2
                delta_total = delta_space + delta_soft + delta_hard
                if delta_total < best_delta:
                    best_delta = delta_total
                    e2 = candidate

        else:
            raise ValueError(f"unknown selection strategy: {self.selection}")

        # [SAXENA] apply the swap
        new_alloc = list(alloc)
        new_alloc[e1], new_alloc[e2] = new_alloc[e2], new_alloc[e1]

        new_sol = Solution(new_alloc, inst)
        return new_sol, {
            "type": "swap",
            "entity_1": e1,
            "entity_2": e2,
            "old_room_1": alloc[e1],
            "old_room_2": alloc[e2],
        }
