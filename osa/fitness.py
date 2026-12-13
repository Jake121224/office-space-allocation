"""
osa/fitness.py: penalty calculation.

The penalty logic that Saxena spread across several scripts, gathered here. Each
function names the place in the original it comes from.

Attribution:
  [SAXENA]  the formula or the decision logic is Saxena's, unchanged
  [ZHANG]   the design follows FitnessCalculator.java
  [NEW]     the Python wrapper and the organisation

Saxena's code has two versions of the penalty function:
  Version A, in the constructive heuristics such as AllocateRnd_Rnd.py, works
        from current_room_size, a list updated as it goes, and has extra
        handling for unallocated entities (-2).
  Version B, in the metaheuristics such as IIARnd_Rnd.py, builds the room
        contents with get_room_entities_dict() from a complete allocation.

Version B is the main implementation here because it is the more general of the
two. A variant of version A is also provided, for the delta evaluation used by
the later modules.
"""

import numpy as np
from collections import Counter
from typing import Optional

from .instance import Instance, Solution, Fitness


# [SAXENA] the penalty itself, from calc_penalty_spacemisuse and
# calc_penalty_cstrviol in IIARnd_Rnd.py

class FitnessCalculator:
    """
        Fitness calculator.

        [ZHANG] After FitnessCalculator.java: fitness calculation is taken out of
                the Solution class, leaving Solution as a data holder and putting
                the arithmetic here.

        Every formula in the static methods below is Saxena's, unchanged.
        """

    # [SAXENA] space misuse, from calc_penalty_spacemisuse in IIARnd_Rnd.py,
    # lines 69-83

    @staticmethod
    def space_misuse(solution: Solution) -> float:
        """
                Total space misuse penalty of an allocation.

                [SAXENA] For each room, max(2 * (used - capacity), capacity - used):
                   - used above capacity (overuse) costs twice the excess
                   - used below capacity (waste) costs the shortfall
                   - an empty room has used = 0, so it costs its full capacity

                Overuse is charged double, waste single, and an empty room is charged
                in full.
                """
        instance = solution.instance
        alloc = solution.allocation

        # [SAXENA] step 1: how much of each room is used
        room_usage: dict[int, float] = {}
        for entity_id, room_id in enumerate(alloc):
            if room_id == Solution.UNALLOCATED:
                continue  # skip unallocated entities
            space = instance.get_entity_space(entity_id)
            room_usage[room_id] = room_usage.get(room_id, 0.0) + space

        # [SAXENA] step 2: rooms absent from usage are empty and still cost something
        for room in instance.rooms:
            if room.id not in room_usage:
                room_usage[room.id] = 0.0

        # [SAXENA] step 3: max(2*(used-capacity), capacity-used)
        total = 0.0
        for room_id, used in room_usage.items():
            room = instance.get_room(room_id)
            overuse = 2.0 * (used - room.capacity)   # overuse, doubled
            underuse = room.capacity - used           # waste
            total += max(overuse, underuse)

        return total

    # [SAXENA] constraint violations, from calc_penalty_cstrviol in IIARnd_Rnd.py,
    # lines 86-140

    @staticmethod
    def constraint_violations(solution: Solution) -> tuple[float, float]:
        """
                Constraint violation penalty, returned as (soft total, hard total).

                [SAXENA] Each of the ten constraint types (0-9) is checked in turn and
                        the constraint's penalty added when it is violated.

                One difference from the original: Saxena adds hard and soft violations
                into a single figure, whereas they are returned separately here so that
                feasibility (no hard violation) can be tested directly.

                The types are:
                  0  ALLOCATION    entity must go in a given room
                  1  NONALLOCATION entity must not go in a given room
                  2  ONE_OF        (not used)
                  3  CAPACITY      room capacity limit
                  4  SAMEROOM      two entities must share a room
                  5  NOTSAMEROOM   two entities must not share a room
                  6  NOTSHARING    entity must have its room to itself
                  7  ADJACENCY     two entities must be in adjacent rooms
                  8  NEARBY        two entities must be on the same floor
                  9  AWAYFROM      two entities must be on different floors
                """
        instance = solution.instance
        alloc = solution.allocation

        soft_total = 0.0
        hard_total = 0.0

        # [SAXENA] NOTSHARING needs the rooms holding exactly one entity, obtained with
        # np.unique in the original
        # [NEW] a Counter instead of np.unique. Same result: drop the unallocated -2,
        # then keep the rooms that occur once.
        _counts = Counter(r for r in alloc if r != Solution.UNALLOCATED)
        rooms_used_once = {room for room, n in _counts.items() if n == 1}

        for c in instance.constraints:
            violated = False

            # type 0: ALLOCATION
            # [SAXENA] violated when subject is not in the target room
            if c.type == 0:
                if alloc[c.subject] != c.target:
                    violated = True

            # type 1: NONALLOCATION
            # [SAXENA] violated when subject is in the target room
            elif c.type == 1:
                if alloc[c.subject] == c.target:
                    violated = True

            # type 2: ONE_OF, not used
            elif c.type == 2:
                pass

            # type 3: CAPACITY
            # [SAXENA] subject is a room id; violated when what it holds exceeds its
            #          capacity
            elif c.type == 3:
                used = 0.0
                for eid, rid in enumerate(alloc):
                    if rid == c.subject and rid != Solution.UNALLOCATED:
                        used += instance.get_entity_space(eid)
                if used > instance.get_room(c.subject).capacity:
                    violated = True

            # type 4: SAMEROOM
            # [SAXENA] violated when subject and target are in different rooms
            elif c.type == 4:
                if alloc[c.subject] != alloc[c.target]:
                    violated = True

            # type 5: NOTSAMEROOM
            # [SAXENA] violated when subject and target are in the same room
            elif c.type == 5:
                if alloc[c.subject] == alloc[c.target]:
                    violated = True

            # type 6: NOTSHARING
            # [SAXENA] violated when anyone else is in subject's room
            elif c.type == 6:
                if alloc[c.subject] not in rooms_used_once:
                    violated = True

            # type 7: ADJACENCY
            # [SAXENA] violated when subject is not in the adjacency list of target's room.
            # Note that the first element of adjacent_rooms is the room's own id, so the
            # same room counts as adjacent and satisfies the constraint.
            elif c.type == 7:
                if (alloc[c.subject] == Solution.UNALLOCATED or
                    alloc[c.target] == Solution.UNALLOCATED):
                    violated = True
                else:
                    target_adj_list = instance.get_room(alloc[c.target]).adjacent_rooms
                    if alloc[c.subject] not in target_adj_list:
                        violated = True

            # type 8: NEARBY
            # [SAXENA] violated when subject and target are on different floors
            elif c.type == 8:
                if (alloc[c.subject] == Solution.UNALLOCATED or
                    alloc[c.target] == Solution.UNALLOCATED):
                    violated = True
                else:
                    if (instance.get_room(alloc[c.subject]).floor !=
                        instance.get_room(alloc[c.target]).floor):
                        violated = True

            # type 9: AWAYFROM
            # [SAXENA] violated when subject and target are on the same floor, the reverse
            # of NEARBY
            elif c.type == 9:
                if (alloc[c.subject] == Solution.UNALLOCATED or
                    alloc[c.target] == Solution.UNALLOCATED):
                    violated = True
                else:
                    if (instance.get_room(alloc[c.subject]).floor ==
                        instance.get_room(alloc[c.target]).floor):
                        violated = True

            # accumulate
            if violated:
                if c.is_hard:
                    hard_total += c.penalty
                else:
                    soft_total += c.penalty

        return soft_total, hard_total

    # [SAXENA] the complete evaluation

    @staticmethod
    def calculate(solution: Solution) -> Fitness:
        """
                The full fitness of a solution.

                [SAXENA] Total penalty = space misuse + soft violations + hard
                violations, from IIARnd_Rnd.py line 147:
                penalty = penalty_spacemisuse + penalty_cstrviol. The only change is
                that hard and soft are kept apart here.
                """
        space = FitnessCalculator.space_misuse(solution)
        soft, hard = FitnessCalculator.constraint_violations(solution)

        return Fitness(
            total=space + soft + hard,
            space_misuse=space,
            soft_violation=soft,
            hard_violation=hard,
        )

    @staticmethod
    def is_feasible(solution: Solution) -> bool:
        """
                Whether the solution is feasible, that is, satisfies every hard
                constraint.

                [SAXENA] The logic is check_feasibility(): feasible when the hard
                penalty is zero.
                """
        # only the hard constraints are needed, so the full fitness is not computed
        _, hard = FitnessCalculator.constraint_violations(solution)
        return hard == 0.0

    # [SAXENA] delta evaluation, used by the best_of_subset operators, from
    # calc_approx_penalty_spacemisuse and the like in IIARnd_BestRnd.py

    @staticmethod
    def delta_space_misuse(
        solution: Solution,
        entity_id: int,
        old_room: int,
        new_room: int,
    ) -> float:
        """
                The change in space penalty caused by moving entity_id from old_room to
                new_room, as new minus old, so negative means better.

                [SAXENA] From calc_approx_penalty_spacemisuse in IIARnd_BestRnd.py,
                lines 139-148. Only old_room and new_room change, so only those two are
                recomputed.

                Parameters:
                - solution: the current solution
                - entity_id: the entity being moved
                - old_room: where it is
                - new_room: where it would go
                """
        instance = solution.instance
        alloc = solution.allocation
        entity_space = instance.get_entity_space(entity_id)

        # [SAXENA] space used in old_room and new_room as things stand
        old_used = 0.0
        new_used = 0.0
        for eid, rid in enumerate(alloc):
            if rid == Solution.UNALLOCATED:
                continue
            space = instance.get_entity_space(eid)
            if rid == old_room:
                old_used += space
            if rid == new_room:
                new_used += space

        old_cap = instance.get_room(old_room).capacity
        new_cap = instance.get_room(new_room).capacity

        # what the two rooms cost before the move
        old_before = max(2.0 * (old_used - old_cap), old_cap - old_used)
        new_before = max(2.0 * (new_used - new_cap), new_cap - new_used)

        # and after
        old_after_used = old_used - entity_space
        new_after_used = new_used + entity_space

        old_after = max(2.0 * (old_after_used - old_cap), old_cap - old_after_used)
        new_after = max(2.0 * (new_after_used - new_cap), new_cap - new_after_used)

        # the difference
        delta = (old_after + new_after) - (old_before + new_before)
        return delta

    @staticmethod
    def delta_constraint_violation(
        solution: Solution,
        entity_id: int,
        new_room: int,
    ) -> tuple[float, float]:
        """
                The approximate change in constraint violation caused by moving
                entity_id to new_room.

                [SAXENA] From calc_approx_penalty_cstrviol in IIARnd_BestRnd.py, lines
                153-204. The saving is that only constraints mentioning entity_id, as
                subject or target, can change; every other constraint contributes zero.

                Returns (soft change, hard change).
                """
        instance = solution.instance
        alloc = solution.allocation
        old_room = alloc[entity_id]

        # a temporary allocation representing the state after the move
        temp_alloc = list(alloc)
        temp_alloc[entity_id] = new_room

        # only the constraints that mention entity_id
        soft_delta = 0.0
        hard_delta = 0.0

        for c in instance.constraints:
            # [SAXENA] constraints involving entity_id only
            if c.subject != entity_id and c.target != entity_id and c.type != 3:
                continue

            # violated before the move?
            was_violated = _check_single_constraint(c, alloc, instance)

            # violated after?
            is_violated = _check_single_constraint(c, temp_alloc, instance)

            # the difference
            if was_violated and not is_violated:
                # was violated, now is not, so the penalty falls
                delta = -c.penalty
            elif not was_violated and is_violated:
                # was not violated, now is, so it rises
                delta = c.penalty
            else:
                delta = 0.0  # no change

            if c.is_hard:
                hard_delta += delta
            else:
                soft_delta += delta

        return soft_delta, hard_delta


# [SAXENA] helper: is one constraint violated? Lifted out of
# calc_approx_penalty_cstrviol in IIARnd_BestRnd.py

def _check_single_constraint(
    c: "Constraint",           # a string, to avoid a circular import
    alloc: list[int],
    instance: Instance,
) -> bool:
    """
        Whether one constraint is violated under the given allocation.

        [SAXENA] Not a function of Saxena's own; the logic is lifted out of the
                calc_penalty_cstrviol routines.
        [NEW]   Made a function so that delta evaluation can reuse it.
        """

    UNALLOCATED = Solution.UNALLOCATED

    if c.type == 0:
        return alloc[c.subject] != c.target
    elif c.type == 1:
        return alloc[c.subject] == c.target
    elif c.type == 2:
        return False  # ONE_OF is not used
    elif c.type == 3:
        used = 0.0
        for eid, rid in enumerate(alloc):
            if rid == c.subject and rid != UNALLOCATED:
                used += instance.get_entity_space(eid)
        return used > instance.get_room(c.subject).capacity
    elif c.type == 4:
        return alloc[c.subject] != alloc[c.target]
    elif c.type == 5:
        return alloc[c.subject] == alloc[c.target]
    elif c.type == 6:
        # [NEW] a Counter rather than np.unique. The result is identical (drop the
        #       unallocated -2, then keep the rooms occurring once), but it avoids the
        #       array conversion and sort. Delta evaluation calls this function
        #       hundreds of thousands of times, and it was one of the largest costs in
        #       the original implementation.
        counts = Counter(r for r in alloc if r != UNALLOCATED)
        rooms_used_once = {room for room, n in counts.items() if n == 1}
        return alloc[c.subject] not in rooms_used_once
    elif c.type == 7:
        if alloc[c.subject] == UNALLOCATED or alloc[c.target] == UNALLOCATED:
            return True
        return alloc[c.subject] not in instance.get_room(alloc[c.target]).adjacent_rooms
    elif c.type == 8:
        if alloc[c.subject] == UNALLOCATED or alloc[c.target] == UNALLOCATED:
            return True
        return instance.get_room(alloc[c.subject]).floor != instance.get_room(alloc[c.target]).floor
    elif c.type == 9:
        if alloc[c.subject] == UNALLOCATED or alloc[c.target] == UNALLOCATED:
            return True
        return instance.get_room(alloc[c.subject]).floor == instance.get_room(alloc[c.target]).floor

    return False


# [SAXENA] violation detail for the Reporter, as output_constraints_violation

def constraint_details(solution: Solution) -> list[dict]:
    """
        Check every constraint and return its status.

        [SAXENA] Corresponds to output_constraints_violation in Output.py. Each
        entry is {'id': constraint id, 'type': type, 'name': name,
                  'is_hard': whether hard, 'violated': True or False}.
        """
    instance = solution.instance
    alloc = solution.allocation

    results = []
    for c in instance.constraints:
        violated = _check_single_constraint(c, alloc, instance)
        results.append({
            "id": c.id,
            "type": c.type,
            "name": c.type_name,
            "is_hard": c.is_hard,
            "violated": violated,
            "penalty": c.penalty if violated else 0.0,
        })
    return results
