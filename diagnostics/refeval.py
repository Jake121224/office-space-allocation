"""
Reference evaluator, for the diagnostic only. No reported result uses it.

Why it is needed. The LNS repair operators work on partial solutions, where some
entities still hold the sentinel value -2. When osa's full evaluator,
Instance.constraint_violations(), counts room occupancy for NOTSHARING, it
treats -2 as an ordinary room id. So when exactly one entity is unallocated,
that entity counts as having "room -2" to itself and its NOTSHARING constraint
is scored as satisfied. Taking that as ground truth would carry the artefact
into the diagnostic.

ref_objective() changes one thing: NOTSHARING occupancy counts allocated
entities only, and an unallocated entity occupies nothing. Everything else
matches osa exactly.

validate() is what guarantees correctness: on a complete solution this function
must agree with FitnessCalculator.calculate().total to the last digit.

This module uses no randomness and never calls budget.count_evaluation().
"""
import sys, os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from osa.instance import Instance, Solution
from osa.fitness import FitnessCalculator

UN = Solution.UNALLOCATED
HARD_PENALTY = 500.0


def ref_space_misuse(alloc, inst):
    usage = {}
    for eid, rid in enumerate(alloc):
        if rid == UN:
            continue
        usage[rid] = usage.get(rid, 0.0) + inst.get_entity_space(eid)
    total = 0.0
    for room in inst.rooms:
        used = usage.get(room.id, 0.0)
        total += max(2.0 * (used - room.capacity), room.capacity - used)
    return total


def ref_constraints(alloc, inst):
    """Returns (soft penalty, hard penalty). NOTSHARING counts allocated entities only."""
    counts = Counter(r for r in alloc if r != UN)          # the one difference from osa
    rooms_used_once = {r for r, n in counts.items() if n == 1}
    soft = hard = 0.0
    for c in inst.constraints:
        v = False
        t = c.type
        if t == 0:
            v = alloc[c.subject] != c.target
        elif t == 1:
            v = alloc[c.subject] == c.target
        elif t == 2:
            v = False
        elif t == 3:
            used = sum(inst.get_entity_space(e) for e, r in enumerate(alloc)
                       if r == c.subject and r != UN)
            v = used > inst.get_room(c.subject).capacity
        elif t == 4:
            v = alloc[c.subject] != alloc[c.target]
        elif t == 5:
            v = alloc[c.subject] == alloc[c.target]
        elif t == 6:
            v = alloc[c.subject] not in rooms_used_once
        elif t == 7:
            if alloc[c.subject] == UN or alloc[c.target] == UN:
                v = True
            else:
                v = alloc[c.subject] not in inst.get_room(alloc[c.target]).adjacent_rooms
        elif t == 8:
            if alloc[c.subject] == UN or alloc[c.target] == UN:
                v = True
            else:
                v = inst.get_room(alloc[c.subject]).floor != inst.get_room(alloc[c.target]).floor
        elif t == 9:
            if alloc[c.subject] == UN or alloc[c.target] == UN:
                v = True
            else:
                v = inst.get_room(alloc[c.subject]).floor == inst.get_room(alloc[c.target]).floor
        if v:
            if c.is_hard:
                hard += HARD_PENALTY
            else:
                soft += c.penalty
    return soft, hard


def ref_objective(alloc, inst):
    s, h = ref_constraints(alloc, inst)
    return ref_space_misuse(alloc, inst) + s + h


def true_delta(alloc, eid, rid, inst):
    """The true change in the objective when eid is moved to rid."""
    keep = alloc[eid]
    before = ref_objective(alloc, inst)
    alloc[eid] = rid
    after = ref_objective(alloc, inst)
    alloc[eid] = keep
    return after - before
