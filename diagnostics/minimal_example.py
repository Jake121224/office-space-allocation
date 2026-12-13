"""
Minimal example: does _insertion_cost miss the NOTSHARING constraint of a room's
existing occupant?

The setup: on nott, find an entity A that holds a NOTSHARING constraint and give
it a room to itself, with another entity B unallocated. Then compare the
increment _insertion_cost reports for putting B in that room against the true
increment from the reference evaluator.

Uses no randomness and leaves the budget count unchanged (it is saved and
restored around the call).
Usage: python3 diagnostics/minimal_example.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from osa.instance import Instance, Solution
from osa import budget
from osa.lns import _insertion_cost
from refeval import true_delta, ref_objective

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
inst = Instance.from_file(f"{BASE}/data/nott.txt")
UN = Solution.UNALLOCATED

# find an entity A holding a NOTSHARING constraint
ns = [c for c in inst.constraints if c.type == 6]
print(f"nott has {len(inst.constraints)} constraints, {len(ns)} of them NOTSHARING")
cA = ns[0]
A = cA.subject
print(f"A = entity {A} (NOTSHARING, {'hard' if cA.is_hard else 'soft'}, penalty {cA.penalty})")

# find a B involved in no constraint of its own, to keep other effects out
involved = {c.subject for c in inst.constraints} | {c.target for c in inst.constraints}
B = next(e for e in range(inst.num_entities) if e != A and e not in involved)
print(f"B = entity {B} (appears in no constraint)")

# find a room large enough for both A and B
room = next(r for r in inst.rooms
            if r.capacity >= inst.get_entity_space(A) + inst.get_entity_space(B))
R = room.id
print(f"room R = {R} (capacity {room.capacity}; A takes {inst.get_entity_space(A)}, B takes {inst.get_entity_space(B)})")

# A alone in R, B unallocated, everyone else unallocated so that A really is
# alone
alloc = [UN] * inst.num_entities
alloc[A] = R

before = ref_objective(alloc, inst)
saved = budget.evaluations()
inc = _insertion_cost(alloc, B, R, inst, {R: inst.get_entity_space(A)})
budget._evaluations = saved                    # restore the budget count; the diagnostic must not spend budget
tru = true_delta(alloc, B, R, inst)

print()
print(f"inserting B into R:")
print(f"  increment reported by _insertion_cost = {inc:10.2f}")
print(f"  true increment from the reference     = {tru:10.2f}")
print(f"  missed                                = {tru - inc:10.2f}")
print()
alloc[B] = R
s_after = ref_objective(alloc, inst)
alloc[B] = UN
print(f"  objective before {before:.2f}, after {s_after:.2f}")
print(f"  A's NOTSHARING penalty = {cA.penalty}, which {'matches' if abs((tru-inc)-cA.penalty) < 1e-9 else 'does not match'} the amount missed")
print(f"  budget count changed by the diagnostic: {'no' if budget.evaluations() == saved else 'yes'}")
