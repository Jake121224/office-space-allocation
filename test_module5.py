"""
Module 5: neighbourhood operators and stopping conditions.

Part A compares Relocate("random") and Swap("random") against Saxena's moves.
  The same seed is used on both sides, so the sequence of random calls lines up
  exactly.

Part B unit-tests the stopping conditions. These follow Zhang's design and have
  no counterpart in Saxena's code, so they are tested on their own: each
  condition must return True or False at the expected point.
"""
import sys
sys.path.insert(0, ".")

import random
import time
from osa.instance import Instance, Solution
from osa.neighbourhood import Relocate, Swap
from osa.termination import (
    SearchContext,
    MaxIterations,
    MaxTime,
    NoImprovement,
    CombinedTermination,
)
from osa.constructive import RandomAllocation


# Part A: the neighbourhood operators

def test_neighbourhood():
    print("=" * 70)
    print("Part A: the neighbourhood operators against Saxena's")
    print("=" * 70)
    print()

    inst = Instance.from_file("data/p000_n025.txt")

    # initial solution from RandomAllocation
    random.seed(99999)
    sol = RandomAllocation().construct(inst)
    alloc = sol.allocation
    entity_ids = list(range(inst.num_entities))
    room_ids = [r.id for r in inst.rooms]

    all_ok = True

    # Relocate "random"
    print("--- Relocate (selection='random') ---")
    SEED = 77777

    # Old way: simulate saxena's relocate_rnd_rnd
    random.seed(SEED)
    old_entity = random.choice(entity_ids)
    old_room = random.choice(room_ids)
    old_alloc = list(alloc)
    old_alloc[old_entity] = old_room

    # New way: Relocate operator
    random.seed(SEED)
    op = Relocate(selection="random")
    new_sol, info = op.apply(sol)

    # Verify random choices match
    e_ok = info["entity"] == old_entity
    r_ok = info["new_room"] == old_room
    a_ok = new_sol.allocation == old_alloc
    ok = e_ok and r_ok and a_ok
    if not ok:
        all_ok = False

    print(f"  entity chosen: original={old_entity}, new={info['entity']} {'ok' if e_ok else 'DIFFERS'}")
    print(f"  room chosen:   original={old_room}, new={info['new_room']} {'ok' if r_ok else 'DIFFERS'}")
    print(f"  resulting move: {'ok' if a_ok else 'DIFFERS'}")
    print(f"  result: {'PASS' if ok else 'FAIL'}")

    # Swap "random"
    print()
    print("--- Swap (selection='random') ---")
    SEED = 88888

    # Old way: simulate saxena's swap_rnd_rnd
    random.seed(SEED)
    old_e1 = random.choice(entity_ids)
    old_e2 = random.choice(entity_ids)
    old_alloc2 = list(alloc)
    old_alloc2[old_e1], old_alloc2[old_e2] = old_alloc2[old_e2], old_alloc2[old_e1]

    # New way: Swap operator
    random.seed(SEED)
    op2 = Swap(selection="random")
    new_sol2, info2 = op2.apply(sol)

    e1_ok = info2["entity_1"] == old_e1
    e2_ok = info2["entity_2"] == old_e2
    a2_ok = new_sol2.allocation == old_alloc2
    ok2 = e1_ok and e2_ok and a2_ok
    if not ok2:
        all_ok = False

    print(f"  first entity:  original={old_e1}, new={info2['entity_1']} {'ok' if e1_ok else 'DIFFERS'}")
    print(f"  second entity: original={old_e2}, new={info2['entity_2']} {'ok' if e2_ok else 'DIFFERS'}")
    print(f"  resulting move: {'ok' if a2_ok else 'DIFFERS'}")
    print(f"  result: {'PASS' if ok2 else 'FAIL'}")

    # ten relocates in a row, to check the random sequence stays aligned
    print()
    print("--- ten relocates in a row, checking the random sequence stays aligned ---")
    SEED = 11111
    random.seed(SEED)
    current = sol

    # the old way: ten relocates by hand
    random.seed(SEED)
    old_results = []
    for _ in range(10):
        e = random.choice(entity_ids)
        r = random.choice(room_ids)
        a = list(current.allocation)
        a[e] = r
        old_results.append((e, r, a))
        current = Solution(a, inst)

    # the new way: reset current and the seed
    current = sol
    random.seed(SEED)
    op3 = Relocate(selection="random")
    new_results = []
    for _ in range(10):
        ns, inf = op3.apply(current)
        new_results.append((inf["entity"], inf["new_room"], ns.allocation))
        current = ns

    round_ok = True
    for i in range(10):
        match = (old_results[i][0] == new_results[i][0] and
                 old_results[i][1] == new_results[i][1] and
                 old_results[i][2] == new_results[i][2])
        if not match:
            round_ok = False
            all_ok = False
        mark = "✅" if match else "❌"
        print(f"  round {i+1}: entity={old_results[i][0]}/{new_results[i][0]}, "
              f"room={old_results[i][1]}/{new_results[i][1]} {mark}")
    print(f"  ten rounds: {'PASS' if round_ok else 'FAIL, results differ'}")

    print()
    return all_ok


# Part B: the stopping conditions

def test_termination():
    print("=" * 70)
    print("Part B: unit tests of the stopping conditions")
    print("=" * 70)
    print()

    all_ok = True

    # MaxIterations
    print("--- MaxIterations ---")
    ctx = SearchContext()
    stop = MaxIterations(5)

    # ten iterations
    results = []
    for i in range(10):
        ctx.update(100.0 - i)  # improving every iteration
        results.append(stop.should_stop(ctx))

    expected = [False, False, False, False, True, True, True, True, True, True]
    ok = results == expected
    if not ok:
        all_ok = False
    print(f"  MaxIterations(5): {results} -> {'ok' if ok else 'FAIL, expected ' + str(expected)}")

    # NoImprovement
    print()
    print("--- NoImprovement ---")
    ctx2 = SearchContext()
    ctx2.start_timer()
    stop2 = NoImprovement(3)

    results2 = []
    # improve, improve, stall, stall, stall (should stop), improve
    for fitness in [100, 90, 90, 90, 90, 80]:
        ctx2.update(fitness)
        results2.append(stop2.should_stop(ctx2))

    # iters 1-4 improving or stalling; iter 5 is the third without improvement, so
    # it stops; iter 6 improves and resets
    expected2 = [False, False, False, False, True, False]
    ok2 = results2 == expected2
    if not ok2:
        all_ok = False
    print(f"  NoImprovement(3): {results2} -> {'ok' if ok2 else 'FAIL, expected ' + str(expected2)}")

    # MaxTime
    print()
    print("--- MaxTime ---")
    ctx3 = SearchContext()
    ctx3.start_timer()
    stop3 = MaxTime(0.1)  # 0.1 seconds

    # a few iterations, to check the timing logic
    for i in range(5):
        ctx3.update(50.0)
        time.sleep(0.03)  # about 0.03 s per iteration
    should_stop = stop3.should_stop(ctx3)
    elapsed = ctx3.elapsed_time
    print(f"  MaxTime(0.1s): ran {elapsed:.3f}s -> should_stop={should_stop}")
    # about 0.15 s plus the update overhead, so above 0.1
    ok3 = should_stop  # should have stopped
    if not ok3:
        all_ok = False
    print(f"  {'ok' if ok3 else 'FAIL, should return True once the time is up'}")

    # CombinedTermination (any)
    print()
    print("--- CombinedTermination (any) ---")
    ctx4 = SearchContext()
    stop4 = CombinedTermination([
        MaxIterations(10),
        NoImprovement(3),
    ], strategy="any")

    results4 = []
    for fitness in [100, 95, 95, 95, 95, 90, 85]:
        ctx4.update(fitness)
        results4.append(stop4.should_stop(ctx4))

    # iter 1: noImp=0 -> False; iters 2-4: noImp=0,1,2 -> False
    # iter 5: noImp=3>=3 -> True (any); iters 6-7 improve, noImp=0 -> False
    expected4 = [False, False, False, False, True, False, False]
    ok4 = results4 == expected4
    if not ok4:
        all_ok = False
    print(f"  Combined(any)[MaxIters(10), NoImp(3)]: {results4}")
    print(f"  {'ok' if ok4 else 'FAIL, expected ' + str(expected4)}")

    # CombinedTermination (all)
    print()
    print("--- CombinedTermination (all) ---")
    ctx5 = SearchContext()
    stop5 = CombinedTermination([
        MaxIterations(5),
        NoImprovement(3),
    ], strategy="all")

    results5 = []
    for fitness in [100, 90, 90, 90, 90, 85]:
        ctx5.update(fitness)
        results5.append(stop5.should_stop(ctx5))

    # iters 1-4 do not satisfy all; iter 5: iter>=5 and noImp>=3 -> True; iter 6:
    # noImp=0 -> False
    expected5 = [False, False, False, False, True, False]
    ok5 = results5 == expected5
    if not ok5:
        all_ok = False
    print(f"  Combined(all)[MaxIters(5), NoImp(3)]: {results5}")
    print(f"  {'ok' if ok5 else 'FAIL, expected ' + str(expected5)}")

    # edge cases: argument validation
    print()
    print("--- edge cases ---")
    try:
        MaxIterations(0)
        print("  MaxIterations(0): FAIL, should have raised")
        all_ok = False
    except ValueError:
        print("  MaxIterations(0): ok, raised ValueError")
    try:
        MaxTime(-1)
        print("  MaxTime(-1): FAIL, should have raised")
        all_ok = False
    except ValueError:
        print("  MaxTime(-1): ok, raised ValueError")
    try:
        CombinedTermination([], "any")
        print("  CombinedTermination([]): FAIL, should have raised")
        all_ok = False
    except ValueError:
        print("  CombinedTermination([]): ok, raised ValueError")

    print()
    return all_ok


# Main

if __name__ == "__main__":
    a_ok = test_neighbourhood()
    print()
    b_ok = test_termination()

    print()
    print("=" * 70)
    if a_ok and b_ok:
        print("PASS: Module 5 complete.")
    else:
        print("FAIL: something needs investigating.")
        if not a_ok:
            print("  the neighbourhood operator tests failed")
        if not b_ok:
            print("  the stopping condition tests failed")
    print("=" * 70)

    sys.exit(0 if (a_ok and b_ok) else 1)
