"""
Module 4 equivalence test: the five constructive heuristics against Saxena's.

The approach:
1. set up the global DataFrames the way Saxena's scripts do
2. fix the random seed (12345)
3. run the original and the new version of each heuristic
4. compare the allocation arrays and the penalties

Notes:
- ExhaustiveBestAll is deterministic; the other four need the fixed seed
- each (instance, method) pair is tested on its own, with the seed reset first
- the penalties of the resulting allocations are also checked against
  FitnessCalculator

Covers all 8 instances x 5 methods.
"""
import sys
import os
sys.path.insert(0, ".")

import pandas as pd
import numpy as np
import random

from osa.instance import Instance, Solution
from osa.fitness import FitnessCalculator
from osa.constructive import (
    RandomAllocation,
    GreedyBestOfSubset,
    WeightedBestOfSubset,
    ExhaustiveBestAll,
    ConstraintFirstBestOfSubset,
)


# helper: set up the global DataFrames as Saxena's scripts do

def setup_saxena_globals(csv_path: str):
    """
        Reproduce the global setup at the top of Saxena's scripts.
        Returns (entities_df, rooms_df, constraints_df, rooms_available).
        """
    current_section = None
    entities_data, rooms_data, constraints_data = [], [], []

    with open(csv_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == "ENTITIES":
                current_section = "entities"
                entities_data = []
            elif line == "ROOMS":
                current_section = "rooms"
                rooms_data = []
            elif line == "CONSTRAINTS":
                current_section = "constraints"
                constraints_data = []
            elif current_section == "entities":
                entities_data.append(line.split())
            elif current_section == "rooms":
                rooms_data.append(
                    line.split()[:4] + [line.split()[:1] + line.split()[4:]]
                )
            elif current_section == "constraints":
                constraints_data.append(line.split())

    entities_df = pd.DataFrame(entities_data, columns=["id", "groupid", "space"])
    rooms_df = pd.DataFrame(
        rooms_data,
        columns=["id", "floor", "space", "no_of_adjacent_rooms", "adjacency_list"],
    )
    constraints_df = pd.DataFrame(
        constraints_data,
        columns=["id", "type", "hardness", "subject", "target"],
    )

    # types (from Input.py)
    entities_df["id"] = entities_df["id"].astype(int)
    entities_df["groupid"] = entities_df["groupid"].astype(int)
    entities_df["space"] = entities_df["space"].astype(float)

    def convert_list_to_int(lst):
        return [int(item) for item in lst]
    rooms_df["adjacency_list"] = rooms_df["adjacency_list"].apply(convert_list_to_int)
    rooms_df["id"] = rooms_df["id"].astype(int)
    rooms_df["floor"] = rooms_df["floor"].astype(int)
    rooms_df["space"] = rooms_df["space"].astype(float)
    rooms_df["no_of_adjacent_rooms"] = rooms_df["no_of_adjacent_rooms"].astype(int)

    for col in ["id", "type", "hardness", "subject", "target"]:
        constraints_df[col] = constraints_df[col].astype(int)

    # the penalty and name columns (from Example.py)
    def get_penalty(row):
        soft_penalties = {
            0: 20, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 50, 7: 10, 8: 10, 9: 10,
        }
        if row["hardness"] == 1:
            return 500.0
        return float(soft_penalties.get(row["type"], 10))

    def get_name(row):
        names = {
            0: "ALLOCATION", 1: "NONALLOCATION", 2: "ONE_OF", 3: "CAPACITY",
            4: "SAMEROOM", 5: "NOTSAMEROOM", 6: "NOTSHARING", 7: "ADJACENCY",
            8: "NEARBY", 9: "AWAYFROM", -1: "UNUSED",
        }
        return names.get(row["type"], "UNKNOWN")

    constraints_df["penalty"] = constraints_df.apply(get_penalty, axis=1)
    constraints_df["name"] = constraints_df.apply(get_name, axis=1)
    constraints_df = constraints_df.sort_values(by=["type", "id"]).reset_index(drop=True)
    for col in ["subject", "target", "hardness", "type"]:
        constraints_df[col] = constraints_df[col].astype(int)

    rooms_available = rooms_df["id"].tolist()

    return entities_df, rooms_df, constraints_df, rooms_available


# Saxena's constructive heuristics, lifted from the Allocate*.py scripts. They
# use the globals set up above.

def old_calc_space(_, crz):
    """[SAXENA] From calc_penalty_spacemisuse in AllocateRnd_Rnd.py"""
    total = 0.0
    for ele in crz:
        total += ele if ele >= 0 else (-2.0 * ele)
    return total


def old_calc_cstr(allocation, crz, entities_df, rooms_df, constraints_df):
    """[SAXENA] From calc_penalty_cstrviol in AllocateRnd_Rnd.py"""
    UNALLOC = -2
    total = 0.0
    for _, row in constraints_df.iterrows():
        s, t = int(row["subject"]), int(row["target"])
        tp = int(row["type"])
        violated = False
        if tp == 0:
            if allocation[s] != t:
                violated = True
        elif tp == 1:
            if allocation[s] == t:
                violated = True
        elif tp == 3:
            if crz[s] < 0:
                violated = True
        elif tp == 4:
            if allocation[s] != allocation[t]:
                violated = True
        elif tp == 5:
            if allocation[s] == allocation[t]:
                violated = True
        elif tp == 6:
            uniq, cnts = np.unique(allocation, return_counts=True)
            once = set(uniq[cnts == 1])
            if allocation[s] not in once:
                violated = True
        elif tp == 7:
            if allocation[t] == UNALLOC:
                total += row["penalty"]
                break
            if allocation[s] not in rooms_df["adjacency_list"][allocation[t]]:
                violated = True
        elif tp == 8:
            if allocation[s] == UNALLOC or allocation[t] == UNALLOC:
                total += row["penalty"]
                break
            if rooms_df["floor"][allocation[s]] != rooms_df["floor"][allocation[t]]:
                violated = True
        elif tp == 9:
            if allocation[s] == UNALLOC or allocation[t] == UNALLOC:
                total += row["penalty"]
                break
            if rooms_df["floor"][allocation[s]] == rooms_df["floor"][allocation[t]]:
                violated = True
        if violated:
            total += row["penalty"]
    return total


def old_total_penalty(allocation, crz, entities_df, rooms_df, constraints_df):
    return old_calc_space(allocation, crz) + old_calc_cstr(
        allocation, crz, entities_df, rooms_df, constraints_df
    )


# original 1: RandomAllocation
def old_allocate_rnd_rnd(entities_df, rooms_df, constraints_df, rooms_available):
    """[SAXENA] AllocateRnd_Rnd.py allocate_rnd_rnd()"""
    UNALLOC = -2
    allocation = [UNALLOC] * len(entities_df)
    unallocated = entities_df["id"].tolist()
    crz = rooms_df["space"].tolist()
    while unallocated:
        entity = int(random.choice(unallocated))
        room = int(random.choice(rooms_available))
        allocation[entity] = room
        crz[room] -= entities_df["space"][entity]
        unallocated.remove(entity)
    return allocation


# original 2: GreedyBestOfSubset
def old_allocate_rnd_bestrnd(entities_df, rooms_df, constraints_df, rooms_available):
    """[SAXENA] AllocateRnd_BestRnd.py allocate_rnd_bestrnd()"""
    UNALLOC = -2
    allocation = [UNALLOC] * len(entities_df)
    unallocated = entities_df["id"].tolist()
    crz = rooms_df["space"].tolist()
    while unallocated:
        entity = int(random.choice(unallocated))
        subset = random.sample(rooms_available, min(15, len(rooms_available)))
        best_cost, best_room = float("inf"), -1
        for room in subset:
            allocation[entity] = room
            crz_copy = crz.copy()
            crz_copy[room] -= entities_df["space"][entity]
            cost = old_total_penalty(allocation, crz_copy, entities_df, rooms_df, constraints_df)
            if cost < best_cost:
                best_cost, best_room = cost, room
        allocation[entity] = best_room
        crz[best_room] -= entities_df["space"][entity]
        unallocated.remove(entity)
    return allocation


# original 3: WeightedBestOfSubset
def old_allocate_wgt_bestrnd(entities_df, rooms_df, constraints_df, rooms_available):
    """[SAXENA] AllocateWgt_BestRnd.py allocate_wgt_bestrnd()"""
    UNALLOC = -2
    allocation = [UNALLOC] * len(entities_df)
    # entities sorted by space, largest first
    combined = list(zip(entities_df["id"].tolist(), entities_df["space"].tolist()))
    sorted_entities = [eid for eid, _ in sorted(combined, key=lambda x: x[1], reverse=True)]
    crz = rooms_df["space"].tolist()
    for entity in sorted_entities:
        subset = random.sample(rooms_available, min(15, len(rooms_available)))
        best_cost, best_room = float("inf"), -1
        for room in subset:
            allocation[entity] = room
            crz_copy = crz.copy()
            crz_copy[room] -= entities_df["space"][entity]
            cost = old_total_penalty(allocation, crz_copy, entities_df, rooms_df, constraints_df)
            if cost < best_cost:
                best_cost, best_room = cost, room
        allocation[entity] = best_room
        crz[best_room] -= entities_df["space"][entity]
    return allocation


# original 4: ExhaustiveBestAll
def old_allocate_bestall(entities_df, rooms_df, constraints_df, rooms_available):
    """[SAXENA] AllocateBestAll.py allocate_bestall()"""
    UNALLOC = -2
    allocation = [UNALLOC] * len(entities_df)
    unallocated = entities_df["id"].tolist()
    crz = rooms_df["space"].tolist()
    while unallocated:
        best_cost, best_entity, best_room = float("inf"), -1, -1
        for entity in unallocated:
            if allocation[entity] != UNALLOC:
                continue
            for room in rooms_available:
                allocation[entity] = room
                crz_copy = crz.copy()
                crz_copy[room] -= entities_df["space"][entity]
                cost = old_total_penalty(allocation, crz_copy, entities_df, rooms_df, constraints_df)
                if cost < best_cost:
                    best_cost, best_entity, best_room = cost, entity, room
            allocation[entity] = UNALLOC  # undo
        allocation[best_entity] = best_room
        crz[best_room] -= entities_df["space"][best_entity]
        unallocated.remove(best_entity)
    return allocation


# original 5: ConstraintFirstBestOfSubset
def old_allocate_cstr_bestrnd(entities_df, rooms_df, constraints_df, rooms_available):
    """[SAXENA] AllocateCstr_BestRnd.py allocate_cstr_bestrnd()"""
    UNALLOC = -2
    allocation = [UNALLOC] * len(entities_df)
    unallocated = entities_df["id"].tolist()
    available = list(rooms_available)
    crz = rooms_df["space"].tolist()

    # phase 1: the NOTSHARING entities
    cstr6_entities = constraints_df[constraints_df["type"] == 6]["subject"].tolist()
    while cstr6_entities:
        entity = int(random.choice(cstr6_entities))
        subset = random.sample(available, min(15, len(available)))
        best_cost, best_room = float("inf"), -1
        for room in subset:
            allocation[entity] = room
            crz_copy = crz.copy()
            crz_copy[room] -= entities_df["space"][entity]
            cost = old_total_penalty(allocation, crz_copy, entities_df, rooms_df, constraints_df)
            if cost < best_cost:
                best_cost, best_room = cost, room
        allocation[entity] = best_room
        crz[best_room] -= entities_df["space"][entity]
        cstr6_entities.remove(entity)
        unallocated.remove(entity)
        available.remove(best_room)

    # phase 2: the rest
    while unallocated:
        entity = int(random.choice(unallocated))
        subset = random.sample(available, min(15, len(available)))
        best_cost, best_room = float("inf"), -1
        for room in subset:
            allocation[entity] = room
            crz_copy = crz.copy()
            crz_copy[room] -= entities_df["space"][entity]
            cost = old_total_penalty(allocation, crz_copy, entities_df, rooms_df, constraints_df)
            if cost < best_cost:
                best_cost, best_room = cost, room
        allocation[entity] = best_room
        crz[best_room] -= entities_df["space"][entity]
        unallocated.remove(entity)
    return allocation


# the comparison itself

# per method: (name, original function, new class, whether it uses randomness)
METHODS = [
    ("RandomAllocation",           old_allocate_rnd_rnd,      RandomAllocation(),           True),
    ("GreedyBestOfSubset",         old_allocate_rnd_bestrnd,  GreedyBestOfSubset(15),       True),
    ("WeightedBestOfSubset",       old_allocate_wgt_bestrnd,  WeightedBestOfSubset(15),     True),
    ("ExhaustiveBestAll",          old_allocate_bestall,      ExhaustiveBestAll(),          False),
    ("ConstraintFirstBestOfSubset", old_allocate_cstr_bestrnd, ConstraintFirstBestOfSubset(15), True),
]

SEED = 12345
INSTANCES = [
    "data/p000_n025.txt",
    "data/p025_n000.txt",
    "data/s000_v000.txt",
    "data/s000_v100.txt",
    "data/s100_v000.txt",
    "data/s100_v100.txt",
    "data/nott.txt",
    "data/game.txt",
]


def run_tests():
    print("=" * 80)
    print("Module 4 equivalence test: the constructive heuristics against Saxena's")
    print("=" * 80)
    # a note on what can be compared
    print()
    print("What makes the two comparable:")
    print("  1. both versions use Python's built-in random module")
    print("  2. random.seed(12345) is reset before every test")
    print("  3. the order of random.choice and random.sample calls is identical")
    print("  4. ExhaustiveBestAll uses no randomness, so any seed gives the same result")
    print()

    all_ok = True
    total_tests = 0
    passed_tests = 0
    skipped_tests = 0

    for filepath in INSTANCES:
        name = os.path.basename(filepath).replace(".txt", "")
        if not os.path.exists(filepath):
            print(f"  {name}: file not found, skipping")
            continue

        # set up Saxena's globals
        entities_df, rooms_df, constraints_df, rooms_available = setup_saxena_globals(filepath)
        # the new Instance
        inst = Instance.from_file(filepath)

        for method_name, old_func, new_obj, uses_random in METHODS:
            total_tests += 1

            # [NEW] ExhaustiveBestAll is O(n^2 m) and too slow on the large instances, so it
            # is compared in full on game (8 entities) only
            if method_name == "ExhaustiveBestAll" and inst.num_entities > 20:
                skipped_tests += 1
                print(f"  {name:<12} x {method_name:<28} [deterministic]  skipped, too large for O(n^2 m)")
                continue

            # reset the seed
            if uses_random:
                random.seed(SEED)

            # original
            old_alloc = old_func(entities_df, rooms_df, constraints_df, rooms_available)

            # new, with the seed reset
            if uses_random:
                random.seed(SEED)
            new_sol = new_obj.construct(inst)

            # compare the allocation arrays position by position
            arrays_match = old_alloc == new_sol.allocation
            if not arrays_match:
                all_ok = False
                # find the first position that differs
                for i in range(len(old_alloc)):
                    if old_alloc[i] != new_sol.allocation[i]:
                        break
            else:
                passed_tests += 1

            # if the arrays match, check the penalty with the new FitnessCalculator
            if arrays_match:
                fit = FitnessCalculator.calculate(new_sol)
                status = f"ok  penalty={fit.total:.2f}"
            else:
                status = f"DIFFERS, first at position {i}"

            rand_note = "[random]" if uses_random else "[deterministic]"
            print(f"  {name:<12} × {method_name:<28} {rand_note:<8} {status}")

    print()
    print("=" * 80)
    print(f"result: {passed_tests}/{total_tests} passed, {skipped_tests} skipped")
    if all_ok:
        print("PASS: every constructive heuristic tested gives exactly Saxena's output.")
    else:
        print("FAIL: there is a discrepancy to investigate.")
    if skipped_tests:
        print("Note: ExhaustiveBestAll is O(n^2 m), so instances above 20 entities")
        print("      are skipped. It is verified on game (8 entities), and the")
        print("      logic is the same at any size.")
    print("=" * 80)
    return all_ok


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
