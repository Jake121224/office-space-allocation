"""
Module 3 equivalence test: FitnessCalculator against Saxena's penalty
calculation.

The approach:
1. build an initial solution for each instance with Saxena's AllocateRnd_Rnd
2. compute its penalty with both the original and the new code
3. compare space misuse, soft and hard violations, and the total

All eight instance files are covered, including Zhang's game.txt.
"""
import sys
import os
sys.path.insert(0, ".")
sys.path.insert(0, "saxena/Code Repository")

import pandas as pd
import numpy as np
import random

from osa.instance import Instance, Solution
from osa.fitness import FitnessCalculator, constraint_details


# Saxena's own functions, copied from Example.py and IIARnd_Rnd.py. They are the
# reference answer here.

def saxena_get_room_entities_dict(potential_solution, room_ids):
    """[SAXENA] From IIARnd_Rnd.py, lines 7-17"""
    room_entities_dict = {room_id: [] for room_id in room_ids}
    for entity, room_id in enumerate(potential_solution):
        if room_id in room_entities_dict:
            room_entities_dict[room_id].append(entity)
        else:
            room_entities_dict[room_id] = [entity]
    return room_entities_dict


def saxena_calc_penalty_spacemisuse(potential_solution, entities_df, rooms_df, room_ids):
    """[SAXENA] From IIARnd_Rnd.py, lines 69-83"""
    penalty_spacemisuse = 0
    room_entities_dict = saxena_get_room_entities_dict(potential_solution, room_ids)
    for room_id, entities in room_entities_dict.items():
        total_entity_space = sum([entities_df["space"][x] for x in entities])
        penalty_spacemisuse += max(
            2 * (total_entity_space - rooms_df["space"][room_id]),
            (rooms_df["space"][room_id] - total_entity_space),
        )
    return penalty_spacemisuse


def saxena_calc_penalty_cstrviol(potential_solution, entities_df, rooms_df, constraints_df, room_ids):
    """
        [SAXENA] From IIARnd_Rnd.py, lines 86-140.
        Changed here only in returning soft and hard separately, which makes the
        comparison easier.
        """
    soft_total = 0.0
    hard_total = 0.0

    for _, row in constraints_df.iterrows():
        s = int(row["subject"])
        t = int(row["target"])
        violated = False

        if row["type"] == 0:  # ALLOCATION
            if potential_solution[s] != t:
                violated = True
        elif row["type"] == 1:  # NONALLOCATION
            if potential_solution[s] == t:
                violated = True
        elif row["type"] == 2:  # ONE_OF
            pass
        elif row["type"] == 3:  # CAPACITY
            room_entities_dict = saxena_get_room_entities_dict(potential_solution, room_ids)
            entities_using_room = room_entities_dict.get(s, [])
            space_left = rooms_df["space"][s] - sum(
                [entities_df["space"][x] for x in entities_using_room]
            )
            if space_left < 0:
                violated = True
        elif row["type"] == 4:  # SAMEROOM
            if potential_solution[s] != potential_solution[t]:
                violated = True
        elif row["type"] == 5:  # NOTSAMEROOM
            if potential_solution[s] == potential_solution[t]:
                violated = True
        elif row["type"] == 6:  # NOTSHARING
            unique_elements, element_counts = np.unique(potential_solution, return_counts=True)
            unique_elements_occuring_once = unique_elements[element_counts == 1]
            if potential_solution[s] not in unique_elements_occuring_once:
                violated = True
        elif row["type"] == 7:  # ADJACENCY
            if potential_solution[s] not in rooms_df["adjacency_list"][potential_solution[t]]:
                violated = True
        elif row["type"] == 8:  # NEARBY
            if rooms_df["floor"][potential_solution[s]] != rooms_df["floor"][potential_solution[t]]:
                violated = True
        elif row["type"] == 9:  # AWAYFROM
            if rooms_df["floor"][potential_solution[s]] == rooms_df["floor"][potential_solution[t]]:
                violated = True

        if violated:
            if row["hardness"] == 1:
                hard_total += row["penalty"]
            else:
                soft_total += row["penalty"]

    return soft_total, hard_total


def saxena_check_feasibility(allocation, entities_df, rooms_df, constraints_df, room_ids):
    """
        [SAXENA] From check_feasibility() in IIARnd_Rnd.py, lines 21-66.
        """
    penalty_hardcstrviol = 0
    unique_elements, element_counts = np.unique(allocation, return_counts=True)
    unique_elements_occuring_once = unique_elements[element_counts == 1]

    for _, row in constraints_df.iterrows():
        if row["hardness"] == 1:
            s = int(row["subject"])
            t = int(row["target"])
            violated = False

            if row["type"] == 3:
                room_entities_dict = saxena_get_room_entities_dict(allocation, room_ids)
                entities_using_room = room_entities_dict.get(s, [])
                space_left = rooms_df["space"][s] - sum(
                    [entities_df["space"][x] for x in entities_using_room]
                )
                if space_left < 0:
                    violated = True
            elif row["type"] == 6:
                if allocation[s] not in unique_elements_occuring_once:
                    violated = True
            elif row["type"] == 7:
                if allocation[s] not in rooms_df["adjacency_list"][allocation[t]]:
                    violated = True
            elif row["type"] == 9:
                if rooms_df["floor"][allocation[s]] == rooms_df["floor"][allocation[t]]:
                    violated = True

            if violated:
                penalty_hardcstrviol += row["penalty"]

    return penalty_hardcstrviol == 0


# read the instance and build a random solution with Saxena's own code

def saxena_load_and_random_allocate(csv_path: str):
    """
        Saxena's code: read the file, build the DataFrames, allocate every entity at
        random. Returns (allocation, entities_df, rooms_df, constraints_df,
        room_ids).
        """
    # parse the file (from Input.py)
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

    # build the DataFrames (from Input.py)
    entities_df = pd.DataFrame(entities_data, columns=["id", "groupid", "space"])
    rooms_df = pd.DataFrame(rooms_data, columns=["id", "floor", "space", "no_of_adjacent_rooms", "adjacency_list"])
    constraints_df = pd.DataFrame(constraints_data, columns=["id", "type", "hardness", "subject", "target"])

    # types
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

    constraints_df["id"] = constraints_df["id"].astype(int)
    constraints_df["type"] = constraints_df["type"].astype(int)
    constraints_df["hardness"] = constraints_df["hardness"].astype(int)
    constraints_df["subject"] = constraints_df["subject"].astype(int)
    constraints_df["target"] = constraints_df["target"].astype(int)

    # the penalty column (from get_constraint_penalty in Example.py)
    def get_penalty(row):
        soft_penalties = {0: 20, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 50, 7: 10, 8: 10, 9: 10}
        if row["hardness"] == 1:
            return 500.0
        return float(soft_penalties.get(row["type"], 10))

    constraints_df["penalty"] = constraints_df.apply(get_penalty, axis=1)
    constraints_df = constraints_df.sort_values(by=["type", "id"]).reset_index(drop=True)
    # keep the integer columns integer; a pandas sort can turn them into float
    for col in ["subject", "target", "hardness", "type"]:
        constraints_df[col] = constraints_df[col].astype(int)

    # random allocation (from AllocateRnd_Rnd.py)
    rooms_available = rooms_df["id"].tolist()
    room_ids = rooms_available.copy()
    allocation = np.full(len(entities_df), -2)
    unallocated = entities_df["id"].tolist()
    current_room_size = rooms_df["space"].tolist()

    random.seed(12345)  # a fixed seed, so this reproduces
    while len(unallocated) > 0:
        entity = random.choice(unallocated)
        room = random.choice(rooms_available)
        allocation[entity] = room
        current_room_size[room] -= entities_df["space"][entity]
        unallocated.remove(entity)

    return list(allocation), entities_df, rooms_df, constraints_df, room_ids


# the comparison itself

def run_tests():
    test_files = [
        ("data/p000_n025.txt", "p000_n025"),
        ("data/p025_n000.txt", "p025_n000"),
        ("data/s000_v000.txt", "s000_v000"),
        ("data/s000_v100.txt", "s000_v100"),
        ("data/s100_v000.txt", "s100_v000"),
        ("data/s100_v100.txt", "s100_v100"),
        ("data/nott.txt", "nott"),
        ("data/game.txt", "game"),
    ]

    print("=" * 75)
    print("Module 3 equivalence test: FitnessCalculator against Saxena's penalty calculation")
    print("=" * 75)
    print()

    all_ok = True

    for filepath, name in test_files:
        if not os.path.exists(filepath):
            print(f"instance: {name}, file not found at {filepath}, skipping")
            print()
            continue

        # 1. a random solution from Saxena's code
        old_alloc, entities_df, rooms_df, constraints_df, room_ids = (
            saxena_load_and_random_allocate(filepath)
        )

        # 2. the same instance through the new API, as the same Solution
        inst = Instance.from_file(filepath)
        new_sol = Solution(old_alloc, inst)

        # 3. the original's answer
        old_space = saxena_calc_penalty_spacemisuse(
            old_alloc, entities_df, rooms_df, room_ids
        )
        old_soft, old_hard = saxena_calc_penalty_cstrviol(
            old_alloc, entities_df, rooms_df, constraints_df, room_ids
        )
        old_total = old_space + old_soft + old_hard
        old_feasible = saxena_check_feasibility(
            old_alloc, entities_df, rooms_df, constraints_df, room_ids
        )

        # 4. the new API's answer
        new_fitness = FitnessCalculator.calculate(new_sol)
        new_feasible = FitnessCalculator.is_feasible(new_sol)

        # 5. compare item by item
        checks = [
            ("space misuse", old_space, new_fitness.space_misuse),
            ("soft violations", old_soft, new_fitness.soft_violation),
            ("hard violations", old_hard, new_fitness.hard_violation),
            ("total penalty", old_total, new_fitness.total),
        ]

        print(f"instance: {name} ({inst.num_entities} entities, {inst.num_rooms} rooms, {inst.num_constraints} constraints)")
        all_match = True
        for label, old_val, new_val in checks:
            # floats compared on absolute error
            diff = abs(old_val - new_val)
            ok = diff < 0.001
            if not ok:
                all_match = False
                all_ok = False
            mark = "ok" if ok else f"DIFFERS by {diff:.6f}"
            print(f"  {label:<16}  original: {old_val:<12.4f}  new: {new_val:<12.4f}  {mark}")

        # feasibility
        feas_ok = old_feasible == new_feasible
        if not feas_ok:
            all_ok = False
        feas_mark = "✅" if feas_ok else "❌"
        print(f"  {'feasible':<16}  original: {str(old_feasible):<12}  new: {str(new_feasible):<12}  {feas_mark}")

        print()

    # also check how many constraint_details entries come back
    print("-" * 75)
    print("also checked: constraint_details() returns one entry per constraint")
    for filepath, name in test_files[:2]:  # the first two only, or the output gets long
        if not os.path.exists(filepath):
            continue
        inst = Instance.from_file(filepath)
        alloc, _, _, _, _ = saxena_load_and_random_allocate(filepath)
        sol = Solution(alloc, inst)
        details = constraint_details(sol)
        ok = len(details) == inst.num_constraints
        mark = "✅" if ok else "❌"
        print(f"  {name}: {len(details)} entries against {inst.num_constraints} constraints {mark}")

    print()
    print("=" * 75)
    if all_ok:
        print("PASS: FitnessCalculator gives exactly the same penalties as Saxena's code.")
    else:
        print("FAIL: there is a discrepancy to investigate.")
    print("=" * 75)
    return all_ok


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
