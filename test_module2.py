"""
Module 2 equivalence test: the new Instance.from_file() against Saxena's
parsing. It checks the data reading only, that is, that the entity, room and
constraint counts agree.
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "saxena/Code Repository")

from osa.instance import Instance


def old_saxena_parse(path: str):
    """
        Saxena's parsing, copied from Example.py and Input.py, lines 20-45.
        """
    current_section = None
    entities_data, rooms_data, constraints_data = [], [], []

    with open(path, "r") as f:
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

    # count the hard constraints
    hard_count = sum(1 for row in constraints_data if int(row[2]) == 1)

    return {
        "entities": len(entities_data),
        "rooms": len(rooms_data),
        "constraints": len(constraints_data),
        "hard_constraints": hard_count,
        "soft_constraints": len(constraints_data) - hard_count,
    }


def run_tests():
    test_files = [
        "p000_n025",
        "p025_n000",
        "s000_v000",
        "s000_v100",
        "s100_v000",
        "s100_v100",
    ]

    print("=" * 65)
    print("Module 2 equivalence test: Instance.from_file() against Saxena's parsing")
    print("=" * 65)
    print()

    all_ok = True

    for name in test_files:
        path = f"data/{name}.txt"

        # new API
        inst = Instance.from_file(path)

        # original
        old = old_saxena_parse(path)

        # compare item by item
        checks = [
            ("entities", inst.num_entities, old["entities"]),
            ("rooms", inst.num_rooms, old["rooms"]),
            ("constraints", inst.num_constraints, old["constraints"]),
            ("  of which hard", inst.num_hard_constraints, old["hard_constraints"]),
            ("  of which soft", inst.num_soft_constraints, old["soft_constraints"]),
        ]

        print(f"instance: {name}")
        for label, new_val, old_val in checks:
            ok = new_val == old_val
            if not ok:
                all_ok = False
            mark = "✅" if ok else "❌"
            print(f"  {label:<16} new: {new_val:<6} original: {old_val:<6}  {mark}")
        print()

    # also check the real nott data set
    nott_path = "data/nott.txt"
    try:
        inst = Instance.from_file(nott_path)
        old = old_saxena_parse(nott_path)
        print(f"instance: nott (the real University of Nottingham data)")
        checks = [
            ("entities", inst.num_entities, old["entities"]),
            ("rooms", inst.num_rooms, old["rooms"]),
            ("constraints", inst.num_constraints, old["constraints"]),
            ("  of which hard", inst.num_hard_constraints, old["hard_constraints"]),
            ("  of which soft", inst.num_soft_constraints, old["soft_constraints"]),
        ]
        for label, new_val, old_val in checks:
            ok = new_val == old_val
            if not ok:
                all_ok = False
            mark = "✅" if ok else "❌"
            print(f"  {label:<16} new: {new_val:<6} original: {old_val:<6}  {mark}")
        print()
    except FileNotFoundError:
        print("instance: nott, file not found, skipping")

    print("-" * 65)
    if all_ok:
        print("PASS: the new API reads the data exactly as Saxena's code does.")
    else:
        print("FAIL: there is a discrepancy to investigate.")
    print("-" * 65)
    return all_ok


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
