"""
Module 6: the metaheuristics, and an end-to-end test.

Part A: IIA Rnd_Rnd against Saxena's, at MaxIterations=500
Part B: SA Rnd_Rnd against Saxena's, at MaxIterations=500
Part C: the whole pipeline, from reading the data through construction and
        optimisation to the report

Keeping the two random sequences aligned is what matters most here.
"""
import sys, os, random, math
sys.path.insert(0, ".")

import pandas as pd, numpy as np

from osa.instance import Instance, Solution
from osa.constructive import RandomAllocation
from osa.neighbourhood import Relocate, Swap
from osa.termination import MaxIterations, SearchContext
from osa.fitness import FitnessCalculator
from osa.metaheuristics import IterativeImprovement, SimulatedAnnealing, SearchResult
from osa.reporting import Reporter

# Short iterations for testing
TEST_ITER = 500
TEST_SEED = 123456


# Saxena's functions, lifted from IIARnd_Rnd.py and SAARnd_Rnd.py

def setup_saxena_env(csv_path):
    """Set up Saxena's globals."""
    current = None; ed, rd, cd = [], [], []
    with open(csv_path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line == "ENTITIES": current="e"; ed=[]; continue
            if line == "ROOMS": current="r"; rd=[]; continue
            if line == "CONSTRAINTS": current="c"; cd=[]; continue
            if current=="e": ed.append(line.split())
            elif current=="r": rd.append(line.split()[:4]+[line.split()[:1]+line.split()[4:]])
            elif current=="c": cd.append(line.split())

    edf=pd.DataFrame(ed,columns=["id","groupid","space"])
    rdf=pd.DataFrame(rd,columns=["id","floor","space","no_adj","adj_list"])
    cdf=pd.DataFrame(cd,columns=["id","type","hardness","subject","target"])
    for col in ["id","groupid"]: edf[col]=edf[col].astype(int)
    edf["space"]=edf["space"].astype(float)
    for col in ["id","floor","no_adj"]: rdf[col]=rdf[col].astype(int)
    rdf["space"]=rdf["space"].astype(float)
    rdf["adj_list"]=rdf["adj_list"].apply(lambda lst:[int(x) for x in lst])
    for col in ["id","type","hardness","subject","target"]: cdf[col]=cdf[col].astype(int)
    def gp(row):
        sp={0:20,1:10,2:10,3:10,4:10,5:10,6:50,7:10,8:10,9:10}
        return 500.0 if row["hardness"]==1 else float(sp.get(row["type"],10))
    cdf["penalty"]=cdf.apply(gp,axis=1)
    cdf=cdf.sort_values(by=["type","id"]).reset_index(drop=True)
    for col in ["subject","target","hardness","type"]: cdf[col]=cdf[col].astype(int)

    return edf, rdf, cdf


# Saxena's penalty functions, the metaheuristic version, where every entity is
# already placed
def old_space_meta(alloc, edf, rdf):
    room_ids = rdf["id"].tolist()
    rd = {rid: [] for rid in room_ids}
    for eid, rid in enumerate(alloc):
        if rid in rd:
            rd[rid].append(eid)
        else:
            rd[rid] = [eid]
    total = 0.0
    for rid, entities in rd.items():
        used = sum(edf["space"][e] for e in entities)
        total += max(2*(used - rdf["space"][rid]), rdf["space"][rid] - used)
    return total

def old_cstr_meta(alloc, edf, rdf, cdf):
    total = 0.0
    for _, row in cdf.iterrows():
        s = int(row["subject"])
        t = int(row["target"])
        tp = int(row["type"])
        v = False
        if tp == 0:
            if alloc[s] != t:
                v = True
        elif tp == 1:
            if alloc[s] == t:
                v = True
        elif tp == 3:
            used = sum(edf["space"][eid] for eid, rid in enumerate(alloc) if rid == s)
            if used > rdf["space"][s]:
                v = True
        elif tp == 4:
            if alloc[s] != alloc[t]:
                v = True
        elif tp == 5:
            if alloc[s] == alloc[t]:
                v = True
        elif tp == 6:
            uniq, cnts = np.unique(alloc, return_counts=True)
            if alloc[s] not in set(uniq[cnts == 1]):
                v = True
        elif tp == 7:
            if alloc[s] not in rdf["adj_list"][alloc[t]]:
                v = True
        elif tp == 8:
            if rdf["floor"][alloc[s]] != rdf["floor"][alloc[t]]:
                v = True
        elif tp == 9:
            if rdf["floor"][alloc[s]] == rdf["floor"][alloc[t]]:
                v = True
        if v:
            total += row["penalty"]
    return total

def old_total_meta(alloc, edf, rdf, cdf):
    return old_space_meta(alloc, edf, rdf) + old_cstr_meta(alloc, edf, rdf, cdf)

def old_check_feasible(alloc, edf, rdf, cdf):
    room_ids = rdf["id"].tolist()
    pen = 0.0
    uniq, cnts = np.unique(alloc, return_counts=True)
    once = set(uniq[cnts == 1])
    for _, row in cdf.iterrows():
        if row["hardness"] != 1:
            continue
        s = int(row["subject"])
        t = int(row["target"])
        tp = int(row["type"])
        v = False
        if tp == 3:
            rd = {rid: [] for rid in room_ids}
            for eid, rid in enumerate(alloc):
                if rid in rd:
                    rd[rid].append(eid)
                else:
                    rd[rid] = [eid]
            used = sum(edf["space"][e] for e in rd.get(s, []))
            if used > rdf["space"][s]:
                v = True
        elif tp == 6:
            if alloc[s] not in once:
                v = True
        elif tp == 7:
            if alloc[s] not in rdf["adj_list"][alloc[t]]:
                v = True
        elif tp == 9:
            if rdf["floor"][alloc[s]] == rdf["floor"][alloc[t]]:
                v = True
        if v:
            pen += row["penalty"]
    return pen == 0


# Saxena's IIA, with max_iter made an argument so it can be tested
def old_iia(init_alloc, edf, rdf, cdf, max_iter):
    alloc = list(init_alloc)
    cur_pen = old_total_meta(alloc, edf, rdf, cdf)
    eids = edf["id"].tolist()
    rids = rdf["id"].tolist()
    best_feas = []
    best_feas_pen = float("inf")
    for it in range(max_iter):
        ns = random.choice(["relocate", "swap"])
        if ns == "relocate":
            e = random.choice(eids)
            r = random.choice(rids)
            pot = list(alloc)
            pot[e] = r
        else:
            e1 = random.choice(eids)
            e2 = random.choice(eids)
            pot = list(alloc)
            pot[e1], pot[e2] = pot[e2], pot[e1]
        new_pen = old_total_meta(pot, edf, rdf, cdf)
        if old_check_feasible(pot, edf, rdf, cdf) and new_pen < best_feas_pen:
            best_feas = list(pot)
            best_feas_pen = new_pen
        if new_pen < cur_pen:
            cur_pen = new_pen
            alloc = list(pot)
    return best_feas if best_feas else alloc, best_feas_pen if best_feas else cur_pen


# Saxena's SA, likewise
def old_sa(init_alloc, edf, rdf, cdf, max_iter, init_temp=500):
    alloc = list(init_alloc)
    cur_pen = old_total_meta(alloc, edf, rdf, cdf)
    eids = edf["id"].tolist()
    rids = rdf["id"].tolist()
    best_pen = cur_pen
    best_feas = []
    best_feas_pen = float("inf")
    temp = init_temp
    for it in range(max_iter):
        ns = random.choice(["relocate", "swap"])
        if ns == "relocate":
            e = random.choice(eids)
            r = random.choice(rids)
            pot = list(alloc)
            pot[e] = r
        else:
            e1 = random.choice(eids)
            e2 = random.choice(eids)
            pot = list(alloc)
            pot[e1], pot[e2] = pot[e2], pot[e1]
        new_pen = old_total_meta(pot, edf, rdf, cdf)
        if old_check_feasible(pot, edf, rdf, cdf) and new_pen < best_feas_pen:
            best_feas = list(pot)
            best_feas_pen = new_pen
        if new_pen < cur_pen:
            if new_pen < best_pen:
                best_pen = new_pen
            cur_pen = new_pen
            alloc = list(pot)
        elif new_pen > cur_pen:
            if temp > 0:
                ap = math.exp((cur_pen - new_pen) / temp)
            else:
                ap = 0
            if ap > random.random():
                cur_pen = new_pen
                alloc = list(pot)
        temp = temp - (5 * init_temp) / max_iter
    return best_feas if best_feas else alloc, best_feas_pen if best_feas else best_pen


# Parts A and B: IIA and SA

def test_metaheuristic_compare():
    instances = [
        "data/p000_n025.txt",
        "data/s000_v000.txt",
        "data/nott.txt",
    ]

    print("=" * 75)
    print("Module 6: the metaheuristics against Saxena's, plus an end-to-end test")
    print("=" * 75)
    print()
    print(f"settings: {TEST_ITER} iterations, seed={TEST_SEED}")
    print()

    all_ok = True

    for csv_path in instances:
        name = os.path.basename(csv_path).replace(".txt","")
        print(f"--- instance: {name} ---")

        # Setup
        edf, rdf, cdf = setup_saxena_env(csv_path)
        inst = Instance.from_file(csv_path)

        # the same initial solution on both sides
        random.seed(99999)
        old_init = []
        for eid in range(len(edf)):
            old_init.append(random.choice(rdf["id"].tolist()))
        init_sol = Solution(old_init, inst)
        init_pen = old_total_meta(old_init, edf, rdf, cdf)
        print(f"  initial penalty: {init_pen:.2f}")

        # IIA
        random.seed(TEST_SEED)
        old_iia_alloc, old_iia_pen = old_iia(old_init, edf, rdf, cdf, TEST_ITER)

        random.seed(TEST_SEED)
        iia = IterativeImprovement(
            operators=[Relocate("random"), Swap("random")]
        )
        iia_res = iia.solve(init_sol, MaxIterations(TEST_ITER))
        new_iia_alloc = iia_res.best_solution.allocation
        new_iia_pen = iia_res.best_fitness.total

        iia_alloc_ok = old_iia_alloc == new_iia_alloc
        iia_pen_ok = abs(old_iia_pen - new_iia_pen) < 0.01
        iia_ok = iia_alloc_ok and iia_pen_ok
        if not iia_ok: all_ok = False
        print(f"  IIA: original={old_iia_pen:.2f} new={new_iia_pen:.2f} "
              f"allocation={'ok' if iia_alloc_ok else 'DIFFERS'} penalty={'ok' if iia_pen_ok else 'DIFFERS'} "
              f"→ {'✅' if iia_ok else '❌'}")

        # SA
        random.seed(TEST_SEED)
        old_sa_alloc, old_sa_pen = old_sa(old_init, edf, rdf, cdf, TEST_ITER)

        random.seed(TEST_SEED)
        sa = SimulatedAnnealing(
            operators=[Relocate("random"), Swap("random")],
            initial_temp=500,
            max_iterations=TEST_ITER,  # matches the old SA's cooling rate
        )
        sa_res = sa.solve(init_sol, MaxIterations(TEST_ITER))
        new_sa_alloc = sa_res.best_solution.allocation
        new_sa_pen = sa_res.best_fitness.total

        sa_alloc_ok = old_sa_alloc == new_sa_alloc
        sa_pen_ok = abs(old_sa_pen - new_sa_pen) < 0.01
        sa_ok = sa_alloc_ok and sa_pen_ok
        if not sa_ok: all_ok = False
        print(f"  SA:  original={old_sa_pen:.2f} new={new_sa_pen:.2f} "
              f"allocation={'ok' if sa_alloc_ok else 'DIFFERS'} penalty={'ok' if sa_pen_ok else 'DIFFERS'} "
              f"→ {'✅' if sa_ok else '❌'}")

        print()

    return all_ok


# Part C: the whole pipeline end to end

def test_integration():
    print("=" * 75)
    print("Part C: the whole pipeline end to end")
    print("=" * 75)
    print()
    print("One full pass through the new API: read, construct, optimise, report")
    print()

    # 1. read the data
    inst = Instance.from_file("data/p000_n025.txt")
    print(f"1. read: {inst}")

    # 2. build an initial solution
    random.seed(42)
    init = RandomAllocation().construct(inst)
    init_fit = init.fitness()
    print(f"2. initial solution: penalty = {init_fit.total:.2f}")

    # 3. configure the search
    iia = IterativeImprovement(
        operators=[Relocate("random"), Swap("random")]
    )
    stop = MaxIterations(50)  # 50 iterations, enough to demonstrate

    # 4. optimise
    random.seed(123)
    result = iia.solve(init, stop)
    print(f"3. optimised: {result.iterations_run} iterations, final penalty = {result.best_fitness.total:.2f}")

    # 5. report
    Reporter.to_file(result, "/tmp/osa_output_test.txt", instance_name="p000_n025")
    summary = Reporter.summary(result)
    print(f"4. report:")
    for line in summary.split("\n"):
        print(f"   {line}")

    # check the output file
    file_size = os.path.getsize("/tmp/osa_output_test.txt")
    print(f"5. output file: /tmp/osa_output_test.txt ({file_size} bytes)")

    print()
    print("PASS: the whole pipeline works end to end.")
    print()
    print("--- the same thing in ten lines ---")
    print("""
from osa import Instance
from osa.constructive import RandomAllocation
from osa.neighbourhood import Relocate, Swap
from osa.metaheuristics import IterativeImprovement
from osa.termination import MaxIterations
from osa.reporting import Reporter

inst = Instance.from_file("data/p000_n025.txt")
sol = RandomAllocation().construct(inst)
iia = IterativeImprovement([Relocate("random"), Swap("random")])
result = iia.solve(sol, MaxIterations(20000))
Reporter.to_file(result)
print(Reporter.summary(result))
""")
    return True


# Main

if __name__ == "__main__":
    a_ok = test_metaheuristic_compare()
    print()
    c_ok = test_integration()
    print()
    print("=" * 75)
    if a_ok and c_ok:
        print("PASS: Module 6 complete.")
    else:
        print("FAIL: something needs investigating.")
    print("=" * 75)
    sys.exit(0 if (a_ok and c_ok) else 1)
