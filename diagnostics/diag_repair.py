"""
The repair operator, instrumented for the diagnostic.

Design constraints. All of these must hold or the diagnostic means nothing:
  1. the selection logic matches osa/lns.py line for line, and returns the same
     values;
  2. it consumes the same sequence of random numbers (the random.sample calls
     are in the same order);
  3. it consumes the same evaluation budget (computing the true value does not
     call budget);
  4. it does not modify the Solution passed in, and writes no cache;
  5. the true value is computed inside the sampling windows only, so outside
     them the cost matches the original;
  6. the time spent computing true values is accumulated separately and kept out
     of the search time.

verify_equivalence() asserts the equivalence: under the same seed the final
solution must be identical position by position.
"""
import sys, os, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from osa.instance import Solution
from osa.lns import GreedyRepair, RegretRepair, _insertion_cost, _room_usage
from osa import budget
from refeval import true_delta

# collection state
RECORDS = []            # one row per insertion decision
WINDOWS = []            # [(lo, hi), ...], sampling windows defined on the cumulative evaluation count
PHASE_NAMES = []
OVERHEAD_S = 0.0        # time spent computing true values, recorded separately
ENABLED = False


def reset(windows, phase_names):
    global RECORDS, WINDOWS, PHASE_NAMES, OVERHEAD_S
    RECORDS = []
    WINDOWS = list(windows)
    PHASE_NAMES = list(phase_names)
    OVERHEAD_S = 0.0


def _phase():
    """Which sampling window the evaluation count falls in, or None if it is outside all of them."""
    if not ENABLED:
        return None
    e = budget.evaluations()
    for i, (lo, hi) in enumerate(WINDOWS):
        if lo <= e < hi:
            return PHASE_NAMES[i]
    return None


def _record(op, phase, eid, subset, reported, alloc):
    """For one decision, compute and record the true increment of every candidate room."""
    global OVERHEAD_S
    t0 = time.perf_counter()
    truth = {rid: true_delta(alloc, eid, rid, alloc_inst) for rid in subset}
    OVERHEAD_S += time.perf_counter() - t0
    # the original's rule: replace only on strictly less, so ties keep the first
    bc, br = float("inf"), subset[0]
    for rid in subset:
        if reported[rid] < bc:
            bc, br = reported[rid], rid
    chosen = br
    true_min = min(truth.values())
    RECORDS.append({
        "op": op, "phase": phase, "eid": eid,
        "n_candidates": len(subset),
        "n_wrong_cost": sum(1 for r in subset
                            if abs(truth[r] - reported[r]) > 1e-9),
        "missed_total": sum(truth[r] - reported[r] for r in subset),
        "missed_max": max(truth[r] - reported[r] for r in subset),
        "chosen_true": truth[chosen],
        "true_min": true_min,
        "regret": truth[chosen] - true_min,
        "suboptimal": truth[chosen] - true_min > 1e-9,   # a tie in the true values does not count as a wrong choice
    })


alloc_inst = None       # set by repair, read by _record


class DiagGreedyRepair(GreedyRepair):
    name = "greedy"

    def repair(self, solution, removed):
        global alloc_inst
        inst = solution.instance
        alloc_inst = inst
        alloc = list(solution.allocation)
        room_ids = [r.id for r in inst.rooms]
        usage = _room_usage(alloc, inst)

        for eid in removed:
            subset = random.sample(room_ids, min(self.candidate_rooms, len(room_ids)))
            ph = _phase()
            reported = {}
            best_room, best_cost = subset[0], float("inf")
            for rid in subset:
                cost = _insertion_cost(alloc, eid, rid, inst, usage)
                reported[rid] = cost
                if cost < best_cost:
                    best_cost, best_room = cost, rid
            if ph is not None:
                _record("greedy", ph, eid, subset, reported, alloc)
            alloc[eid] = best_room
            usage[best_room] = usage.get(best_room, 0.0) + inst.get_entity_space(eid)

        return Solution(alloc, inst)


class DiagRegretRepair(RegretRepair):
    name = "regret"

    def repair(self, solution, removed):
        global alloc_inst
        inst = solution.instance
        alloc_inst = inst
        alloc = list(solution.allocation)
        room_ids = [r.id for r in inst.rooms]
        usage = _room_usage(alloc, inst)

        pending = list(removed)
        if not pending:
            return Solution(alloc, inst)

        subsets = {eid: random.sample(room_ids,
                                      min(self.candidate_rooms, len(room_ids)))
                   for eid in pending}
        costs = {eid: {rid: _insertion_cost(alloc, eid, rid, inst, usage)
                       for rid in subsets[eid]}
                 for eid in pending}

        while pending:
            best_entity, best_room, best_regret = pending[0], None, -float("inf")
            for eid in pending:
                ordered = sorted(costs[eid].items(), key=lambda kv: kv[1])
                cheapest_room, cheapest = ordered[0]
                regret = (ordered[1][1] - cheapest) if len(ordered) > 1 else 0.0
                if regret > best_regret:
                    best_regret = regret
                    best_entity = eid
                    best_room = cheapest_room

            ph = _phase()
            if ph is not None:
                # record the row for the chosen entity: the reported value comes from the cost
                # table, the true value is computed from the current allocation
                _record("regret", ph, best_entity, subsets[best_entity],
                        costs[best_entity], alloc)

            alloc[best_entity] = best_room
            usage[best_room] = usage.get(best_room, 0.0) + \
                inst.get_entity_space(best_entity)
            pending.remove(best_entity)
            costs.pop(best_entity, None)

            for eid in pending:
                if best_room in costs[eid]:
                    costs[eid][best_room] = _insertion_cost(
                        alloc, eid, best_room, inst, usage)

        return Solution(alloc, inst)
