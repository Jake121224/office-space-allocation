#!/usr/bin/env python3
"""
profile_construction.py: the profiling run behind Section 4.4.

Running it prints the cProfile table; the call count and cumulative time of
numpy.unique are the two figures quoted in the dissertation.

Usage:
    cd "final code"
    python3 profile_construction.py

Note that Section 4.4 profiles the code as it was before the optimisation.
constructive.py now counts room occupancy with a Counter computed once per call,
so the numbers this script prints today are much smaller. Reproducing the
original figures means putting the np.unique call back inside the constraint
loop.
"""
import cProfile, io, pstats, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from osa.instance import Instance
from osa.constructive import GreedyBestOfSubset
from osa.termination import MaxIterations
from osa.evolutionary import GeneticAlgorithm

random.seed(1); np.random.seed(1)
inst = Instance.from_file('data/nott.txt')
init = GreedyBestOfSubset(15).construct(inst)
ga = GeneticAlgorithm(50, constructive=GreedyBestOfSubset(15))

pr = cProfile.Profile(); pr.enable()
ga.solve(init, MaxIterations(1))          # one generation: almost all the cost is in building the population
pr.disable()

s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(18)
print(s.getvalue())
