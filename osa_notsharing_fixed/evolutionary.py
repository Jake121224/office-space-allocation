"""
osa/evolutionary.py: the evolutionary algorithms.

Zhang's genetic algorithm (GA) and improved genetic algorithm (IGA), rewritten
in Python behind the framework's interfaces and reusing the data model, the
penalty calculation and the neighbourhood operators.

[ZHANG]  The algorithms are GeneticAlgorithm.java and
         GeneticAlgorithmImprove.java.
[NEW]    The Python implementation and the adaptation to this framework.

GA:
  1. roulette selection, where a lower penalty means a better chance
  2. one-point crossover between adjacent individuals, 60 per cent of the time
  3. mutation, one Relocate per individual with probability 10 per cent
  4. elitism, the worst individual replaced by the current best

IGA, Zhang's four improvements:
  1. rank selection, with the best two copied straight into the mating pool
  2. adaptive fitness, with feasibleProbability watching population quality
  3. competitive crossover, ten offspring generated and one kept
  4. Boltzmann acceptance, an idea from simulated annealing, with the spread of
     the population controlling the acceptance probability
"""

import random
import math
from abc import ABC
from typing import Optional

from .instance import Instance, Solution
from .fitness import FitnessCalculator
from .constructive import ConstructiveHeuristic, RandomAllocation
from .neighbourhood import NeighbourhoodOperator, Relocate
from .termination import TerminationCriterion, SearchContext
from . import budget
from .metaheuristics import Metaheuristic, SearchResult, _ConvergenceRecorder


# [ZHANG] genetic algorithm

class GeneticAlgorithm(Metaheuristic):
    """
        Standard genetic algorithm.

        [ZHANG] The logic is GeneticAlgorithm.java, unchanged.

        Parameters:
          population_size: population size (Zhang's default is 50)
          crossover_rate:  crossover probability (Zhang: 0.6)
          mutation_rate:   mutation probability (Zhang: 0.1)
          constructive:    heuristic that builds the initial population (default
                           RandomAllocation)
          operator:        mutation operator (default Relocate("random"))
          elitism:         whether to keep the elite (default True)
        """

    def __init__(
        self,
        population_size: int = 50,
        crossover_rate: float = 0.6,
        mutation_rate: float = 0.1,
        constructive: Optional[ConstructiveHeuristic] = None,
        operator: Optional[NeighbourhoodOperator] = None,
        elitism: bool = True,
    ):
        if population_size < 2:
            raise ValueError("population_size must be >= 2")
        self.population_size = population_size      # [ZHANG] Params.proportionSize
        self.crossover_rate = crossover_rate        # [ZHANG] Params.crossoverRate
        self.mutation_rate = mutation_rate          # [ZHANG] Params.mutationRate
        self.constructive = constructive or RandomAllocation()
        self.operator = operator or Relocate("random")
        self.elitism = elitism

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        """
                Run the genetic algorithm.

                [ZHANG] The main loop is GeneticAlgorithm.solve(). initial_solution is
                only there to supply the Instance; GA builds its own population.
                """
        inst = initial_solution.instance

        # [ZHANG] step one: build the population
        population = self._initialize_population(inst)

        # [ZHANG] evaluate it
        fitnesses = [sol.fitness().total for sol in population]
        best_idx = fitnesses.index(min(fitnesses))
        current_best = Solution(
            list(population[best_idx].allocation), inst
        )
        # [NEW] remember the best of the initial population. The original returned
        #       individual 0 of the final population, which is not the starting
        #       solution, so the reported starting penalty was wrong.
        initial_best = Solution(list(current_best.allocation), inst)
        best_fitness = current_best.fitness()

        ctx = SearchContext()
        ctx.start_timer()

        # [ZHANG] convergence trace ([NEW] with evaluations on the x axis and the
        # solution that would be reported on the y axis)
        best_feasible = None
        best_feasible_penalty = float("inf")
        if best_fitness.is_feasible:
            best_feasible = Solution(list(current_best.allocation), inst)
            best_feasible_penalty = best_fitness.total
        recorder = _ConvergenceRecorder()
        recorder.record(
            best_feasible_penalty if best_feasible is not None else best_fitness.total,
            force=True,
        )

        # [ZHANG] main loop, one generation at a time
        while not termination.should_stop(ctx):
            # 1. selection, roulette
            population = self._select_roulette(population, fitnesses)

            # track the best so far
            fitnesses = [sol.fitness().total for sol in population]
            gen_best_idx = fitnesses.index(min(fitnesses))
            if fitnesses[gen_best_idx] < best_fitness.total:
                current_best = Solution(
                    list(population[gen_best_idx].allocation), inst
                )
                best_fitness = current_best.fitness()

            if best_fitness.is_feasible and best_fitness.total < best_feasible_penalty:
                best_feasible = Solution(list(current_best.allocation), inst)
                best_feasible_penalty = best_fitness.total

            # 2. crossover
            population = self._crossover_single_point(population)

            # 3. mutation
            population = self._mutate(population)

            # 4. elitism
            if self.elitism:
                population = self._maintain_elite(population, current_best)

            # refresh the fitnesses
            fitnesses = [sol.fitness().total for sol in population]

            ctx.update(best_fitness.total)
            recorder.record(
                best_feasible_penalty if best_feasible is not None else best_fitness.total
            )

        final_best = best_feasible if best_feasible is not None else current_best
        final_fit = final_best.fitness()
        recorder.record(final_fit.total, force=True)

        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_best,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_fit,
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )

    # build the population
    def _initialize_population(self, instance: Instance) -> list[Solution]:
        """
                [ZHANG] From GeneticAlgorithm.initialise(): each individual is built
                independently by the constructive heuristic.
                """
        return [
            self.constructive.construct(instance)
            for _ in range(self.population_size)
        ]

    # 1. roulette selection
    def _select_roulette(
        self, population: list[Solution], fitnesses: list[float]
    ) -> list[Solution]:
        """
                [ZHANG] From GeneticAlgorithm.select().

                Since the penalty is minimised, a good individual has a low penalty and
                should be chosen more often, so the probability of choosing individual i
                is (1/penalty) / sum of (1/penalty), and the wheel is spun
                population_size times.
                """
        n = len(population)
        # [ZHANG] p[i] = (1/fitness) / sum(1/fitness), with a small epsilon guarding
        # against division by zero
        inv_fitnesses = [1.0 / max(f, 1e-10) for f in fitnesses]
        total_inv = sum(inv_fitnesses)
        probabilities = [inv / total_inv for inv in inv_fitnesses]

        # [ZHANG] cumulative probabilities, the edges of the wheel
        cumulative = []
        cumsum = 0.0
        for p in probabilities:
            cumsum += p
            cumulative.append(cumsum)

        # [ZHANG] spin it n times
        new_population = []
        for _ in range(n):
            r = random.random()
            for i, c in enumerate(cumulative):
                if r <= c:
                    # deep copy of the chosen individual
                    new_population.append(
                        Solution(list(population[i].allocation), population[i].instance)
                    )
                    break

        return new_population

    # 2. one-point crossover
    def _crossover_single_point(
        self, population: list[Solution]
    ) -> list[Solution]:
        """
                [ZHANG] From GeneticAlgorithm.cross().

                Each adjacent pair (i, i+1) crosses with probability crossover_rate: a
                cut point is chosen at random, everything before it comes from one
                parent and everything after from the other.
                """
        n_entities = population[0].instance.num_entities
        inst = population[0].instance

        for i in range(len(population)):
            if random.random() < self.crossover_rate:
                # [ZHANG] paired with the next individual, wrapping round
                partner_idx = (i + 1) % len(population)

                # [ZHANG] cut point between 1 and n_entities-1
                cut = random.randint(1, n_entities - 1)

                parent1 = population[i].allocation
                parent2 = population[partner_idx].allocation

                # [ZHANG] one-point: head from parent 1, tail from parent 2
                child1_alloc = parent1[:cut] + parent2[cut:]
                child2_alloc = parent2[:cut] + parent1[cut:]

                population[i] = Solution(list(child1_alloc), inst)
                population[partner_idx] = Solution(list(child2_alloc), inst)

        return population

    # 3. mutation
    def _mutate(self, population: list[Solution]) -> list[Solution]:
        """
                [ZHANG] From GeneticAlgorithm.mutation().

                Each individual makes one move with probability mutation_rate. Zhang
                uses Relocate only; here it is whatever operator was passed in.
                """
        for i in range(len(population)):
            if random.random() < self.mutation_rate:
                neighbour, _ = self.operator.apply(population[i])
                population[i] = neighbour
        return population

    # 4. elitism
    def _maintain_elite(
        self,
        population: list[Solution],
        current_best: Solution,
    ) -> list[Solution]:
        """
                [ZHANG] From GeneticAlgorithm.maintain().

                Find the worst individual and replace it with the current best, if the
                current best is better.
                """
        # find the worst
        worst_idx = 0
        worst_fitness = population[0].fitness().total
        for i, sol in enumerate(population):
            fit = sol.fitness().total
            if fit > worst_fitness:
                worst_fitness = fit
                worst_idx = i

        # replace if the current best beats it
        best_fit = current_best.fitness().total
        if best_fit < worst_fitness:
            population[worst_idx] = Solution(
                list(current_best.allocation), current_best.instance
            )

        return population


# [ZHANG] improved genetic algorithm (IGA), a faithful port of Zhang's Java

class ImprovedGeneticAlgorithm(Metaheuristic):
    """
        Improved genetic algorithm (IGA).

        [ZHANG] Ported line by line from GeneticAlgorithmImprove.java.

        Zhang's dissertation claims four improvements. What his published source
        actually contains:

          Improvement 1, the adaptive fitness function, is not implemented. The body
                of getFitnessByAdapterPenalty(p) in Solution.java is:
                    int alpha = 2;                       // declared, never used
                    adapterPenaltyFitness = solutionFitness + Gx;
                Gx appears this once in the whole Java project and is never
                declared, so the file does not compile, and the parameter p
                (feasibleProbability) is never used either. The function is
                therefore equivalent to returning the raw penalty. This class does
                the same; see _adaptive_fitness(). For a version where the
                improvement is actually implemented, see
                ImprovedGeneticAlgorithmFixed.

          Improvement 2, rank selection with the best two copied into the mating
                pool, is implemented, and so it is here.

          Improvement 3, competitive crossover (one pair of parents crossed five
                times to give ten offspring), is implemented, and so it is here.

          Improvement 4, Boltzmann acceptance, is implemented, but the
                normalisation takes an absolute value and is not clamped, so an
                offspring worse than the current worst individual ends up with a
                standard fitness above 1 and is accepted unconditionally (see the
                comment in _standard_fitness). The behaviour is kept here for
                faithfulness; the corrected version is
                ImprovedGeneticAlgorithmFixed.

        Parameters:
          population_size: population size (Zhang: Params.proportionSize = 50)
          crossover_rate:  crossover probability (Zhang: 0.6)
          mutation_rate:   offspring mutation probability inside crossover (Zhang: 0.1)
          constructive:    heuristic that builds the initial population
          operator:        mutation operator (Zhang: MoveRndRnd, so Relocate("random"))
          r:               smoothing term in standardFitness (Zhang: 0.001)
          alpha:           adaptive penalty strength, in [1,10] (Zhang declares 2 but
                           never uses it; this class does not use it either, only
                           the Fixed version does)
        """

    def __init__(
        self,
        population_size: int = 50,
        crossover_rate: float = 0.6,
        mutation_rate: float = 0.1,
        constructive: Optional[ConstructiveHeuristic] = None,
        operator: Optional[NeighbourhoodOperator] = None,
        r: float = 0.001,
        alpha: int = 2,
    ):
        if population_size < 4:
            raise ValueError("population_size must be >= 4")
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.constructive = constructive or RandomAllocation()
        self.operator = operator or Relocate("random")
        self.r = r
        self.alpha = alpha

        # search state, matching Zhang's fields
        self._best: Optional[Solution] = None    # [ZHANG] currentSol, the best of this generation
        self._worst: Optional[Solution] = None   # [ZHANG] candidateSol, the worst of this generation
        self._avg_f: float = 0.0                 # [ZHANG] avgF
        self._ep: float = 0.0                    # [ZHANG] Ep, the mean absolute deviation of the standard fitness
        self._fp: float = 0.0                    # [ZHANG] feasibleProbability

    # two hooks a subclass can override; this is how the corrected version works

    def _adaptive_fitness(self, solution: Solution) -> float:
        """
                [ZHANG] Corresponds to Solution.getFitnessByAdapterPenalty(feasibleProbability).

                As the class docstring explains, the original is equivalent to returning
                the raw penalty (Gx undeclared, alpha and p unused), so the raw penalty
                is what is returned here.
                """
        return solution.fitness().total

    def _standard_fitness(self, solution: Solution) -> float:
        """
                [ZHANG] Corresponds to standardFitness(): maps fitness onto (0, 1],
                larger being better.

                    a = |f(sol) - f(worst)| + r
                    b = |f(best) - f(worst)| + r
                    return a / b

                The defect in the original, kept here as it is: the numerator takes an
                absolute value and the result is not clamped. When an offspring is worse
                than the worst individual of the generation, |f - f(worst)| grows as it
                gets worse, the standard fitness goes above 1, and the Boltzmann test
                reads it as better than the parent and accepts it unconditionally. The
                worse the offspring, the more readily it is accepted, which is the
                opposite of what improvement 4 intends.
                """
        f = self._adaptive_fitness(solution)
        worst_f = self._adaptive_fitness(self._worst)
        best_f = self._adaptive_fitness(self._best)

        a = abs(f - worst_f) + self.r
        b = abs(best_f - worst_f) + self.r
        return a / b

    # main loop

    def solve(
        self,
        initial_solution: Solution,
        termination: TerminationCriterion,
    ) -> SearchResult:
        """
                [ZHANG] The main loop is GeneticAlgorithmImprove.solve():
                    initialise() -> while(...) { select(); record best; mutation(); cross(); }
                The original calls maintain() at the end of cross(); it is a separate
                fourth step here.
                """
        inst = initial_solution.instance

        # [ZHANG] initialise(): build the population, with currentSol and candidateSol
        # both set to individual 0
        population = self._initialize_population(inst)
        self._best = Solution(list(population[0].allocation), inst)
        self._worst = Solution(list(population[0].allocation), inst)
        self._fp = 0.0

        # best of the initial population, reported as SearchResult.initial_solution
        initial_best = min(population, key=lambda s: s.fitness().total)
        initial_best = Solution(list(initial_best.allocation), inst)

        # global best ([ZHANG] bestSol)
        overall_best = Solution(list(initial_best.allocation), inst)
        best_feasible: Optional[Solution] = None
        best_feasible_penalty = float("inf")

        ctx = SearchContext()
        ctx.start_timer()
        recorder = _ConvergenceRecorder()
        recorder.record(overall_best.fitness().total, force=True)

        while not termination.should_stop(ctx):
            # 1. selection: sort, compute feasibleProbability, copy the best two into the
            #    mating pool, compute Ep and avgF
            population, preparatory = self._select_ranked(population)

            # [ZHANG] track the global best
            if self._best.fitness().total < overall_best.fitness().total:
                overall_best = Solution(list(self._best.allocation), inst)

            best_fit = overall_best.fitness()
            if best_fit.is_feasible and best_fit.total < best_feasible_penalty:
                best_feasible = Solution(list(overall_best.allocation), inst)
                best_feasible_penalty = best_fit.total

            # 2. mutation: a mutant whose standard fitness beats the average joins the
            #    mating pool
            preparatory = self._mutate_iga(population, preparatory)

            # 3. competitive crossover with Boltzmann acceptance
            population = self._crossover_competition(preparatory)

            # 4. elitism
            population = self._maintain_elite_iga(population)

            ctx.update(overall_best.fitness().total)
            # the convergence trace records the solution that would be reported, so it
            # agrees with the results table
            recorder.record(
                best_feasible_penalty if best_feasible is not None
                else overall_best.fitness().total
            )

        final_best = best_feasible if best_feasible is not None else overall_best
        recorder.record(final_best.fitness().total, force=True)

        return SearchResult(
            best_solution=final_best,
            initial_solution=initial_best,
            iterations_run=ctx.iteration,
            elapsed_time=ctx.elapsed_time,
            best_fitness=final_best.fitness(),
            convergence=recorder.values,
            convergence_evals=recorder.evals,
            evaluations_used=budget.evaluations(),
        )

    def _initialize_population(self, instance: Instance) -> list[Solution]:
        """[ZHANG] initialise(): each individual built independently by the constructive heuristic."""
        return [
            self.constructive.construct(instance)
            for _ in range(self.population_size)
        ]

    # 1. rank selection
    def _select_ranked(self, population: list[Solution]) -> tuple:
        """
                [ZHANG] From GeneticAlgorithmImprove.select().

                The order of these steps is the original's and matters:
                  1. count how many of this generation beat the worst individual of the
                     previous one (candidateSol), giving feasibleProbability
                  2. sort by raw penalty, ascending
                  3. set currentSol to the best and candidateSol to the worst
                  4. empty the mating pool and copy the best two into it
                  5. compute avgF and Ep from the new best and worst
                """
        inst = population[0].instance

        # [ZHANG] 1. the threshold is the previous generation's worst, not this one's,
        # so these steps cannot be reordered
        threshold = self._adaptive_fitness(self._worst)
        count = sum(
            1 for sol in population
            if self._adaptive_fitness(sol) < threshold
        )
        self._fp = count / len(population) if population else 0.0

        # [ZHANG] 2. ascending by raw penalty, as sorted by getSolutionFitness
        population.sort(key=lambda sol: sol.fitness().total)

        # [ZHANG] 3. best and worst
        self._best = Solution(list(population[0].allocation), inst)
        self._worst = Solution(list(population[-1].allocation), inst)

        # [ZHANG] 4. mating pool is the best two
        preparatory = [
            Solution(list(population[0].allocation), inst),
            Solution(list(population[1].allocation), inst),
        ]

        # [ZHANG] 5. avgF and Ep
        self._avg_f, self._ep = self._calculate_ep(population)

        return population, preparatory

    def _calculate_ep(self, population: list[Solution]) -> tuple[float, float]:
        """
                [ZHANG] From getStandardDevition().

                avgF is the mean standard fitness over the population.
                Ep is its mean absolute deviation: the original writes
                sqrt((x-avg)^2), which is |x-avg|, not a standard deviation.
                """
        if not population:
            return 0.0, 0.0
        std_fits = [self._standard_fitness(sol) for sol in population]
        avg = sum(std_fits) / len(std_fits)
        ep = sum(abs(sf - avg) for sf in std_fits) / len(std_fits)
        return avg, ep

    # 2. IGA mutation
    def _mutate_iga(
        self,
        population: list[Solution],
        preparatory: list[Solution],
    ) -> list[Solution]:
        """
                [ZHANG] From mutation().

                Every individual makes a move, with no probability test in the original.
                A mutant whose standard fitness is above the population mean avgF joins
                the mating pool as a candidate parent.
                """
        for sol in population:
            mutated, _ = self.operator.apply(sol)
            if self._standard_fitness(mutated) > self._avg_f:
                preparatory.append(mutated)
        return preparatory

    # 3. competitive crossover with Boltzmann acceptance
    def _crossover_competition(self, preparatory: list[Solution]) -> list[Solution]:
        """
                [ZHANG] From cross(), improvements 3 and 4.

                Until the new population is full:
                  1. draw two parents from the mating pool
                  2. cross five times for up to ten offspring (each crossing swaps a
                     segment with probability crossover_rate, and otherwise the
                     offspring is a copy of the parent); each offspring mutates with
                     probability mutation_rate
                  3. sort the offspring by penalty, ascending
                  4. starting from the best, take offspring into the new population as
                     the Boltzmann test allows
                """
        inst = self._best.instance
        new_population: list[Solution] = []
        n_entities = inst.num_entities

        # the mating pool always holds at least two, the best two put there by selection
        if len(preparatory) < 2:
            while len(new_population) < self.population_size:
                new_population.append(Solution(list(self._best.allocation), inst))
            return new_population

        # guard against stalling: Boltzmann may accept no offspring at all, so after
        # several empty rounds the population is filled with the current best. The
        # original has no such guard and loops forever.
        empty_rounds = 0

        while len(new_population) < self.population_size:
            before = len(new_population)

            p1 = random.choice(preparatory)
            p2 = random.choice(preparatory)

            offspring: list[Solution] = []
            for _ in range(5):
                # [ZHANG] position defaults to n, which swaps nothing; a cut point is only
                #         drawn when the crossover_rate test passes
                position = n_entities
                if random.random() < self.crossover_rate:
                    position = random.randint(1, n_entities)

                c1_alloc = p1.allocation[:position] + p2.allocation[position:]
                c2_alloc = p2.allocation[:position] + p1.allocation[position:]

                c1 = Solution(c1_alloc, inst)
                c2 = Solution(c2_alloc, inst)

                # [ZHANG] offspring mutate with probability mutation_rate
                if random.random() < self.mutation_rate:
                    c1, _ = self.operator.apply(c1)
                    c2, _ = self.operator.apply(c2)

                offspring.append(c1)
                offspring.append(c2)

            # [ZHANG] offspring sorted by penalty, ascending
            offspring.sort(key=lambda sol: sol.fitness().total)

            for child in offspring:
                if len(new_population) >= self.population_size:
                    break
                # [ZHANG] offspring with the same fitness as the current best are skipped
                if self._adaptive_fitness(child) == self._adaptive_fitness(self._best):
                    continue
                if self._boltzmann_accept(child):
                    new_population.append(child)

            empty_rounds = empty_rounds + 1 if len(new_population) == before else 0
            if empty_rounds >= 20:
                while len(new_population) < self.population_size:
                    new_population.append(Solution(list(self._best.allocation), inst))
                break

        return new_population

    def _boltzmann_accept(self, child: Solution) -> bool:
        """
                [ZHANG] From canAccept(), improvement 4, which brings simulated
                annealing into the genetic algorithm.

                    Ea = standardFitness(parent, that is, the current best). This is
                         always 1.0, since standardFitness normalises by best and worst.
                    Eb = standardFitness(offspring)
                    Accept outright when Ea <= Eb, that is, the offspring is no worse.
                    Otherwise accept with probability exp(-k * (Ea - Eb) / Ep), where
                    k = Ep + 1 when Ep >= 1 and k = 1 otherwise.
                """
        ea = self._standard_fitness(self._best)   # [ZHANG] always 1.0
        eb = self._standard_fitness(child)

        if ea <= eb:
            return True

        if self._ep < 1e-12:
            return False

        k = self._ep + 1.0 if self._ep >= 1.0 else 1.0
        p_accept = math.exp(-k * (ea - eb) / self._ep)
        return random.random() <= p_accept

    # 4. elitism
    def _maintain_elite_iga(self, population: list[Solution]) -> list[Solution]:
        """
                [ZHANG] From maintain(): find the worst individual and replace it with
                the generation's best, if that is better.
                """
        if not population:
            return population

        worst_idx = 0
        worst_fitness = self._adaptive_fitness(population[0])
        for i, sol in enumerate(population):
            f = self._adaptive_fitness(sol)
            if f > worst_fitness:
                worst_fitness = f
                worst_idx = i

        if worst_fitness > self._adaptive_fitness(self._best):
            population[worst_idx] = Solution(
                list(self._best.allocation), self._best.instance
            )
        return population


# [NEW] the corrected IGA (IGA-Fixed)

class ImprovedGeneticAlgorithmFixed(ImprovedGeneticAlgorithm):
    """
        IGA with the two defects corrected.

        Only the two hooks are overridden. Rank selection, competitive crossover,
        elitism and the shape of the Boltzmann test are inherited unchanged, so the
        difference between the two classes is attributable to these two changes and
        nothing else.

        Correction 1, clamping the normalisation (improvement 4's defect).
            The original a = |f - f(worst)| + r takes an absolute value, so an
            offspring worse than the generation's worst gets a larger a, a standard
            fitness above 1, and unconditional acceptance under the Boltzmann test:
            the worse it is, the more easily it enters the population. Dropping the
            absolute value and clamping to [0, 1] gives

                standard = clamp((f(worst) - f + r) / (f(worst) - f(best) + r), 0, 1)

            so a smaller f (better) is nearer 1, an offspring worse than the worst
            gets 0, and it can only enter on the Boltzmann probability, which is
            what improvement 4 was meant to do.

        Correction 2, actually implementing the adaptive penalty (improvement 1's
        empty shell).
            In the original getFitnessByAdapterPenalty(), Gx is undeclared and
            neither alpha nor feasibleProbability is used, so the function returns
            the raw penalty. What the dissertation describes is a penalty term that
            moves with how feasible the population is:

                Gx = alpha * (1 - feasibleProbability) * hard_violation
                adaptive fitness = raw penalty + Gx

            The fewer individuals in the population that are good enough (the lower
            feasibleProbability), the heavier the extra charge on hard violations,
            which pushes the search towards the feasible region; as the population
            improves the charge relaxes again, letting the search cross infeasible
            ground on the way to something better. This is the usual adaptive
            penalty idea in constrained optimisation, where the penalty strength
            follows the state of the population.

            Note that the form of Gx is a choice made in this project, not Zhang's:
            the original leaves no formula to recover. alpha keeps the default of 2
            from his comment.
        """

    def _adaptive_fitness(self, solution: Solution) -> float:
        """[NEW] Correction 2: the adaptive penalty Gx = alpha * (1 - fp) * hard violation."""
        fit = solution.fitness()
        gx = self.alpha * (1.0 - self._fp) * fit.hard_violation
        return fit.total + gx

    def _standard_fitness(self, solution: Solution) -> float:
        """[NEW] Correction 1: drop the absolute value and clamp to [0, 1]."""
        f = self._adaptive_fitness(solution)
        worst_f = self._adaptive_fitness(self._worst)
        best_f = self._adaptive_fitness(self._best)

        a = (worst_f - f) + self.r
        b = (worst_f - best_f) + self.r
        if b <= 0:
            return 1.0
        return max(0.0, min(1.0, a / b))


# [NEW] ablation variants: the two changes in IGA-Fixed, separated
#
# ImprovedGeneticAlgorithmFixed changes two things at once:
#   (1) the normalisation loses its absolute value and is clamped to [0, 1]
#   (2) the adaptive penalty G(x) = alpha * (1 - feasibleProbability) *
#       hardViolation is introduced
#
# The loss of performance reported in Section 7.4.2 therefore cannot be put down
# to either one. The two variants below each change one thing, and with IGA and
# IGA-Fixed they form a 2x2 factorial design:
#
#            normalisation   adaptive penalty
#   IGA        original          no
#   NormOnly   clamped           no
#   PenOnly    original          yes
#   Fixed      clamped           yes
#
# Each variant overrides one method and inherits everything else, so the
# differences are cleanly attributable.
#
# One point of semantics that the dissertation has to state: _adaptive_fitness
# is not used only in the Boltzmann normalisation. _select_ranked uses it to
# compute feasibleProbability, _crossover_competition uses it to skip duplicate
# offspring, and _maintain_elite_iga uses it to choose who gets replaced. That
# matches Zhang's own semantics, since getFitnessByAdapterPenalty is used
# throughout his code as well, but it means PenOnly measures the effect of using
# the adaptive penalty as the global fitness measure, not the effect of using it
# in the acceptance test alone.


class IGANormalisationOnly(ImprovedGeneticAlgorithm):
    """
        [NEW] Ablation one: correct the normalisation only, with no adaptive
        penalty.

        _standard_fitness is overridden to drop the absolute value and clamp to
        [0, 1]. _adaptive_fitness is inherited from ImprovedGeneticAlgorithm and
        still returns the raw penalty, so there is no G(x) term in this class at
        all.

        Differs from ImprovedGeneticAlgorithm in the normalisation only.
        Differs from ImprovedGeneticAlgorithmFixed in lacking the adaptive penalty.
        """

    def _standard_fitness(self, solution: Solution) -> float:
        f = self._adaptive_fitness(solution)          # inherited: the raw penalty
        worst_f = self._adaptive_fitness(self._worst)
        best_f = self._adaptive_fitness(self._best)

        a = (worst_f - f) + self.r
        b = (worst_f - best_f) + self.r
        if b <= 0:
            return 1.0
        return max(0.0, min(1.0, a / b))


class IGAAdaptivePenaltyOnly(ImprovedGeneticAlgorithm):
    """
        [NEW] Ablation two: introduce the adaptive penalty only, keeping the
        original's defective normalisation.

        _adaptive_fitness is overridden to add G(x). _standard_fitness is inherited
        from ImprovedGeneticAlgorithm and still uses the absolute value with no
        clamp, so the defect where an offspring worse than the generation's worst is
        accepted unconditionally is still present here.

        Differs from ImprovedGeneticAlgorithm in the adaptive penalty only.
        Differs from ImprovedGeneticAlgorithmFixed in lacking the normalisation fix.
        """

    def _adaptive_fitness(self, solution: Solution) -> float:
        fit = solution.fitness()
        gx = self.alpha * (1.0 - self._fp) * fit.hard_violation
        return fit.total + gx
