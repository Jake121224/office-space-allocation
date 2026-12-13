"""
osa/reporting.py: result output.

Saxena's output_file() and the other output routines, gathered into a Reporter
class.

[SAXENA] The output format is taken unchanged from output_file() in Output.py
         and Example.py.
[NEW]    Wrapping it as a class, and the summary string.
"""

from pathlib import Path
from typing import Optional

from .instance import Instance, Solution
from .fitness import FitnessCalculator, constraint_details
from .metaheuristics import SearchResult


class Reporter:
    """
        Writes search results out.

        [SAXENA] Format from output_file() in Output.py and the output section of
                Example.py. The layout stays compatible with the original
                output.txt: a TSV table followed by a statistical summary.
        """

    @staticmethod
    def to_file(
        result: SearchResult,
        path: str = "output.txt",
        instance_name: Optional[str] = None,
    ):
        """
                Write the search result to a text file.

                [SAXENA] Format from Output.py output_file(), lines 156-187. The file
                        holds the allocation table, the penalty breakdown and the
                        constraint violations.

                Parameters:
                  result: the search result
                  path: where to write
                  instance_name: optional, used in the heading
                """
        sol = result.best_solution
        inst = sol.instance
        fit = sol.fitness()

        name = instance_name or inst.name or "unknown"

        with open(path, "w", encoding="utf-8") as f:
            # [SAXENA] heading
            f.write(f"# Office Space Allocation: Results\n")
            f.write(f"# Instance: {name}\n")
            f.write(f"# Iterations: {result.iterations_run}\n")
            f.write(f"# Elapsed time: {result.elapsed_time:.2f}s\n")
            f.write(f"\n")

            # [SAXENA] allocation table, TSV, as in the original
            f.write("entities\trooms\n")
            for entity_id, room_id in enumerate(sol.allocation):
                f.write(f"{entity_id}\t{room_id}\n")
            f.write("\n")

            # [SAXENA] penalty breakdown
            f.write(f"Iteration: {result.iterations_run}\n")
            f.write(f"Total Penalty: {fit.total}\n")
            f.write(f"Space Misuse Penalty: {fit.space_misuse}\n")
            f.write(f"Soft Constraint Violation Penalty: {fit.soft_violation}\n")
            f.write(
                f"No. of hard constraints violated: "
                f"{fit.hard_violation / 500.0:.1f}\n"
            )
            f.write("\n")

            # [SAXENA] room usage
            f.write("room id\tspace used\tspace left\n")
            room_usage = _get_room_usage(sol)
            for room in inst.rooms:
                used = room_usage.get(room.id, 0.0)
                left = room.capacity - used
                f.write(f"{room.id}\t{used}\t{left}\n")
            f.write("\n")

            # [SAXENA] constraint violations
            f.write("constraint id\tstatus\n")
            details = constraint_details(sol)
            for d in details:
                status = "violated" if d["violated"] else "satisfied"
                f.write(f"{d['id']}\t{status}\n")

    @staticmethod
    def summary(result: SearchResult) -> str:
        """
                A short human-readable summary of the result.

                [NEW] Convenience output, not in Saxena's version.
                """
        fit = result.best_solution.fitness()
        feasible = "✅ feasible" if fit.is_feasible else "❌ infeasible"

        lines = [
            f"Search completed in {result.iterations_run} iterations "
            f"({result.elapsed_time:.2f}s)",
            f"Best fitness: {fit.total:.4f} {feasible}",
            f"  Space misuse:    {fit.space_misuse:12.4f}",
            f"  Soft violations: {fit.soft_violation:12.4f}",
            f"  Hard violations: {fit.hard_violation:12.4f}",
        ]
        return "\n".join(lines)

    @staticmethod
    def convergence_plot_data(result: SearchResult) -> list[float]:
        """
                The convergence trace: best penalty after each iteration.

                [NEW] Used for the convergence plots.
                """
        return result.convergence


# [SAXENA] helpers

def _get_room_usage(solution: Solution) -> dict[int, float]:
    """
        Space used in each room.

        [SAXENA] From Output.py output_allocated_rooms_spacemisuse().
        """
    usage: dict[int, float] = {}
    for entity_id, room_id in enumerate(solution.allocation):
        if room_id == Solution.UNALLOCATED:
            continue
        space = solution.instance.get_entity_space(entity_id)
        usage[room_id] = usage.get(room_id, 0.0) + space
    return usage
