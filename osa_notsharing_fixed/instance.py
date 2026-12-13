"""
osa/instance.py: the data model.

The foundation of the library. It defines what a problem looks like (Entity,
Room and Constraint), what an answer looks like (Solution, an allocation array)
and how an answer is scored (Solution.fitness()). Everything in fitness.py,
constructive.py, neighbourhood.py and the rest is built on top of it.

The domain model follows Zhang's Java classes, written here with Python
dataclasses.

Attribution:
  [SAXENA]  the logic is reused from Saxena's Python code
  [ZHANG]   the design follows Zhang's Java code
  [NEW]     the Python adaptation
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
from collections import Counter

from . import budget


# [ZHANG] the domain model, after Entity / Room / Constraint
# [NEW]   Python dataclasses rather than Java getters and setters

@dataclass
class Entity:
    """
        Something that has to be given a room: a member of staff, a piece of
        equipment, a group, and so on. The problem calls them all entities.

        [ZHANG] After Entity.java, with id, group and space.
        [NEW]   A dataclass, with snake_case field names.
        """
    id: int
    group_id: int       # the group it belongs to; entities in one group often share constraints
    space: float        # how much space it takes, in whatever unit the instance uses


@dataclass
class Room:
    """
        A room an entity can be put in.

        [ZHANG] After Room.java.
        [NEW]   A dataclass.
        """
    id: int
    floor: int                      # which floor, needed by NEARBY and AWAYFROM
    capacity: float                 # how much the room holds
    adjacent_rooms: list[int] = field(default_factory=list)
    # adjacent_rooms: ids of the neighbouring rooms.
    # [SAXENA] Saxena's parser puts the room's own id first in this list, which
    #          means a room counts as adjacent to itself when ADJACENCY is checked.


@dataclass
class Constraint:
    """
        One constraint: a relation that must hold between an entity and a room, or
        between two entities.

        [ZHANG]  After Constraint.java, with id, type, hard, subject and target.
        [SAXENA] The type names and penalty values are from get_constraint_name and
                 get_constraint_penalty.
        """

    id: int
    type: int          # 0-9; see TYPE_NAMES below
    is_hard: bool      # True for a hard constraint, False for a soft one
    subject: int       # meaning depends on the type; see below
    target: int        # meaning depends on the type; see below

    # [SAXENA] the names and penalty values below are Saxena's
    TYPE_NAMES: dict[int, str] = field(default=None, repr=False, init=False)

    # soft penalties; every hard constraint costs 500
    _SOFT_PENALTIES: dict[int, float] = field(default=None, repr=False, init=False)

    def __post_init__(self):
        """[SAXENA] From get_constraint_penalty()."""
        self.TYPE_NAMES = {
            0: "ALLOCATION",
            1: "NONALLOCATION",
            2: "ONE_OF",
            3: "CAPACITY",
            4: "SAMEROOM",
            5: "NOTSAMEROOM",
            6: "NOTSHARING",
            7: "ADJACENCY",
            8: "NEARBY",
            9: "AWAYFROM",
            -1: "UNUSED",
        }
        self._SOFT_PENALTIES = {
            0: 20, 1: 10, 2: 10, 3: 10, 4: 10,
            5: 10, 6: 50, 7: 10, 8: 10, 9: 10,
        }

    @property
    def type_name(self) -> str:
        """The type name, for example 'ALLOCATION' or 'CAPACITY'."""
        return self.TYPE_NAMES.get(self.type, "UNKNOWN")

    @property
    def penalty(self) -> float:
        """
                What violating this constraint costs.
                [SAXENA] Saxena's rule: 500 for a hard constraint, 10, 20 or 50 for a
                soft one depending on type.
                """
        if self.is_hard:
            return 500.0
        return float(self._SOFT_PENALTIES.get(self.type, 10))


# [ZHANG] Instance, after Instance.java: one complete problem instance
# [SAXENA] the parsing inside from_file() is the file reading at the top of each
# of Saxena's scripts

class Instance:
    """
        A complete problem instance: its entities, rooms and constraints.

        [ZHANG] After Instance.java, holding the three collections and doing the
                buildPreliminaryRelations style of setup.
        [SAXENA] The parsing in from_file() comes from Input.py and Example.py.
        [NEW]   The Python implementation, as a class method.
        """

    def __init__(
        self,
        entities: list[Entity],
        rooms: list[Room],
        constraints: list[Constraint],
        name: str = "",
    ):
        self.entities = entities
        self.rooms = rooms
        self.constraints = constraints
        self.name = name

        # sizes, so that len() is not needed everywhere
        self.num_entities = len(entities)
        self.num_rooms = len(rooms)
        self.num_constraints = len(constraints)
        self.num_hard_constraints = sum(1 for c in constraints if c.is_hard)
        self.num_soft_constraints = self.num_constraints - self.num_hard_constraints

        # [SAXENA] lookup tables by id
        self._entity_by_id: dict[int, Entity] = {e.id: e for e in entities}
        self._room_by_id: dict[int, Room] = {r.id: r for r in rooms}
        self._constraint_by_id: dict[int, Constraint] = {c.id: c for c in constraints}

        # [SAXENA] entity sizes as an array, for vectorised arithmetic
        self._entity_spaces: np.ndarray = np.array([e.space for e in entities], dtype=float)

        # used often enough to be worth storing
        self.num_floors: int = max((r.floor for r in rooms), default=0) + 1

    # lookup by id
    def get_entity(self, entity_id: int) -> Entity:
        """The entity with this id."""
        return self._entity_by_id[entity_id]

    def get_room(self, room_id: int) -> Room:
        """The room with this id."""
        return self._room_by_id[room_id]

    def get_constraint(self, constraint_id: int) -> Constraint:
        """The constraint with this id."""
        return self._constraint_by_id[constraint_id]

    # bulk access, for the fitness calculation
    def get_entity_space(self, entity_id: int) -> float:
        """The space an entity takes. Faster than entity.space, being an array lookup."""
        return self._entity_spaces[entity_id]

    # [SAXENA] loading an instance from file. The parsing is Saxena's, from
    # Input.py and the top of Example.py. What changed: globals became a class
    # method, and the DataFrame became dataclass objects.

    @classmethod
    def from_file(cls, path: str) -> "Instance":
        """
                Load a problem from a plain-text instance file.

                [SAXENA] The reading and parsing are from Input.py, lines 20-45, and
                        the constraint names and penalties from get_constraint_name and
                        get_constraint_penalty in Example.py.
                [NEW]   The list to object conversion, done here with plain lists
                        rather than pandas.
                """
        file_path = Path(path)

        # first pass: read line by line, sorting lines into sections
        # [SAXENA] the sectioning is exactly Saxena's
        current_section: Optional[str] = None
        entities_raw: list[list[str]] = []
        rooms_raw: list[list[str]] = []
        constraints_raw: list[list[str]] = []

        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()

                # skip blank lines
                if not line:
                    continue

                # section headings
                if line == "ENTITIES":
                    current_section = "entities"
                    continue
                elif line == "ROOMS":
                    current_section = "rooms"
                    continue
                elif line == "CONSTRAINTS":
                    current_section = "constraints"
                    continue

                # collect into the current section
                data_row = line.split()
                if current_section == "entities":
                    entities_raw.append(data_row)
                elif current_section == "rooms":
                    # [SAXENA] this unusual list construction is Saxena's:
                    # rooms_data.append(data_row[:4] + [data_row[:1] + data_row[4:]])
                    # The first four columns are the room's own attributes; the fifth is a list
                    # whose first element is the room's own id followed by the adjacent room ids.
                    rooms_raw.append(
                        data_row[:4] + [data_row[:1] + data_row[4:]]
                    )
                elif current_section == "constraints":
                    constraints_raw.append(data_row)

        # second pass: build the entities
        # [SAXENA] the columns are Saxena's: id, groupid, space
        entities = []
        for row in entities_raw:
            entities.append(Entity(
                id=int(row[0]),
                group_id=int(row[1]),
                space=float(row[2]),
            ))

        # third pass: build the rooms
        # [SAXENA] the columns are Saxena's: id, floor, space, no_of_adjacent_rooms,
        # adjacency_list, where element 0 of the adjacency list is the room's own id
        rooms = []
        for row in rooms_raw:
            rooms.append(Room(
                id=int(row[0]),
                floor=int(row[1]),
                capacity=float(row[2]),
                adjacent_rooms=[int(x) for x in row[4]],
            ))

        # fourth pass: build the constraints
        # [SAXENA] the columns are Saxena's: id, type, hardness, subject, target,
        # with hardness 0 soft and 1 hard
        constraints = []
        for row in constraints_raw:
            constraints.append(Constraint(
                id=int(row[0]),
                type=int(row[1]),
                is_hard=(int(row[2]) == 1),
                subject=int(row[3]),
                target=int(row[4]),
            ))

        # fifth pass: build the Instance
        return cls(
            entities=entities,
            rooms=rooms,
            constraints=constraints,
            name=file_path.stem,  # the file name without path or extension names the instance
        )

    def __repr__(self) -> str:
        return (
            f"Instance(name='{self.name}', "
            f"entities={self.num_entities}, "
            f"rooms={self.num_rooms}, "
            f"constraints={self.num_constraints} "
            f"({self.num_hard_constraints} hard + {self.num_soft_constraints} soft))"
        )


# [SAXENA] Fitness: the score of a solution, from calc_penalty_spacemisuse and
# calc_penalty_cstrviol

@dataclass
class Fitness:
    """
        How good a solution is.

        [SAXENA] The three-way split follows Output.py:
                output_allocated_rooms_spacemisuse() gives space_misuse and
                output_constraints_violation() gives the soft and hard totals.
        [NEW]   A dataclass, with is_feasible added.
        """
    total: float
    space_misuse: float
    soft_violation: float
    hard_violation: float

    @property
    def is_feasible(self) -> bool:
        """Feasible when every hard constraint is satisfied."""
        return self.hard_violation == 0.0


# [ZHANG] Solution, after Solution.java
# [SAXENA] the arithmetic in fitness() is from the calc_penalty_* functions

class Solution:
    """
        One allocation.

        [SAXENA] The representation is Saxena's: an int array as long as the number
        of entities, with solution[entity_id] = room_id and -2 for an entity that
        has not been placed.

        [ZHANG] The class follows Solution.java, holding the allocation and a
                reference to the instance, with fitness() delegated.
        """

    # placeholder for an unallocated entity [SAXENA] from np.full(len(entities_df), -2)
    UNALLOCATED: int = -2

    def __init__(self, allocation: list[int], instance: Instance):
        """
                allocation: a list as long as the number of entities, where
                            allocation[i] is the room entity i is in, and -2 means it
                            has not been placed
                instance: the problem this solves
                """
        if len(allocation) != instance.num_entities:
            raise ValueError(
                f"allocation has {len(allocation)} entries but the instance has {instance.num_entities} entities"
            )
        self.allocation = list(allocation)  # a copy, so the caller cannot change it underneath us
        self.instance = instance
        # cached, so repeated calls do not recompute
        self._cached_fitness: Optional[Fitness] = None

    def copy(self) -> "Solution":
        """A deep copy, for trying a move and backing out of it. [SAXENA] from allocation.copy()"""
        new_sol = Solution(list(self.allocation), self.instance)
        return new_sol

    # [SAXENA] the fitness calculation. All the arithmetic below is Saxena's.

    def fitness(self) -> Fitness:
        """
                Total penalty: space misuse plus constraint violations. The result is
                cached, so calling this again on an unchanged solution costs nothing.
                """
        if self._cached_fitness is not None:
            return self._cached_fitness

        # [NEW] count one real evaluation. A cache hit does not count, which is what
        # makes the budget comparison fair.
        budget.count_evaluation()

        space_misuse = self._calc_space_misuse()
        soft_violation, hard_violation = self._calc_constraint_violations()

        self._cached_fitness = Fitness(
            total=space_misuse + soft_violation + hard_violation,
            space_misuse=space_misuse,
            soft_violation=soft_violation,
            hard_violation=hard_violation,
        )
        return self._cached_fitness

    def _calc_space_misuse(self) -> float:
        """
                The space misuse penalty.

                [SAXENA] From calc_penalty_spacemisuse:
                        - for each room, max(2*(used - capacity), capacity - used)
                        - overuse costs twice what waste costs
                        - an empty room still costs, since used is 0 and the whole
                          capacity is wasted

                Saxena's scripts differ slightly over whether empty rooms are counted.
                The fuller version is used here, matching IIARnd_Rnd.py: every room is
                visited, empty ones included.
                """
        # [SAXENA] room id to space used
        room_usage: dict[int, float] = {r.id: 0.0 for r in self.instance.rooms}

        for entity_id, room_id in enumerate(self.allocation):
            if room_id != self.UNALLOCATED:
                room_usage[room_id] += self.instance.get_entity_space(entity_id)

        # [SAXENA] the formula
        total = 0.0
        for room in self.instance.rooms:
            used = room_usage[room.id]
            # max(2*(used - capacity), capacity - used)
            overuse = 2.0 * (used - room.capacity)
            underuse = room.capacity - used
            total += max(overuse, underuse)
        return total

    def _calc_constraint_violations(self) -> tuple[float, float]:
        """
                Constraint violation penalty, as (soft total, hard total).

                [SAXENA] The checks come from calc_penalty_cstrviol. The fullest
                        version is used, covering all ten types.

                The types are:
                0  ALLOCATION    entity (subject) must be in room (target)
                1  NONALLOCATION entity (subject) must not be in room (target)
                2  ONE_OF        not used, never penalised
                3  CAPACITY      room (subject) must not be over capacity
                4  SAMEROOM      subject and target must share a room
                5  NOTSAMEROOM   subject and target must not share a room
                6  NOTSHARING    subject must have its room to itself
                7  ADJACENCY     subject must be in a room adjacent to target's
                8  NEARBY        subject and target must be on the same floor
                9  AWAYFROM      subject and target must be on different floors
                """
        soft_total = 0.0
        hard_total = 0.0

        # things worth computing once
        alloc = self.allocation

        # [SAXENA] for NOTSHARING: how many entities are in each room.
        # rooms_used_once holds the rooms with at most one occupant, so an entity whose
        # room is in that set has it to itself.
        # [NEW] a Counter rather than np.unique. The result is identical, the
        #       unallocated -2 included in the count either way, and this runs every
        #       iteration, where Counter is noticeably faster.
        _counts = Counter(alloc)
        rooms_used_once = {room for room, n in _counts.items() if n == 1}

        for c in self.instance.constraints:
            violated = False

            # type 0: ALLOCATION
            # [SAXENA] subject must be in the target room
            if c.type == 0:
                if alloc[c.subject] != c.target:
                    violated = True

            # type 1: NONALLOCATION
            # [SAXENA] subject must not be in the target room
            elif c.type == 1:
                if alloc[c.subject] == c.target:
                    violated = True

            # type 2: ONE_OF, not used
            elif c.type == 2:
                pass  # never violated

            # type 3: CAPACITY
            # [SAXENA] subject is a room id; check whether it is over capacity
            elif c.type == 3:
                # total space of the entities in the subject room
                used = 0.0
                for entity_id, room_id in enumerate(alloc):
                    if room_id == c.subject and room_id != self.UNALLOCATED:
                        used += self.instance.get_entity_space(entity_id)
                if used > self.instance.get_room(c.subject).capacity:
                    violated = True

            # type 4: SAMEROOM
            # [SAXENA] subject and target must share a room
            elif c.type == 4:
                if alloc[c.subject] != alloc[c.target]:
                    violated = True

            # type 5: NOTSAMEROOM
            # [SAXENA] subject and target must not share a room
            elif c.type == 5:
                if alloc[c.subject] == alloc[c.target]:
                    violated = True

            # type 6: NOTSHARING
            # [SAXENA] subject must have its room to itself
            elif c.type == 6:
                if alloc[c.subject] not in rooms_used_once:
                    violated = True

            # type 7: ADJACENCY
            # [SAXENA] subject must be in the adjacency list of target's room.
            # Since the parser puts a room's own id first in adjacent_rooms, the same room
            # counts as adjacent.
            elif c.type == 7:
                if alloc[c.subject] == self.UNALLOCATED or alloc[c.target] == self.UNALLOCATED:
                    violated = True
                else:
                    target_room = self.instance.get_room(alloc[c.target])
                    if alloc[c.subject] not in target_room.adjacent_rooms:
                        violated = True

            # type 8: NEARBY
            # [SAXENA] subject and target must be on the same floor
            elif c.type == 8:
                if alloc[c.subject] == self.UNALLOCATED or alloc[c.target] == self.UNALLOCATED:
                    violated = True
                else:
                    floor_s = self.instance.get_room(alloc[c.subject]).floor
                    floor_t = self.instance.get_room(alloc[c.target]).floor
                    if floor_s != floor_t:
                        violated = True

            # type 9: AWAYFROM
            # [SAXENA] subject and target must be on different floors
            elif c.type == 9:
                if alloc[c.subject] == self.UNALLOCATED or alloc[c.target] == self.UNALLOCATED:
                    violated = True
                else:
                    floor_s = self.instance.get_room(alloc[c.subject]).floor
                    floor_t = self.instance.get_room(alloc[c.target]).floor
                    if floor_s == floor_t:
                        violated = True

            # accumulate
            if violated:
                if c.is_hard:
                    hard_total += c.penalty
                else:
                    soft_total += c.penalty

        return soft_total, hard_total

    def invalidate_cache(self):
        """Drop the cached fitness. Call after changing the allocation."""
        self._cached_fitness = None

    # convenience properties
    @property
    def num_entities(self) -> int:
        return self.instance.num_entities

    @property
    def num_rooms(self) -> int:
        return self.instance.num_rooms

    def __repr__(self) -> str:
        allocated = sum(1 for r in self.allocation if r != self.UNALLOCATED)
        return f"Solution({allocated}/{self.num_entities} allocated)"
