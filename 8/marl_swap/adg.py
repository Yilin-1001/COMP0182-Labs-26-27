"""Action dependency graph for executing a CBS plan (SPEC §4.3, PLAN §3.6).

After Hönig et al., "Persistent and Robust Execution of MAPF Schedules in Warehouses"
(IEEE RA-L 2019), with the vertex rule widened to the robots' footprint:

- Type 1: a robot's moves run in plan order.
- Cross-robot: robot j's move at step t_l and robot i's move at step t_k > t_l. If j's
  move starts within min_sep of i's swept segment, j must finish (have left its start)
  before i may begin.
- Same step: two moves the executor must order (executor_core.classify_pair) get an
  edge in their unique safe order.
- Parked robots: paths are padded with the final cell, so a robot at its goal is a
  standing obstacle for every later step of the plan check (validity.plan_violation).

Waits are not nodes; only the step numbers of moves matter. Cross-robot edges always go
forward in time, so a cycle can only come from same-step orderings; from_paths raises
AdgCycle if there is one.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

from marl_swap.executor_core import classify_pair
from marl_swap.geometry import EPS, point_segment_distance
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Cell, Move


class AdgCycle(RuntimeError):
    """The plan cannot be dispatched: its dependencies form a cycle."""


@dataclass(frozen=True)
class AdgNode:
    robot: str
    index: int    # the robot's k-th move, waits removed
    step: int     # arrival step t in the CBS plan: the move is path[t - 1] -> path[t]
    move: Move


def plan_moves(paths: dict[str, list[Cell]]) -> dict[str, list[AdgNode]]:
    """Each robot's moves in order, waits removed."""
    nodes = {}
    for robot, path in sorted(paths.items()):
        moves = []
        for t in range(1, len(path)):
            if path[t] != path[t - 1]:
                moves.append(AdgNode(robot, len(moves), t, Move(tuple(path[t - 1]), tuple(path[t]))))
        nodes[robot] = moves
    return nodes


class Adg:
    def __init__(self, nodes: list[AdgNode], edges: set[tuple[AdgNode, AdgNode]]):
        self.nodes, self.edges = nodes, edges
        self.predecessors: dict[AdgNode, set[AdgNode]] = {n: set() for n in nodes}
        for before, after in edges:
            self.predecessors[after].add(before)
        self.by_robot: dict[str, list[AdgNode]] = defaultdict(list)
        for node in nodes:
            self.by_robot[node.robot].append(node)
        for moves in self.by_robot.values():
            moves.sort(key=lambda n: n.index)
        self._check_acyclic()

    @classmethod
    def from_paths(cls, grid: ArenaGrid, paths: dict[str, list[Cell]]) -> Adg:
        per_robot = plan_moves(paths)
        nodes = [n for moves in per_robot.values() for n in moves]
        edges: set[tuple[AdgNode, AdgNode]] = set()
        for moves in per_robot.values():                          # Type 1
            edges.update(zip(moves, moves[1:]))
        limit = grid.meta.min_sep - EPS
        for i, j in itertools.permutations(per_robot, 2):
            for later in per_robot[i]:
                a, b = grid.center(later.move.source), grid.center(later.move.target)
                for earlier in per_robot[j]:
                    if earlier.step >= later.step:
                        break
                    if point_segment_distance(grid.center(earlier.move.source), a, b) < limit:
                        edges.add((earlier, later))               # j leaves before i starts
        for i, j in itertools.combinations(sorted(per_robot), 2):  # same step
            steps_j = {n.step: n for n in per_robot[j]}
            for first in per_robot[i]:
                second = steps_j.get(first.step)
                if second is None:
                    continue
                order = classify_pair(first.move, second.move, grid.meta.cell_m, grid.meta.min_sep)
                if order == "first_then_second":
                    edges.add((first, second))
                elif order == "second_then_first":
                    edges.add((second, first))
        return cls(nodes, edges)

    def ready(self, done: set[AdgNode]) -> list[AdgNode]:
        """Each robot's next undone move whose predecessors are all done, by (step, robot)."""
        out = []
        for moves in self.by_robot.values():
            pending = next((n for n in moves if n not in done), None)
            if pending is not None and self.predecessors[pending] <= done:
                out.append(pending)
        return sorted(out, key=lambda n: (n.step, n.robot))

    def dispatchable(self, done: set[AdgNode], free: set[str]) -> list[AdgNode]:
        """The next moves of the `free` robots that may start together this tick: every
        predecessor is done, or is a same-step move starting with it (the executor runs
        such a pair in its safe order within the tick, executor_core.classify_pair)."""
        chosen = set()
        for robot in free:
            pending = next((n for n in self.by_robot.get(robot, ()) if n not in done), None)
            if pending is not None:
                chosen.add(pending)
        changed = True
        while changed:
            changed = False
            for node in list(chosen):
                if any(p not in done and not (p in chosen and p.step == node.step)
                       for p in self.predecessors[node]):
                    chosen.discard(node)
                    changed = True
        return sorted(chosen, key=lambda n: (n.step, n.robot))

    def finished(self, done: set[AdgNode]) -> bool:
        return all(n in done for n in self.nodes)

    def _check_acyclic(self) -> None:
        indegree = {n: len(p) for n, p in self.predecessors.items()}
        successors: dict[AdgNode, list[AdgNode]] = defaultdict(list)
        for before, after in self.edges:
            successors[before].append(after)
        queue = [n for n, d in indegree.items() if d == 0]
        seen = 0
        while queue:
            node = queue.pop()
            seen += 1
            for nxt in successors[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if seen != len(self.nodes):
            stuck = sorted((n.robot, n.index, n.step) for n, d in indegree.items() if d > 0)
            raise AdgCycle(f"dependency cycle among {stuck}")
