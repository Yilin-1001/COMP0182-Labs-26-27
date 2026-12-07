"""Adapt your Lab 6 A* planner to include time and waiting."""

from __future__ import annotations

from typing import TYPE_CHECKING

from exercises.supplied.constraints import (
    EdgeConstraint,
    VertexConstraint,
    checked_timed_constraints,
)
from exercises.supplied.grid import Cell, checked_grid, require_cell

if TYPE_CHECKING:
    from nav2_msgs.msg import Costmap


def space_time_a_star(
    *,
    nav2_cost_map: Costmap,
    start_point: Cell,
    goal_point: Cell,
    vertex_constraints: tuple[VertexConstraint, ...] = (),
    edge_constraints: tuple[EdgeConstraint, ...] = (),
) -> list[Cell]:
    """Adapt your Lab 6 A* to plan a route for one robot that can move or wait.

    Imagine a corridor A -- B -- C. Your robot starts at A at step 0.
    Another robot will occupy B at step 1, so [A, B, C] would cause a
    collision. A valid route is [A, A, B, C]. Your robot waits at A for
    one step, enters B at step 2 and reaches C at step 3.

    In Lab 6 you kept the best cost for each cell. That would discard the
    wait at A. Here, (A, 0) and (A, 1) are different search states because
    moving to B is legal on the second visit.

    CBS gives you the constraints for this robot. A vertex constraint
    forbids occupying a cell at a given step, as with B at step 1 above.
    An edge constraint forbids a particular move at its arrival step.
    For example, blocking B to A at step 2 still allows A to B at step 2.
    Blocking A to A at a step forbids waiting there on that step.

    Find the route with the fewest steps. Moving one cell, even diagonally,
    takes one step. Waiting also takes one step. Between equally short
    routes, choose the one with the lowest total cell cost. Start the sum
    at zero. After each move or wait, add the cost of the cell the robot
    now occupies. Return [] if there is no valid route.
    """
    grid = checked_grid(nav2_cost_map)
    require_cell(start_point)
    require_cell(goal_point)
    vertices, edges = checked_timed_constraints(
        grid, vertex_constraints, edge_constraints
    )
    if not grid.passable(start_point) or not grid.passable(goal_point):
        return []
    if VertexConstraint(start_point, 0) in vertices:
        return []

    import heapq

    # use (cell, step) in your Lab 6 queue, best costs and predecessors
    # A state is (cell, step). Every move or wait takes exactly one step, so
    # a state's step count *is* its g in steps; only the summed cell cost can
    # differ between two ways of reaching the same state.
    State = tuple[Cell, int]
    start_state: State = (start_point, 0)
    best_cost: dict[State, int] = {start_state: 0}
    came_from: dict[State, State] = {}
    closed: set[State] = set()

    # choose a heuristic that never overestimates the steps left to the goal
    # step_distance ignores obstacles (Chebyshev with diagonals, Manhattan
    # without), so it is a lower bound on the steps still needed.
    def heuristic(cell: Cell) -> int:
        return grid.step_distance(cell, goal_point)

    # Queue entries: (step + heuristic, summed cost, step, cell). Tuples sort
    # lexicographically: fewest total steps first, then the cheaper route.
    open_heap = [(heuristic(start_point), 0, 0, start_point)]

    # try each cell in grid.neighbours(cell) and a wait at the current cell
    # check both kinds of constraint at the arrival step
    # after the last constraint, a route can reach the goal without revisiting cells
    # search through last_constraint_step + grid.free_count - 1, using 0 for
    # last_constraint_step if there are no constraints
    steps = [item.step for item in vertices] + [item.step for item in edges]
    last_constraint_step = max(steps, default=0)
    max_step = last_constraint_step + grid.free_count - 1

    # the robot stays at its final goal, so check that every later wait is legal
    def can_park(step: int) -> bool:
        """Can the robot stay at the goal forever after arriving at ``step``?"""
        for item in vertices:
            if item.cell == goal_point and item.step > step:
                return False
        for item in edges:
            if (
                item.source == goal_point
                and item.target == goal_point
                and item.step > step
            ):
                return False
        return True

    while open_heap:
        _, cost, step, cell = heapq.heappop(open_heap)
        state = (cell, step)
        if state in closed:
            continue  # stale entry: already expanded more cheaply
        closed.add(state)

        if cell == goal_point and can_park(step):
            # follow the predecessors back and return the cells in order, including waits
            route = [cell]
            while state in came_from:
                state = came_from[state]
                route.append(state[0])
            route.reverse()
            return route

        if step >= max_step:
            continue  # beyond the search limit: do not expand further

        arrival = step + 1
        # neighbours first, then waiting in place (same cell, next step)
        for target in [*grid.neighbours(cell), cell]:
            if VertexConstraint(target, arrival) in vertices:
                continue
            if EdgeConstraint(cell, target, arrival) in edges:
                continue
            next_state = (target, arrival)
            if next_state in closed:
                continue
            new_cost = cost + grid.cost(target)
            if next_state not in best_cost or new_cost < best_cost[next_state]:
                best_cost[next_state] = new_cost
                came_from[next_state] = state
                heapq.heappush(
                    open_heap,
                    (arrival + heuristic(target), new_cost, arrival, target),
                )

    # the queue emptied (or every state hit the limit): no valid route
    return []
