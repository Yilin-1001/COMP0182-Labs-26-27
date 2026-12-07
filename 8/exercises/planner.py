"""Spatial A* for Nav2. For Task 2, complete space_time_a_star in exercises/space_time_astar.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nav2_msgs.msg import Costmap


def a_star_impl(
    *,
    nav2_cost_map: Costmap,
    start_point: tuple[int, int],
    goal_point: tuple[int, int],
) -> list[tuple[int, int]]:
    """Find a route across Nav2's current global costmap.

    Inputs:
        ``nav2_cost_map`` is the live Nav2 global costmap.
        ``start_point`` and ``goal_point`` are (column, row) cell indices.
        The adapter validates the map and endpoints before calling A*.
        Assume a well-formed map and in-bounds, traversable endpoints.

    Grid layout:
        ``metadata.size_x`` and ``metadata.size_y`` give its width and height.
        ``data[row * metadata.size_x + column]`` gives one cell's cost.
        Keep both indices within the grid.

    Costs:
        0 is free; 1–252 increase nearer obstacles. Nav2 uses 253 for the
        inflated obstacle boundary, 254 for an obstacle and 255 for unknown
        space. Do not enter cells with costs 253–255.
        Minimise steps first, then the sum of entered-cell costs
        (excluding the start cell) among equally short routes.

    Return:
        A path of (column, row) cells joined by horizontal or vertical moves,
        including the start and goal.
        Return [] if no route exists; [start_point] if start equals goal.
    """
    import heapq

    width = nav2_cost_map.metadata.size_x
    height = nav2_cost_map.metadata.size_y
    data = nav2_cost_map.data
    start = (int(start_point[0]), int(start_point[1]))
    goal = (int(goal_point[0]), int(goal_point[1]))

    # trivial case required by the contract: a one-cell route
    if start == goal:
        return [start]

    def cost_of(cell: tuple[int, int]) -> int:
        # nav2 stores the grid row by row: index = row * width + column
        column, row = cell
        return data[row * width + column]

    def heuristic(cell: tuple[int, int]) -> int:
        # manhattan distance = fewest possible 4-connected steps to the goal,
        # so it never overestimates (admissible) and A* stays optimal
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    # A "score" is the tuple (steps, summed cost). Python compares tuples
    # lexicographically, so fewer steps always wins and the summed cost only
    # breaks ties between routes of equal length -- exactly what the spec asks.
    best: dict[tuple[int, int], tuple[int, int]] = {start: (0, 0)}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()

    # queue entries: (steps + heuristic, summed cost, steps, cell)
    open_heap = [(heuristic(start), 0, 0, start)]

    # 4-connected moves only (right, left, up, down); no diagonals
    moves = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while open_heap:
        # expand the lowest estimated-cost cell from a priority queue
        _, g_cost, g_steps, current = heapq.heappop(open_heap)
        if current in closed:
            continue  # stale entry: this cell was already expanded more cheaply
        closed.add(current)

        if current == goal:
            # reconstruct the route when the goal is reached
            route = [current]
            while current in came_from:
                current = came_from[current]
                route.append(current)
            route.reverse()  # predecessors were followed goal -> start
            return route

        # record each usable neighbour's best cost and predecessor
        for d_column, d_row in moves:
            neighbour = (current[0] + d_column, current[1] + d_row)
            # stay inside the grid
            if not (0 <= neighbour[0] < width and 0 <= neighbour[1] < height):
                continue
            if neighbour in closed:
                continue
            cell_cost = cost_of(neighbour)
            # 253 inflated boundary, 254 obstacle, 255 unknown: never enter
            if cell_cost >= 253:
                continue
            # entering a cell costs one step plus that cell's cost
            new_score = (g_steps + 1, g_cost + cell_cost)
            if neighbour not in best or new_score < best[neighbour]:
                best[neighbour] = new_score
                came_from[neighbour] = current
                heapq.heappush(
                    open_heap,
                    (new_score[0] + heuristic(neighbour), new_score[1],
                     new_score[0], neighbour),
                )

    # the queue emptied without reaching the goal: no route exists
    return []
