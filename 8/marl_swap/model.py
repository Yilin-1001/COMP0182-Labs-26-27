"""Shared value types (PLAN §3.1).

Named model.py, not types.py, so it can never shadow the standard library
module ``types`` that Lab 8 code imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

Cell = tuple[int, int]  # the same (column, row) pair as exercises.supplied.grid.Cell
ROBOTS = ("A", "B", "C")


class Action(Enum):
    """One robot's action. The declaration order is the tie-break order."""

    N = (0, 1)
    S = (0, -1)
    E = (1, 0)
    W = (-1, 0)
    WAIT = (0, 0)

    def apply(self, cell: Cell) -> Cell:
        return (cell[0] + self.value[0], cell[1] + self.value[1])

    @classmethod
    def between(cls, source: Cell, target: Cell) -> Action:
        delta = (target[0] - source[0], target[1] - source[1])
        for action in cls:
            if action.value == delta:
                return action
        raise ValueError(f"{source} -> {target} is not a single 4-neighbour step")


@dataclass(frozen=True)
class Move:
    """A committed edge; a wait has source == target."""

    source: Cell
    target: Cell

    def __post_init__(self):
        Action.between(self.source, self.target)  # reject anything but one step or a wait

    @property
    def action(self) -> Action:
        return Action.between(self.source, self.target)

    @property
    def is_wait(self) -> bool:
        return self.source == self.target


class Status(Enum):
    IDLE = "idle"              # at a cell centre, ready for a new action
    IN_TRANSIT = "in_transit"  # executing its committed edge
    DEFERRED = "deferred"      # approved, but waits until a leader has cleared the way
    PARKED = "parked"          # at its goal and will not move again this episode


@dataclass
class RobotState:
    name: str
    cell: Cell                 # logical cell: the edge's source while in transit
    goal: Cell
    status: Status = Status.IDLE
    committed: Move | None = None
    progress: float = 0.0      # projection on the committed edge, clipped to [0, 1]
    pose_xy: tuple[float, float] = (0.0, 0.0)  # arena_grid metres
    pose_stamp: float = 0.0    # seconds (ROS) or tick number (2D)
    wait_steps: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        data["committed"] = None if self.committed is None else {
            "source": list(self.committed.source), "target": list(self.committed.target)}
        data["cell"], data["goal"] = list(self.cell), list(self.goal)
        data["pose_xy"] = list(self.pose_xy)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> RobotState:
        committed = data.get("committed")
        return cls(
            name=data["name"], cell=tuple(data["cell"]), goal=tuple(data["goal"]),
            status=Status(data["status"]),
            committed=None if committed is None else Move(
                tuple(committed["source"]), tuple(committed["target"])),
            progress=float(data["progress"]), pose_xy=tuple(data["pose_xy"]),
            pose_stamp=float(data["pose_stamp"]), wait_steps=int(data["wait_steps"]),
        )


JointAction = dict[str, Action]  # only the robots that decide this tick


@dataclass(frozen=True)
class DelayEvent:
    robot: str
    trigger_step: int          # the tick at which the slowdown starts (robot must be moving)
    delta_k: int               # extra ticks spent mid-edge
    progress: float | None = None  # where on the edge it stalls; None = where it is at the trigger
    edge: tuple[Cell, Cell] | None = None  # only this move (source, target) triggers it (scenario H)

    @classmethod
    def from_dict(cls, data: dict) -> DelayEvent:
        edge = data.get("edge")
        return cls(data["robot"], int(data["trigger_step"]), int(data["delta_k"]), data.get("progress"),
                   None if edge is None else (tuple(edge[0]), tuple(edge[1])))


@dataclass(frozen=True)
class Scenario:
    """One frozen task (PLAN §3.8)."""

    id: str
    subset: str                # "S1", "S2", "S3", "H", "VAL-S1", ...
    seed: int
    starts: dict[str, Cell]
    goals: dict[str, Cell]
    yaw_deg: dict[str, int]
    delays: tuple[DelayEvent, ...] = ()
    witness: dict | None = field(default=None, compare=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "subset": self.subset, "seed": self.seed,
            "starts": {k: list(v) for k, v in self.starts.items()},
            "goals": {k: list(v) for k, v in self.goals.items()},
            "yaw_deg": dict(self.yaw_deg),
            "delays": [asdict(event) for event in self.delays],
            "witness": self.witness,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        return cls(
            id=data["id"], subset=data["subset"], seed=int(data["seed"]),
            starts={k: tuple(v) for k, v in data["starts"].items()},
            goals={k: tuple(v) for k, v in data["goals"].items()},
            yaw_deg={k: int(v) for k, v in data["yaw_deg"].items()},
            delays=tuple(DelayEvent.from_dict(event) for event in data.get("delays", ())),
            witness=data.get("witness"),
        )
