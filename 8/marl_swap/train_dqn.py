"""Train the shared-parameter Double DQN + VDN policy (SPEC §5.3–§5.5). Needs PyTorch:

    ~/.venvs/marl_swap/bin/python -m marl_swap.train_dqn --run dqn_seed0 [--ticks 1000000]

One environment tick is one transition (fixed-tick MDP, SPEC §5.3); after a warm-up every
tick also takes one gradient step. Every --eval-every ticks the greedy policy runs on the
validation sets (both variants); the best checkpoint by safe success rate, then mean SoC,
is kept. Output: results/challenge2/dqn/<run>/ (config.json, log.jsonl, best.npz, best.pt,
last.pt).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

from marl_swap import benchmark as bm
from marl_swap.dqn_vdn import N_ACTIONS, N_JOINT, OBS_DIM, DqnPolicy, NumpyQ, greedy, joint_indices, observe, valid_mask
from marl_swap.env_2d import Env2D
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.runner import _git_commit, run_online
from marl_swap.validity import valid_joint_actions

RESULTS = Path(__file__).resolve().parents[1] / "results" / "challenge2" / "dqn"
N_ROBOTS = 3


@dataclass
class Config:
    ticks: int = 1_000_000
    gamma: float = 0.99
    lr: float = 5e-4
    batch: int = 128
    buffer: int = 200_000
    tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.4
    warmup: int = 5_000
    grad_clip: float = 10.0
    hidden: int = 128
    eval_every: int = 20_000
    shaping: bool = True
    delay_probability: float = 0.5
    seed: int = 0
    device: str = "cuda"
    workers: int = 16

    def epsilon(self, tick: int) -> float:
        frac = min(1.0, tick / max(1, self.eps_fraction * self.ticks))
        return self.eps_start + frac * (self.eps_end - self.eps_start)


class QNet(nn.Module):
    """Shared MLP Q_θ: 88 → 128 → 128 → 5 with ReLU (SPEC §5.2)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, N_ACTIONS))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def to_numpy(self) -> NumpyQ:
        linear = [m for m in self.net if isinstance(m, nn.Linear)]
        return NumpyQ([(m.weight.detach().cpu().numpy().T.copy(), m.bias.detach().cpu().numpy().copy())
                       for m in linear])


class Replay:
    """(s, a_exec, r, s', terminal, truncated) with the valid mask of s' (SPEC §5.3).
    The committed edges, progress and forced actions are part of the observations, and the
    forced actions are the only choices the mask allows for moving robots."""

    def __init__(self, capacity: int, seed: int):
        self.capacity, self.size, self.next = capacity, 0, 0
        self.obs = np.zeros((capacity, N_ROBOTS, OBS_DIM), np.float32)
        self.act = np.zeros((capacity, N_ROBOTS), np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, N_ROBOTS, OBS_DIM), np.float32)
        self.next_mask = np.zeros((capacity, N_JOINT), bool)
        self.terminal = np.zeros(capacity, np.float32)
        self.truncated = np.zeros(capacity, bool)
        self.rng = np.random.default_rng(seed)

    def add(self, obs, act, rew, next_obs, next_mask, terminal, truncated) -> None:
        k = self.next
        self.obs[k], self.act[k], self.rew[k] = obs, act, rew
        self.next_obs[k], self.next_mask[k] = next_obs, next_mask
        self.terminal[k], self.truncated[k] = float(terminal), truncated
        self.next = (k + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, device) -> dict[str, torch.Tensor]:
        idx = self.rng.integers(0, self.size, n)
        return {k: torch.as_tensor(getattr(self, k)[idx], device=device)
                for k in ("obs", "act", "rew", "next_obs", "next_mask", "terminal")}


def team_table(q: torch.Tensor) -> torch.Tensor:
    """(B, 3, 5) per-robot Q → (B, 125) Q_team of every joint index a_A*25 + a_B*5 + a_C."""
    return (q[:, 0, :, None, None] + q[:, 1, None, :, None] + q[:, 2, None, None, :]).reshape(q.shape[0], -1)


def td_loss(online: QNet, target: QNet, batch: dict, gamma: float) -> torch.Tensor:
    """Double DQN on the VDN sum: a'* = argmax over A_valid(s') with θ, evaluated with θ⁻.
    Truncated transitions bootstrap like any non-terminal one (Pardo et al. 2018)."""
    b = batch["obs"].shape[0]
    q = online(batch["obs"].reshape(-1, OBS_DIM)).reshape(b, N_ROBOTS, N_ACTIONS)
    taken = q.gather(2, batch["act"].unsqueeze(-1)).squeeze(-1).sum(1)
    with torch.no_grad():
        flat_next = batch["next_obs"].reshape(-1, OBS_DIM)
        online_next = team_table(online(flat_next).reshape(b, N_ROBOTS, N_ACTIONS))
        best = online_next.masked_fill(~batch["next_mask"], -torch.inf).argmax(1, keepdim=True)
        target_next = team_table(target(flat_next).reshape(b, N_ROBOTS, N_ACTIONS)).gather(1, best).squeeze(1)
        y = batch["rew"] + gamma * (1.0 - batch["terminal"]) * target_next
    return nn.functional.smooth_l1_loss(taken, y)


def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for t, o in zip(target.parameters(), online.parameters()):
            t.mul_(1.0 - tau).add_(o, alpha=tau)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ evaluation
_EVAL: dict = {}


def _eval_init(grid_path: str) -> None:
    _EVAL["grid"] = ArenaGrid.load(Path(grid_path))


def _eval_one(args) -> dict:
    layers, scenario, use_delays = args
    log = run_online(_EVAL["grid"], scenario, DqnPolicy(NumpyQ(layers)), "dqn", use_delays)
    m = log.metrics
    return {"id": scenario.id, "delay": use_delays, "success": bool(m["success"]), "soc": m.get("soc_exec"),
            "makespan": m.get("makespan_exec"), "failure": m.get("failure"), "violations": m["violations"]}


def evaluate(pool, net: NumpyQ, scenarios) -> dict:
    """Greedy policy on every scenario, with and without its delays."""
    tasks = [(net.layers, s, d) for s in scenarios for d in (False, True)]
    rows = pool.map(_eval_one, tasks, chunksize=4)
    ok = [r for r in rows if r["success"] and r["violations"] == 0]
    soc = [r["soc"] for r in ok]
    failures: dict = {}
    for r in rows:
        if r["failure"]:
            failures[r["failure"]] = failures.get(r["failure"], 0) + 1
    return {"n": len(rows), "success": len(ok), "success_rate": round(len(ok) / len(rows), 4),
            "soc_mean": round(statistics.fmean(soc), 3) if soc else None,
            "makespan_mean": round(statistics.fmean(r["makespan"] for r in ok), 3) if ok else None,
            "failures": failures}


def better(result: dict, best: dict | None) -> bool:
    if best is None:
        return True
    key = lambda r: (r["success_rate"], -(r["soc_mean"] if r["soc_mean"] is not None else float("inf")))
    return key(result) > key(best)


# ------------------------------------------------------------------ training
class Trainer:
    def __init__(self, cfg: Config, grid: ArenaGrid, sampler=None):
        self.cfg, self.grid = cfg, grid
        seed_everything(cfg.seed)
        self.device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
        self.online = QNet(cfg.hidden).to(self.device)
        self.target = QNet(cfg.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optim = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.replay = Replay(cfg.buffer, cfg.seed)
        self.rng = random.Random(cfg.seed + 1)
        self.sampler = sampler or bm.TrainingSampler(grid, bm.frozen_keys(), cfg.seed + 2, cfg.delay_probability)
        self.tick, self.episodes, self.recent = 0, 0, []
        self.losses: list[float] = []
        self.env = None

    def _new_episode(self) -> None:
        self.env = Env2D(self.grid, self.sampler.sample(), use_delays=True, shaping=self.cfg.shaping,
                         gamma=self.cfg.gamma)
        self.states = self.env.states
        self.obs = observe(self.grid, self.states)
        self.valid = valid_joint_actions(self.grid, self.states)
        self.ret = 0.0

    def _act(self, epsilon: float):
        if self.rng.random() < epsilon:
            return self.valid[self.rng.randrange(len(self.valid))]
        with torch.no_grad():
            q = self.online(torch.as_tensor(self.obs, device=self.device)).cpu().numpy()
        return greedy(q, self.valid, self.grid, self.states)

    def step(self) -> None:
        """One environment tick, its transition and (after warm-up) one gradient step."""
        if self.env is None or self.env.done:
            self._new_episode()
        joint = self._act(self.cfg.epsilon(self.tick))
        states, reward, terminal, truncated = self.env.step(joint)
        next_obs = observe(self.grid, states)
        next_valid = valid_joint_actions(self.grid, states)
        self.replay.add(self.obs, joint_indices([joint])[0], reward, next_obs, valid_mask(next_valid),
                        terminal, truncated)
        self.ret += reward
        self.obs, self.valid, self.states = next_obs, next_valid, states
        self.tick += 1
        if self.env.done:
            self.episodes += 1
            self.recent = (self.recent + [(terminal, self.ret, self.env.t)])[-200:]
        if self.tick >= self.cfg.warmup and self.replay.size >= self.cfg.batch:
            loss = td_loss(self.online, self.target, self.replay.sample(self.cfg.batch, self.device), self.cfg.gamma)
            self.optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
            self.optim.step()
            soft_update(self.target, self.online, self.cfg.tau)
            self.losses.append(loss.item())

    def stats(self) -> dict:
        r = self.recent
        return {"tick": self.tick, "episodes": self.episodes, "epsilon": round(self.cfg.epsilon(self.tick), 4),
                "train_success": round(sum(x[0] for x in r) / len(r), 4) if r else None,
                "train_return": round(statistics.fmean(x[1] for x in r), 3) if r else None,
                "train_ticks": round(statistics.fmean(x[2] for x in r), 2) if r else None,
                "loss": round(statistics.fmean(self.losses[-1000:]), 5) if self.losses else None}

    def save(self, path: Path) -> None:
        torch.save({"online": self.online.state_dict(), "target": self.target.state_dict(),
                    "optim": self.optim.state_dict(), "tick": self.tick, "config": asdict(self.cfg)}, path)


def train(cfg: Config, out: Path, grid_path: Path = DEFAULT_OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    grid = ArenaGrid.load(grid_path)
    val = [s for k in bm.SUBSETS for s in bm.load_subset(bm.subset_path(f"VAL-{k}"))]
    meta = {"config": asdict(cfg), "git_commit": _git_commit(), "map_sha256": grid.meta.map_sha256,
            "validation": len(val)}
    (out / "config.json").write_text(json.dumps(meta, indent=1) + "\n")
    pool = get_context("fork").Pool(cfg.workers, _eval_init, (str(grid_path),))   # before CUDA starts
    trainer = Trainer(cfg, grid)
    best, started = None, time.time()
    with (out / "log.jsonl").open("w") as log:
        while trainer.tick < cfg.ticks:
            trainer.step()
            if trainer.tick % cfg.eval_every == 0 or trainer.tick == cfg.ticks:
                net = trainer.online.to_numpy()
                result = evaluate(pool, net, val)
                row = {**trainer.stats(), "elapsed_s": round(time.time() - started, 1), "val": result}
                if better(result, best):
                    best, row["best"] = {**result, "tick": trainer.tick}, True
                    net.save(out / "best.npz", tick=trainer.tick, seed=cfg.seed)
                    trainer.save(out / "best.pt")
                trainer.save(out / "last.pt")
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
    pool.close()
    summary = {**meta, "best": best, "ticks": trainer.tick, "episodes": trainer.episodes,
               "elapsed_s": round(time.time() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Double DQN + VDN (SPEC §5.5)")
    parser.add_argument("--run", required=True)
    parser.add_argument("--grid", type=Path, default=DEFAULT_OUT)
    defaults = Config()
    for name, value in asdict(defaults).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, type=lambda v: v.lower() in ("1", "true", "yes"), default=value)
        else:
            parser.add_argument(flag, type=type(value), default=value)
    args = parser.parse_args(argv)
    cfg = Config(**{k: getattr(args, k) for k in asdict(defaults)})
    summary = train(cfg, RESULTS / args.run, args.grid)
    print(json.dumps(summary["best"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
