"""Static-buffer PPO on the GPU-resident racing environments (SPEC 5).

    uv run python -m engine.ppo_trainer --minutes 10                    # 256 training tracks
    uv run python -m engine.ppo_trainer --seeds 1000017 --minutes 5      # one fixed track

Everything in the loop lives in pre-allocated CUDA tensors: the env state, the rollout
buffers (observations are rendered straight into their slot of the buffer), the
advantages and the minibatch indices. The only things that leave the GPU are a handful of
scalars per update and the finished-episode summaries, both handed to the telemetry
thread.

Each decision holds its action for `repeat` physics steps. "steps" below are physics
steps (N * T * repeat per rollout).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from engine import native
from engine.env import RacerEnv, TrackBank
from engine.policy import Policy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@dataclass
class Config:
    n_envs: int = 2048
    horizon: int = 64          # decisions per rollout (T)
    repeat: int = 2            # physics steps per decision
    backbone: str = "nature"
    hidden: int = 512
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 5e-4
    epochs: int = 2
    minibatches: int = 8
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    reward_scale: float = 0.05
    bf16: bool = True
    compile: bool = True       # torch.compile(mode="reduce-overhead") on the acting pass
    seed: int = 0
    max_steps: int = 6000      # episode time limit, physics steps
    stuck_limit: int = 300
    snapshot_every: int = 25   # updates between roster snapshots
    keep_snapshots: int = 8
    run: str = field(default_factory=lambda: time.strftime("run-%Y%m%d-%H%M%S"))


class Trainer:
    def __init__(self, bank: TrackBank, cfg: Config, telemetry=None):
        self.cfg, self.bank, self.telemetry = cfg, bank, telemetry
        torch.manual_seed(cfg.seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev = bank.tiles.device
        N, T = cfg.n_envs, cfg.horizon
        self.env = RacerEnv(bank, n=N, seed=cfg.seed, max_steps=cfg.max_steps, stuck_limit=cfg.stuck_limit)
        self.policy = Policy(cfg.backbone, cfg.hidden).to(dev).to(memory_format=torch.channels_last)
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=0.0)
        self.act_fn = self.policy
        if cfg.compile:
            try:
                self.act_fn = torch.compile(self.policy, mode="reduce-overhead")
            except Exception as e:  # noqa: BLE001 - compiling is an optimisation, not a requirement
                print(f"torch.compile unavailable ({e}); running eager")

        # Static rollout buffers.
        self.obs = torch.zeros((T, N, 4, 64, 64), dtype=torch.uint8, device=dev)
        self.aux = torch.zeros((T, N, self.env.aux.shape[1]), device=dev)
        self.act = torch.zeros((T, N), dtype=torch.int64, device=dev)
        self.logp = torch.zeros((T, N), device=dev)
        self.val = torch.zeros((T + 1, N), device=dev)
        self.rew = torch.zeros((T, N), device=dev)
        self.done = torch.zeros((T, N), device=dev)
        self.adv = torch.zeros((T, N), device=dev)
        self.last_obs = torch.zeros((N, 4, 64, 64), dtype=torch.uint8, device=dev)
        # Lap bookkeeping, all on the GPU.
        self.prev_laps = torch.zeros(N, dtype=torch.int32, device=dev)
        self.record_ms = torch.full((bank.size,), 2**31 - 1, dtype=torch.int32, device=dev)
        self.lap_sum = torch.zeros((), device=dev)
        self.lap_n = torch.zeros((), device=dev)
        self.speed_sum = torch.zeros((), device=dev)

        self.update_idx = 0
        self.total_steps = 0
        self.snapshots: list[dict] = []
        self.env.reset()
        self.t_start = time.time()

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16)

    @torch.no_grad()
    def rollout(self) -> None:
        env, cfg = self.env, self.cfg
        lap_count, last_ms, slot = env.i("lap_count"), env.i("last_lap_ms"), env.i("track_slot")
        self.lap_sum.zero_(); self.lap_n.zero_(); self.speed_sum.zero_()
        for t in range(cfg.horizon):
            env.render(self.obs[t])
            self.aux[t].copy_(env.aux)
            with self._autocast():
                logits, value = self.act_fn(self.obs[t], self.aux[t])
            # Gumbel-max sample; the same draw gives the log-probability.
            g = -torch.log(-torch.log(torch.rand_like(logits).clamp_(1e-9, 1.0)))
            a = (logits + g).argmax(dim=1)
            self.act[t] = a
            self.logp[t] = torch.log_softmax(logits, dim=1).gather(1, a[:, None]).squeeze(1)
            self.val[t] = value
            env.step(a, repeat=cfg.repeat)
            self.rew[t] = env.reward
            self.done[t] = env.done != 0
            # Laps finished on this step (a reset zeroes the counter, so ">" skips those).
            lapped = lap_count > self.prev_laps
            ms = torch.where(lapped, last_ms, torch.zeros_like(last_ms))
            self.lap_sum += ms.sum()
            self.lap_n += lapped.sum()
            self.speed_sum += torch.where(lapped, self.bank.length[slot.long()] / (ms.float() * 1e-3).clamp_(min=1e-3), 0.0).sum()
            self.record_ms.scatter_reduce_(0, slot.long(), torch.where(lapped, last_ms, self.record_ms[slot.long()]), "amin")
            self.prev_laps.copy_(lap_count)
        env.render(self.last_obs)
        with self._autocast():
            _, value = self.act_fn(self.last_obs, env.aux)
        self.val[cfg.horizon] = value
        # GAE.
        self.rew.mul_(cfg.reward_scale)
        last = torch.zeros(cfg.n_envs, device=self.rew.device)
        for t in reversed(range(cfg.horizon)):
            live = 1.0 - self.done[t]
            delta = self.rew[t] + cfg.gamma * self.val[t + 1] * live - self.val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * live * last
            self.adv[t] = last

    def update(self) -> dict:
        cfg = self.cfg
        T, N = cfg.horizon, cfg.n_envs
        B = T * N
        mb = B // cfg.minibatches
        obs, aux = self.obs.view(B, 4, 64, 64), self.aux.view(B, -1)
        act, logp_old, adv = self.act.view(B), self.logp.view(B), self.adv.view(B)
        val_old = self.val[:T].reshape(B)
        ret = adv + val_old
        stats = torch.zeros(6, device=obs.device)
        n = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=obs.device)
            for k in range(cfg.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                with self._autocast():
                    logits, value = self.policy(obs[idx], aux[idx])
                logp_all = torch.log_softmax(logits, dim=1)
                logp = logp_all.gather(1, act[idx][:, None]).squeeze(1)
                ratio = (logp - logp_old[idx]).exp()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vf = 0.5 * (value - ret[idx]).pow(2).mean()
                ent = -(logp_all.exp() * logp_all).sum(1).mean()
                loss = pg + cfg.vf_coef * vf - cfg.ent_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats += torch.stack([pg, vf, ent, (logp_old[idx] - logp).mean(),
                                          ((ratio - 1).abs() > cfg.clip).float().mean(), loss])
                n += 1
        with torch.no_grad():
            ev = 1.0 - (ret - val_old).var() / ret.var().clamp_(min=1e-8)
        s = (stats / n).tolist()
        return dict(policy_loss=s[0], value_loss=s[1], entropy=s[2], approx_kl=s[3], clip_frac=s[4], loss=s[5],
                    explained_variance=float(ev))

    def episode_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Summaries of the episodes that ended during the last rollout (GPU tensors)."""
        ended = self.done.amax(dim=0) > 0
        return self.env.info[ended], ended

    def step(self) -> dict:
        """One rollout + one PPO update. Returns the metrics row for this update."""
        cfg = self.cfg
        t0 = time.perf_counter()
        self.rollout()
        native.sync()
        t1 = time.perf_counter()
        m = self.update()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        steps = cfg.n_envs * cfg.horizon * cfg.repeat
        self.update_idx += 1
        self.total_steps += steps
        info, _ = self.episode_rows()
        names = self.env.info_names
        laps = float(self.lap_n)
        m.update(
            run=cfg.run, update=self.update_idx, total_steps=self.total_steps, wall_s=time.time() - self.t_start,
            sps=steps / (t2 - t0), rollout_sps=steps / (t1 - t0), update_s=t2 - t1,
            episodes=int(info.shape[0]),
            ep_return=float(info[:, names.index("ep_return")].mean()) if info.shape[0] else float("nan"),
            ep_laps=float(info[:, names.index("laps")].mean()) if info.shape[0] else float("nan"),
            ep_walls=float(info[:, names.index("n_wall")].mean()) if info.shape[0] else float("nan"),
            ep_clean_laps=float(info[:, names.index("n_clean")].mean()) if info.shape[0] else float("nan"),
            ep_shortcuts=float(info[:, names.index("n_shortcut")].mean()) if info.shape[0] else float("nan"),
            ep_coins=float(info[:, names.index("n_coin")].mean()) if info.shape[0] else float("nan"),
            laps=int(laps),
            lap_time_s=float(self.lap_sum) / 1000.0 / laps if laps else float("nan"),
            lap_speed=float(self.speed_sum) / laps if laps else float("nan"),
            reward_mean=float(self.rew.mean()) / cfg.reward_scale,
            vram_mb=torch.cuda.max_memory_allocated() / 2**20,
        )
        if self.telemetry is not None:
            self.telemetry.log_update(m)
            if info.shape[0]:
                self.telemetry.log_episodes(cfg.run, self.update_idx, names, info.cpu().numpy(),
                                            [t.seed for t in self.bank.tracks])
        return m

    # ---- checkpoints -------------------------------------------------------------------
    def checkpoint(self, path: Path, metrics: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=self.policy.state_dict(), backbone=self.cfg.backbone, hidden=self.cfg.hidden,
                        update=self.update_idx, total_steps=self.total_steps, run=self.cfg.run,
                        repeat=self.cfg.repeat, lap_speed=(metrics or {}).get("lap_speed", float("nan"))), tmp)
        os.replace(tmp, path)

    def snapshot(self, metrics: dict) -> None:
        """Roster snapshots: keep the newest ones and the fastest ones (SPEC: top-K pruned)."""
        path = DATA / "checkpoints" / f"{self.cfg.run}-u{self.update_idx:05d}.pt"
        self.checkpoint(path, metrics)
        speed = metrics.get("lap_speed", float("nan"))
        self.snapshots.append(dict(path=path, update=self.update_idx, speed=speed if speed == speed else -1.0))
        keep = self.cfg.keep_snapshots
        if len(self.snapshots) > keep:
            newest = sorted(self.snapshots, key=lambda s: -s["update"])[:keep // 2]
            rest = [s for s in self.snapshots if s not in newest]
            fastest = sorted(rest, key=lambda s: -s["speed"])[:keep - len(newest)]
            for s in self.snapshots:
                if s not in newest and s not in fastest:
                    s["path"].unlink(missing_ok=True)
            self.snapshots = sorted(newest + fastest, key=lambda s: s["update"])

    def write_status(self, metrics: dict) -> None:
        """Small JSON the race server reads for the broadcast header."""
        rec = self.record_ms.tolist()
        status = dict(metrics, n_envs=self.cfg.n_envs, tracks=self.bank.size,
                      records_ms={str(t.seed): r for t, r in zip(self.bank.tracks, rec) if r < 2**31 - 1},
                      time=time.time(), config=asdict(self.cfg))
        tmp = DATA / "status.tmp"
        tmp.write_text(json.dumps(status))
        os.replace(tmp, DATA / "status.json")


def main(argv=None) -> None:
    from engine.telemetry import Telemetry
    from engine.trackgen import make_track

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="exact track seeds (default: 0..tracks-1)")
    ap.add_argument("--tracks", type=int, default=256)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--updates", type=int, default=0, help="stop after this many updates (0: use --minutes)")
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--backbone", default="nature", choices=["nature", "impala"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-telemetry", action="store_true")
    ap.add_argument("--run", default=None)
    a = ap.parse_args(argv)

    seeds = a.seeds if a.seeds else list(range(a.tracks))
    t0 = time.time()
    bank = TrackBank.from_tracks([make_track(s) for s in seeds])
    cfg = Config(n_envs=a.n_envs, backbone=a.backbone, compile=not a.no_compile)
    if a.run:
        cfg.run = a.run
    tel = None if a.no_telemetry else Telemetry()
    trainer = Trainer(bank, cfg, tel)
    print(f"{cfg.run}: {len(seeds)} tracks built in {time.time() - t0:.1f}s, N={cfg.n_envs}, T={cfg.horizon}, "
          f"repeat={cfg.repeat}, {cfg.backbone}")
    print(f"{'upd':>5} {'Msteps':>7} {'sps':>9} {'return':>8} {'laps/ep':>7} {'clean':>5} {'lap s':>7} {'tiles/s':>7} "
          f"{'walls':>6} {'ent':>5} {'kl':>7} {'ev':>5}")
    deadline = time.time() + a.minutes * 60
    try:
        while (trainer.update_idx < a.updates) if a.updates else (time.time() < deadline):
            m = trainer.step()
            trainer.write_status(m)
            if trainer.update_idx % 5 == 0:
                trainer.checkpoint(DATA / "checkpoints" / "latest.pt", m)
            if trainer.update_idx % cfg.snapshot_every == 0:
                trainer.snapshot(m)
            if trainer.update_idx % 10 == 0 or trainer.update_idx == 1:
                print(f"{m['update']:>5} {m['total_steps'] / 1e6:>7.1f} {m['sps']:>9,.0f} {m['ep_return']:>8.1f} "
                      f"{m['ep_laps']:>7.2f} {m['ep_clean_laps']:>5.2f} {m['lap_time_s']:>7.2f} {m['lap_speed']:>7.2f} {m['ep_walls']:>6.1f} "
                      f"{m['entropy']:>5.2f} {m['approx_kl']:>7.4f} {m['explained_variance']:>5.2f}", flush=True)
    finally:
        trainer.checkpoint(DATA / "checkpoints" / "latest.pt")
        if tel is not None:
            tel.close()
    import resource

    print(f"done: {trainer.update_idx} updates, {trainer.total_steps / 1e6:.1f}M steps, "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB in tensors "
          f"({torch.cuda.max_memory_reserved() / 2**30:.2f} GB reserved by PyTorch), "
          f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")


if __name__ == "__main__":
    main()
