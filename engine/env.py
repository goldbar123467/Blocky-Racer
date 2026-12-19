"""GPU-resident racing environments: a track bank and N karts stepped by one CUDA kernel.

    bank = TrackBank.from_tracks([build_track(...), ...])
    env = RacerEnv(bank, n=2048, seed=0)
    env.reset()
    env.step(actions)            # actions: (n,) int64 CUDA tensor, 0..8
    env.reward, env.done, env.aux, env.info, env.f("pos_x"), env.i("lap_count")
    env.render()                 # fills env.obs: (n, 4, 64, 64) uint8, RGB + tactical mask

Everything lives in pre-allocated CUDA tensors; step() launches one kernel and returns
without waiting for it (PyTorch ops queued afterwards run in order on the same stream).

Actions: a = 3 * mode + steer, steer 0 left / 1 straight / 2 right, mode 0 throttle /
1 coast / 2 drift-brake.
"""

from __future__ import annotations

import ctypes

import numpy as np
import torch

from engine import native

NAUX, NINFO, KSC, NSC, KCOIN = (native.const(k) for k in range(5)) if torch.cuda.is_available() else (6, 4, 4, 6, 16)
DONE_STUCK, DONE_TIME = 1, 2
ACTION_NAMES = [f"{m}+{s}" for m in ("throttle", "coast", "drift") for s in ("left", "straight", "right")]


class TrackBank:
    """B tracks on the GPU: tiles (B, G, G) u8, cl (B, M, 2), length (B,), shortcuts, coins."""

    def __init__(self, tiles, cl, length, shortcuts, coins, seg, height=None, tracks=None):
        self.tiles, self.cl, self.length, self.seg = tiles, cl, length, seg
        self.shortcuts, self.coins, self.height = shortcuts, coins, height
        self.tracks = tracks  # the CPU-side Track objects (metadata), if kept
        self.size, self.grid = tiles.shape[0], tiles.shape[1]
        self.m = cl.shape[1]

    @classmethod
    def from_tracks(cls, tracks, device="cuda") -> "TrackBank":
        def stack(get, dtype):
            return torch.from_numpy(np.ascontiguousarray(np.stack([get(t) for t in tracks]))).to(dtype).to(device).contiguous()

        def shortcuts(t):
            return getattr(t, "shortcuts", np.zeros((KSC, NSC), np.float32))

        def coins(t):
            return getattr(t, "coins", np.full((KCOIN, 2), -1.0, np.float32))

        return cls(
            tiles=stack(lambda t: t.tiles, torch.uint8),
            cl=stack(lambda t: t.cl, torch.float32),
            length=torch.tensor([float(t.length) for t in tracks], dtype=torch.float32, device=device),
            shortcuts=stack(shortcuts, torch.float32),
            coins=stack(coins, torch.float32),
            seg=stack(lambda t: t.seg, torch.uint8),
            height=stack(lambda t: t.height, torch.uint8),
            tracks=list(tracks),
        )


class RacerEnv:
    def __init__(self, bank: TrackBank, n: int = 2048, seed: int = 0, ncp: int = 16, max_steps: int = 3000,
                 stuck_limit: int = 300, boost_cooldown: int = 20, random_start: bool = True,
                 obs_size: int = 64, ego_view: bool = True, pixels_per_tile: float = 3.5, **fparams: float):
        if bank.m % ncp:
            raise ValueError("centreline points must be a multiple of the gate count")
        self.bank, self.n = bank, n
        dev = bank.tiles.device
        self._inames, self._fnames = native.names(0), native.names(1)
        self.sf_names, self.si_names, self.info_names = native.names(2), native.names(3), native.names(4)
        ivals = dict(n=n, grid=bank.grid, m=bank.m, ncp=ncp, bank=bank.size, max_steps=max_steps,
                     stuck_limit=stuck_limit, boost_cooldown=boost_cooldown, random_start=int(random_start),
                     seed_lo=ctypes.c_int32(seed & 0xFFFFFFFF).value, seed_hi=ctypes.c_int32((seed >> 32) & 0xFFFFFFFF).value)
        self._ip = (ctypes.c_int32 * len(self._inames))(*[ivals[k] for k in self._inames])
        self.params = native.default_fparams()
        unknown = set(fparams) - set(self.params)
        if unknown:
            raise TypeError(f"unknown physics parameters: {sorted(unknown)}")
        self.params.update(fparams)
        self._fp = (ctypes.c_float * len(self._fnames))(*[self.params[k] for k in self._fnames])

        self.sf = torch.zeros((len(self.sf_names), n), dtype=torch.float32, device=dev)
        self.si = torch.zeros((len(self.si_names), n), dtype=torch.int32, device=dev)
        self.reward = torch.zeros(n, dtype=torch.float32, device=dev)
        self.done = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.aux = torch.zeros((n, NAUX), dtype=torch.float32, device=dev)
        self.info = torch.zeros((n, NINFO), dtype=torch.float32, device=dev)
        self._fixed = [
            native.dptr(bank.tiles, torch.uint8), native.dptr(bank.cl, torch.float32),
            native.dptr(bank.length, torch.float32), native.dptr(bank.shortcuts, torch.float32),
            native.dptr(bank.coins, torch.float32), native.dptr(self.sf, torch.float32),
            native.dptr(self.si, torch.int32),
        ]
        self._tail = [
            native.dptr(self.reward, torch.float32), native.dptr(self.done, torch.uint8),
            native.dptr(self.aux, torch.float32), native.dptr(self.info, torch.float32),
        ]
        self._lib = native.lib()
        # Observation: isometric RGB + tactical mask. With the ego view the kart sits
        # in the lower part of the frame so more of the road ahead is visible.
        self.obs = torch.zeros((n, 4, obs_size, obs_size), dtype=torch.uint8, device=dev)
        self.ego_view, self.pixels_per_tile = ego_view, pixels_per_tile
        self._car_row = obs_size * (0.72 if ego_view else 0.5)
        self._seg, self._obs = native.dptr(bank.seg, torch.uint8), native.dptr(self.obs, torch.uint8)

    def _ptrs(self, actions: torch.Tensor | None):
        a = ctypes.c_void_p(None) if actions is None else native.dptr(actions, torch.int64)
        if actions is not None and actions.numel() != self.n:
            raise ValueError("actions must have one entry per environment")
        return (ctypes.c_void_p * 12)(*self._fixed, a, *self._tail)

    def reset(self, stagger: bool = True) -> None:
        """Start every environment on a track from the bank."""
        native.check(self._lib.bloxy_env_reset(self._ip, self._fp, self._ptrs(None), int(stagger)))

    def step(self, actions: torch.Tensor | None, repeat: int = 1) -> None:
        """One control step (the action is held for `repeat` physics steps; rewards add up).

        actions=None makes the kernel draw uniform random actions itself (benchmarks).
        """
        native.check(self._lib.bloxy_env_step(self._ip, self._fp, self._ptrs(actions), repeat))

    def render(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Draw every environment's observation, in place, into env.obs or into `out`
        (any contiguous (n, 4, S, S) uint8 CUDA tensor, e.g. one step of a rollout buffer)."""
        target = self.obs if out is None else out
        if target.shape != self.obs.shape:
            raise ValueError(f"expected {tuple(self.obs.shape)}, got {tuple(target.shape)}")
        ptr = self._obs if out is None else native.dptr(out, torch.uint8)
        size = target.shape[-1]
        native.check(self._lib.bloxy_env_raster(self._ip, self._ptrs(None), self._seg, ptr, size, size,
                                                int(self.ego_view), self.pixels_per_tile, self._car_row))
        return target

    def f(self, name: str) -> torch.Tensor:
        """A float state row, e.g. f("pos_x"): a view, not a copy."""
        return self.sf[self.sf_names.index(name)]

    def i(self, name: str) -> torch.Tensor:
        """An int state row, e.g. i("lap_count"): a view, not a copy."""
        return self.si[self.si_names.index(name)]


def follow_centreline(env: RacerEnv, lookahead: float = 5.0) -> torch.Tensor:
    """A simple scripted driver: steer at a point a few tiles ahead on the centreline,
    lift when it is far off the nose. Used for tests, demos and sanity checks."""
    bank = env.bank
    slot = env.i("track_slot").long()
    ds = bank.length[slot] / bank.m
    idx = (env.i("cl_idx").long() + (lookahead / ds).round().long().clamp(min=1)) % bank.m
    target = bank.cl[slot, idx]
    bearing = torch.atan2(target[:, 1] - env.f("pos_y"), target[:, 0] - env.f("pos_x")) - env.f("heading")
    bearing = torch.remainder(bearing + torch.pi, 2 * torch.pi) - torch.pi
    steer = torch.where(bearing > 0.06, 0, torch.where(bearing < -0.06, 2, 1))
    speed = torch.hypot(env.f("vel_x"), env.f("vel_y"))
    mode = torch.where((bearing.abs() > 0.5) & (speed > 5.0), 3, 0)
    return (mode + steer).to(torch.int64)
