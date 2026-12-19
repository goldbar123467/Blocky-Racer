"""Phase 2 visual check: dump sample observations as PNGs.

    uv run python scripts/dump_obs.py [--out out/obs] [--generator engine.track_ref] [--grid 64]

Writes one sheet per view (ego and fixed camera): 16 environments, RGB on top and the
tactical mask underneath, each scaled up 4x. A simple driver runs first so the karts
are spread round the lap and moving.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from engine.env import RacerEnv, TrackBank  # noqa: E402
from engine.track_build import build_track  # noqa: E402


def load_tracks(module: str, grid: int, half_width: float, seeds):
    gen = importlib.import_module(module).generate
    aware = "grid" in inspect.signature(gen).parameters
    return [build_track((gen(s, grid=grid, half_width=half_width) if aware else gen(s)).cl, grid, half_width, s) for s in seeds]


def sheet(obs: torch.Tensor, scale: int = 4) -> Image.Image:
    o = obs[:16].cpu().numpy()
    rgb = o[:, :3].transpose(0, 2, 3, 1)
    mask = np.repeat(o[:, 3][..., None], 3, axis=3)
    cells = [np.concatenate([rgb[k], mask[k]], axis=0) for k in range(16)]
    pad = [np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=20) for c in cells]
    img = np.concatenate([np.concatenate(pad[r * 8:(r + 1) * 8], axis=1) for r in range(2)], axis=0)
    return Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/obs")
    ap.add_argument("--generator", default="engine.track_ref")
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--half-width", type=float, default=2.6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bank = TrackBank.from_tracks(load_tracks(a.generator, a.grid, a.half_width, range(16)))
    for ego in (True, False):
        env = RacerEnv(bank, n=16, seed=4, ego_view=ego, max_steps=100000)
        env.reset(stagger=False)
        for _ in range(240):
            bearing = env.aux[:, 4]
            steer = torch.where(bearing > 0.03, 0, torch.where(bearing < -0.03, 2, 1))
            env.step((torch.where(bearing.abs() > 0.3, 3, 0) + steer).to(torch.int64))
        path = out / f"obs_{'ego' if ego else 'fixed'}.png"
        sheet(env.render()).save(path)
        print(path)


if __name__ == "__main__":
    main()
