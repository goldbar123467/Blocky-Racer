"""Score a population of generated tracks against the real-track population.

    from tools.track_score import score_population
    res = score_population(list_of_centerlines, widths)   # widths: float or one per track
    res["score"]          # 0..100, higher is better
    res["features"][name] # per-feature breakdown

CLI:
    uv run python -m tools.track_score --generator engine.track_ref:generate --seeds 0:500
    (options: --reference all|kart|circuit, --json out.json)

The generator module must define generate(seed) returning an object with `.cl` (closed
centerline, tiles) and the module must define HALF_WIDTH (road half width, tiles); the
full width 2 * HALF_WIDTH is used. If the returned object has `.half_width`, that wins.

Method
------
Features come from tools.track_features (all lengths in track widths). Each scored
feature has a transform T (identity or log) and a weight w (SCORE_FEATURES below).
The real reference population has per-track weights: reference "all" gives the kart
tracks half the total weight and the F1/road circuits the other half (so 190 OSM kart
loops don't drown out 44 circuits); "kart" and "circuit" use one group, equal weights.

1. Marginals. For each feature, d_f = W1(T(gen), T(real)) / s_f, the 1-D Wasserstein-1
   distance between the generated values (equal weights) and the weighted real values,
   divided by s_f, the weighted std of T(real) (floored at 1e-3). Similarity
   m_f = exp(-d_f); marginal = sum_f w_f m_f / sum_f w_f.
2. Standardised space. z = clip((T(x) - median_real) / s_f, -5, 5) * sqrt(w_f / mean w).
3. Diversity. D = mean pairwise Euclidean distance in z (weighted pairs for the real
   set; at most 400 generated tracks are used). r = D_gen / D_real,
   diversity = min(r, 1/r) (1 = as varied as real tracks; too uniform OR too chaotic
   both lose).
4. Precision / coverage (Naeem et al. 2020, "density and coverage", k = 5): each real
   track gets a ball of radius = distance to its 5th nearest real neighbour in z, capped
   at the 75th percentile of those radii (without the cap a few odd real tracks, e.g.
   small indoor rental loops, have huge balls that swallow everything: the baseline got
   precision 1.0 while its median distance to the nearest real track was 2x the real
   tracks' own nearest-neighbour distance; with the cap a real track left out of the
   reference set lands inside a ball ~80 % of the time).
   precision = fraction of generated tracks inside at least one real ball;
   coverage = weighted fraction of real tracks whose ball holds at least one generated
   track.
5. score = 100 * (0.45 marginal + 0.15 diversity + 0.20 precision + 0.20 coverage).

Deterministic: no randomness except the fixed-seed subsample of step 3.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.track_features import FEATURE_NAMES, features

ROOT = Path(__file__).resolve().parents[1]
FEATURES_NPZ = ROOT / "data" / "real_tracks" / "features.npz"
TRACKS_NPZ = ROOT / "data" / "real_tracks" / "tracks.npz"

# name: (transform, weight). Scale-type features (absolute lap length, counts per lap)
# get 0.5 because a 64x64 grid cannot reach real lap lengths in widths; shape features 1.
SCORE_FEATURES: dict[str, tuple[str, float]] = {
    "lap_w": ("log", 0.5),
    "straight_frac": ("id", 1.0),
    "longest_straight_frac": ("id", 1.0),
    "longest_straight_w": ("log", 0.5),
    "corner_density": ("id", 1.0),
    "n_corners": ("id", 0.5),
    "frac_kinks": ("id", 0.5),
    "frac_medium": ("id", 0.5),
    "frac_ninety": ("id", 0.5),
    "frac_sharp": ("id", 0.5),
    "frac_hairpins": ("id", 0.5),
    "n_hairpins": ("id", 0.5),
    "angle_mean_deg": ("id", 1.0),
    "radius_median_w": ("log", 1.0),
    "radius_p10_w": ("log", 0.5),
    "radius_min_w": ("log", 0.5),
    "minority_turn_frac": ("id", 1.0),
    "n_chicanes": ("id", 0.5),
    "total_turn_rev": ("id", 1.0),
    "kappa_corr_len_w": ("log", 1.0),
    "compactness": ("id", 1.0),
    "aspect": ("id", 0.5),
    "min_clear_w": ("log", 0.5),
}
SCORE_WEIGHTS = {"marginal": 0.45, "diversity": 0.15, "precision": 0.20, "coverage": 0.20}
NAN_FILL = {"radius_median_w": 50.0, "radius_p10_w": 50.0, "min_clear_w": 0.05}
KNN = 5
RADIUS_CAP_Q = 75
MAX_DIV = 400


def _transform(x: np.ndarray, kind: str) -> np.ndarray:
    return np.log(np.maximum(x, 1e-3)) if kind == "log" else x


@lru_cache(maxsize=1)
def real_features() -> tuple[np.ndarray, np.ndarray]:
    """(X, category) for the real tracks; recomputed if features.npz is missing/stale."""
    if not FEATURES_NPZ.exists() or FEATURES_NPZ.stat().st_mtime < TRACKS_NPZ.stat().st_mtime:
        from tools import track_features

        track_features.main()
    z = np.load(FEATURES_NPZ)
    names = list(z["names"])
    X = z["X"][:, [names.index(k) for k in FEATURE_NAMES]]
    return X, z["category"]


def reference_weights(category: np.ndarray, reference: str) -> np.ndarray:
    kart = category == "kart"
    circ = np.isin(category, ["f1", "road"])
    if reference == "kart":
        w = kart.astype(float)
    elif reference == "circuit":
        w = circ.astype(float)
    elif reference == "all":
        w = np.where(kart, 0.5 / max(kart.sum(), 1), 0.0) + np.where(circ, 0.5 / max(circ.sum(), 1), 0.0)
    else:
        raise ValueError(reference)
    return w / w.sum()


def _w1(a: np.ndarray, b: np.ndarray, wb: np.ndarray) -> float:
    """Wasserstein-1 between equal-weight sample a and weighted sample (b, wb)."""
    xs = np.concatenate([a, b])
    order = np.argsort(xs, kind="stable")
    xs = xs[order]
    wa = np.concatenate([np.full(len(a), 1.0 / len(a)), np.zeros(len(b))])[order]
    wbb = np.concatenate([np.zeros(len(a)), wb])[order]
    cdf = np.cumsum(wa) - np.cumsum(wbb)
    return float(np.sum(np.abs(cdf[:-1]) * np.diff(xs)))


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def _feature_matrix(rows: list[dict]) -> np.ndarray:
    X = np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=np.float64)
    return X


def _fill(X: np.ndarray) -> np.ndarray:
    X = X.copy()
    for k, v in NAN_FILL.items():
        j = FEATURE_NAMES.index(k)
        X[np.isnan(X[:, j]), j] = v
    return np.nan_to_num(X, nan=0.0)


def score_features(Xg: np.ndarray, reference: str = "all") -> dict:
    Xr_all, cat = real_features()
    wr_all = reference_weights(cat, reference)
    keep = wr_all > 0
    Xr, wr = _fill(Xr_all[keep]), wr_all[keep]
    Xg = _fill(Xg)
    names = list(SCORE_FEATURES)
    cols = [FEATURE_NAMES.index(k) for k in names]
    wf = np.array([SCORE_FEATURES[k][1] for k in names])
    Tr = np.stack([_transform(Xr[:, j], SCORE_FEATURES[k][0]) for j, k in zip(cols, names)], 1)
    Tg = np.stack([_transform(Xg[:, j], SCORE_FEATURES[k][0]) for j, k in zip(cols, names)], 1)
    mu = (Tr * wr[:, None]).sum(0)
    sd = np.maximum(np.sqrt((wr[:, None] * (Tr - mu) ** 2).sum(0)), 1e-3)
    med = np.array([_wmedian(Tr[:, i], wr) for i in range(len(names))])

    per = {}
    sims = []
    for i, k in enumerate(names):
        d = _w1(Tg[:, i], Tr[:, i], wr) / sd[i]
        sims.append(math.exp(-d))
        rq = [_wq(Xr[:, cols[i]], wr, q) for q in (0.1, 0.5, 0.9)]
        gq = np.percentile(Xg[:, cols[i]], [10, 50, 90])
        per[k] = dict(distance=round(d, 4), similarity=round(math.exp(-d), 4), weight=wf[i],
                      real_p10_p50_p90=[round(v, 3) for v in rq],
                      gen_p10_p50_p90=[round(float(v), 3) for v in gq])
    sims = np.array(sims)
    marginal = float((sims * wf).sum() / wf.sum())

    scale = np.sqrt(wf / wf.mean())
    Zr = np.clip((Tr - med) / sd, -5, 5) * scale
    Zg = np.clip((Tg - med) / sd, -5, 5) * scale
    Dr = _pdist(Zr)
    W = wr[:, None] * wr[None, :]
    np.fill_diagonal(W, 0)
    d_real = float((Dr * W).sum() / W.sum())
    rng = np.random.default_rng(0)
    Zs = Zg if len(Zg) <= MAX_DIV else Zg[np.sort(rng.choice(len(Zg), MAX_DIV, replace=False))]
    Dg = _pdist(Zs)
    d_gen = float(Dg.sum() / max(len(Zs) * (len(Zs) - 1), 1))
    r = d_gen / d_real if d_real > 0 else 0.0
    diversity = min(r, 1 / r) if r > 0 else 0.0

    Dr_knn = Dr.copy()
    np.fill_diagonal(Dr_knn, np.inf)
    radius = np.sort(Dr_knn, axis=1)[:, KNN - 1]
    radius = np.minimum(radius, np.percentile(radius, RADIUS_CAP_Q))
    Dgr = np.linalg.norm(Zg[:, None, :] - Zr[None, :, :], axis=2)  # (g, r)
    inside = Dgr <= radius[None, :]
    precision = float(inside.any(axis=1).mean())
    coverage = float((inside.any(axis=0) * wr).sum())

    parts = dict(marginal=marginal, diversity=diversity, precision=precision, coverage=coverage)
    score = 100.0 * sum(SCORE_WEIGHTS[k] * v for k, v in parts.items())
    worst = sorted(names, key=lambda k: per[k]["similarity"] * 1.0)[:6]
    return dict(score=round(score, 2), reference=reference, n_generated=int(len(Xg)),
                n_real=int(keep.sum()), parts={k: round(v, 4) for k, v in parts.items()},
                weights=SCORE_WEIGHTS, diversity_ratio=round(r, 4),
                mean_pairwise_gen=round(d_gen, 3), mean_pairwise_real=round(d_real, 3),
                biggest_gaps=worst, features=per)


def _wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q * c[-1]), len(x) - 1)])


def _pdist(Z: np.ndarray) -> np.ndarray:
    sq = (Z * Z).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    return np.sqrt(d2)


def population_features(centerlines, widths) -> np.ndarray:
    n = len(centerlines)
    widths = np.broadcast_to(np.asarray(widths, dtype=np.float64), (n,))
    return _feature_matrix([features(np.asarray(c), float(w)) for c, w in zip(centerlines, widths)])


def score_population(centerlines, widths, reference: str = "all") -> dict:
    """centerlines: sequence of (N_i, 2) closed centerlines; widths: full road width (one
    value or one per track, same units as the centerline). Returns the score dict."""
    return score_features(population_features(centerlines, widths), reference)


def load_generator(spec: str):
    mod_name, fn_name = spec.split(":")
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name), getattr(mod, "HALF_WIDTH", None)


def generate_population(spec: str, seeds: range):
    gen, half = load_generator(spec)
    cls, widths, failed = [], [], 0
    for s in seeds:
        try:
            t = gen(s)
        except Exception:  # noqa: BLE001 - a failing seed is reported, not fatal
            failed += 1
            continue
        h = getattr(t, "half_width", None) or half
        if h is None:
            raise SystemExit("generator module has no HALF_WIDTH and track has no .half_width")
        cls.append(np.asarray(t.cl, dtype=np.float64))
        widths.append(2.0 * float(h))
    return cls, widths, failed


def print_report(res: dict) -> None:
    print(f"\nSCORE {res['score']:.2f} / 100   (reference={res['reference']}, "
          f"{res['n_generated']} generated vs {res['n_real']} real)")
    p = res["parts"]
    print("  " + "  ".join(f"{k}={v:.3f} (w {SCORE_WEIGHTS[k]})" for k, v in p.items()))
    print(f"  mean pairwise distance gen {res['mean_pairwise_gen']:.2f} vs real "
          f"{res['mean_pairwise_real']:.2f} (ratio {res['diversity_ratio']:.2f})")
    print(f"\n  {'feature':22s} {'w':>4s} {'sim':>5s} {'dist':>6s}   {'real p10/p50/p90':>24s}   "
          f"{'gen p10/p50/p90':>24s}")
    for k, v in sorted(res["features"].items(), key=lambda kv: kv[1]["similarity"]):
        r = "/".join(f"{x:.3g}" for x in v["real_p10_p50_p90"])
        g = "/".join(f"{x:.3g}" for x in v["gen_p10_p50_p90"])
        print(f"  {k:22s} {v['weight']:4.1f} {v['similarity']:5.2f} {v['distance']:6.2f}   {r:>24s}   {g:>24s}")
    print("\n  biggest gaps:", ", ".join(res["biggest_gaps"]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generator", default="engine.track_ref:generate")
    ap.add_argument("--seeds", default="0:500", help="a:b (half-open)")
    ap.add_argument("--reference", default="all", choices=["all", "kart", "circuit"])
    ap.add_argument("--json", default=None, help="write the full result here")
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split(":"))
    t0 = time.time()
    cls, widths, failed = generate_population(a.generator, range(lo, hi))
    t1 = time.time()
    Xg = population_features(cls, widths)
    res = score_features(Xg, a.reference)
    t2 = time.time()
    res["failed_seeds"] = failed
    print_report(res)
    for ref in ("kart", "circuit"):
        if ref != a.reference:
            print(f"  (score vs {ref} only: {score_features(Xg, ref)['score']:.2f})")
    print(f"\n  generate {t1 - t0:.1f}s, features+score {t2 - t1:.1f}s, failed seeds {failed}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
