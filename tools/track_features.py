"""Shape features of a closed race-track centerline, in track-width units.

Every function here takes a closed centerline `cl` as an (N, 2) array (no repeated end
point, any units, any direction, any start point) and the FULL track width `width` in the
same units. All lengths are divided by the width first, so a real kart circuit in metres
(width 8 m) and one of our tile tracks (width 2 * HALF_WIDTH = 5.2 tiles) are directly
comparable. All features are invariant to translation, rotation, uniform scaling of
(cl, width) together, start point and travel direction.

Pipeline
--------
1. `prepare`: divide by width, resample at equal arc length with spacing DS_W = 0.25
   widths (at least 64 points), orient counter-clockwise (positive signed area).
2. `curvature`: kappa_i = wrapped heading change at point i / DS_W, in 1/width
   (kappa = 1 means a radius of one track width). It is smoothed with a circular Gaussian
   of sigma SMOOTH_W = 0.5 widths, which keeps the total turning exactly 2*pi and removes
   the vertex noise of coarse polylines (OSM, GeoJSON).
3. `segment`: hysteresis labelling into straight (0), left (+1) and right (-1) corners:
   a straight becomes a corner when |kappa| > K_IN = 1/8 (radius < 8 widths); a corner
   ends when kappa * sign < K_OUT = 1/16 (radius > 16 widths, or turning the other way).
   Clean-up, in this order: (a) corners turning less than MIN_CORNER_DEG = 10 degrees
   become straight; (b) a straight shorter than MERGE_GAP_W = 1 width between two corners
   of the same sign is absorbed (one compound corner); (c) adjacent runs of equal label are
   joined. A loop with no straight at all is one corner (a circle is one 360 deg corner).
4. Runs become tokens (kind 'S'/'L'/'R', arc length in widths, signed turning angle in
   degrees, mean radius = arc / |angle| in widths). L/R are relative to the
   counter-clockwise orientation of step 1, i.e. 'L' turns the same way as the loop as a
   whole. Token lists start at the beginning of the longest straight.

Features (`features(cl, width)` returns all of them as floats)
------------------------------------------------------------
lap_w               lap length in widths.
straight_frac       fraction of the lap arc labelled straight.
longest_straight_w  longest straight run, widths.  longest_straight_frac = it / lap_w.
n_corners           number of corner runs.  corner_density = n_corners per 100 widths.
n_kinks / n_medium / n_ninety / n_sharp / n_hairpins
                    corners with |angle| in [10,30), [30,75), [75,120), [120,150),
                    [150, inf) degrees.  frac_* = the same divided by n_corners (0 if none).
angle_mean_deg, angle_p90_deg
                    mean and 90th percentile of the corners' |angle|.
radius_median_w     median over corners of the mean corner radius (arc/|angle|), widths.
radius_p10_w        10th percentile of the same.
radius_min_w        1 / max |kappa| over the whole lap (tightest smoothed radius), widths.
minority_turn_frac  left/right balance: total |turning| in the direction opposite to the
                    loop's net rotation, divided by total |turning| (0 = always turning the
                    same way, as on an oval; it can never reach 0.5 because the net
                    rotation is one full turn).
n_chicanes          esses/chicanes: consecutive corners of opposite sign, each turning at
                    least 20 degrees, separated by a straight of at most CHICANE_GAP_W = 3
                    widths (or touching).  Counted once per adjacent pair.
total_turn_rev      sum |kappa| ds / (2 pi): total absolute turning in full revolutions.
kappa_rms           RMS of kappa (1/width).
kappa_corr_len_w    curvature autocorrelation length: the first lag (widths) where the
                    circular autocorrelation of (kappa - mean) falls below 1/e. Short =
                    busy, flicking track; long = few long sweeping bends.
compactness         isoperimetric quotient 4 pi A / L^2 (1 = circle, small = thin/twisty).
aspect              short/long extent of the centerline along its principal axes (PCA).
min_clear_w         minimum distance between two centerline points more than CLEAR_ARC_W
                    = 4 widths apart along the lap, widths (1 width = roads touching edge to
                    edge; hairpin legs give about 2 * radius).
n_crossings         self-intersections of the centerline (bridges / figure-of-eight).
"""

from __future__ import annotations

import math

import numpy as np

DS_W = 0.25
SMOOTH_W = 0.5
K_IN = 1.0 / 8.0
K_OUT = 1.0 / 16.0
MIN_CORNER_DEG = 10.0
MERGE_GAP_W = 1.0
CHICANE_GAP_W = 3.0
CHICANE_MIN_DEG = 20.0
CLEAR_ARC_W = 4.0
ANGLE_BINS = (10.0, 30.0, 75.0, 120.0, 150.0, 1e9)
ANGLE_NAMES = ("kinks", "medium", "ninety", "sharp", "hairpins")
HIST_EDGES = np.array([0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 270, 1e9])

FEATURE_NAMES = (
    "lap_w", "straight_frac", "longest_straight_w", "longest_straight_frac", "n_corners",
    "corner_density", "n_kinks", "n_medium", "n_ninety", "n_sharp", "n_hairpins", "frac_kinks",
    "frac_medium", "frac_ninety", "frac_sharp", "frac_hairpins", "angle_mean_deg",
    "angle_p90_deg", "radius_median_w", "radius_p10_w", "radius_min_w", "minority_turn_frac",
    "n_chicanes", "total_turn_rev", "kappa_rms", "kappa_corr_len_w", "compactness", "aspect",
    "min_clear_w", "n_crossings",
)


# ---- geometry ----------------------------------------------------------------------
def _signed_area(p: np.ndarray) -> float:
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def prepare(cl: np.ndarray, width: float, ds_w: float = DS_W) -> np.ndarray:
    """Closed centerline -> (n, 2) points in widths, spacing ds_w, counter-clockwise."""
    p = np.asarray(cl, dtype=np.float64) / float(width)
    if np.linalg.norm(p[-1] - p[0]) < 1e-9:
        p = p[:-1]
    if _signed_area(p) < 0:
        p = p[::-1]
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = cum[-1]
    n = max(64, int(round(length / ds_w)))
    t = np.arange(n) * (length / n)
    return np.stack([np.interp(t, cum, q[:, 0]), np.interp(t, cum, q[:, 1])], axis=1)


def _gauss_circular(x: np.ndarray, sigma: float) -> np.ndarray:
    n = len(x)
    if sigma <= 0:
        return x
    k = np.fft.rfftfreq(n) * 2 * np.pi
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-0.5 * (sigma * k) ** 2), n)


def curvature(p: np.ndarray, smooth_w: float = SMOOTH_W) -> tuple[np.ndarray, float]:
    """Signed curvature (1/width) at each point of a prepared loop, and the spacing ds."""
    d = np.roll(p, -1, axis=0) - p
    ds = float(np.mean(np.linalg.norm(d, axis=1)))
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.angle(np.exp(1j * (th - np.roll(th, 1))))
    kappa = dth / ds
    return _gauss_circular(kappa, smooth_w / ds), ds


# ---- segmentation ------------------------------------------------------------------
def _runs(labels: np.ndarray) -> list[list[int]]:
    """Circular runs of equal label as [label, start, length]; starts at a label change."""
    n = len(labels)
    change = np.nonzero(labels != np.roll(labels, 1))[0]
    if len(change) == 0:
        return [[int(labels[0]), 0, n]]
    runs = []
    for a, b in zip(change, np.append(change[1:], change[0] + n)):
        runs.append([int(labels[a]), int(a), int(b - a)])
    return runs


def _join(runs: list[list[int]], n: int) -> list[list[int]]:
    out: list[list[int]] = []
    for r in runs:
        if out and out[-1][0] == r[0]:
            out[-1][2] += r[2]
        else:
            out.append(list(r))
    if len(out) > 1 and out[0][0] == out[-1][0]:
        out[-1][2] += out[0][2]
        out = out[1:]
    if len(out) == 1:
        out[0][2] = n
    return out


def segment(kappa: np.ndarray, ds: float) -> list[list[int]]:
    """Hysteresis segmentation -> runs [label, start, length] (label 0 / +1 / -1)."""
    n = len(kappa)
    absk = np.abs(kappa)
    calm = np.nonzero(absk < K_OUT)[0]
    if len(calm) == 0:
        labels = np.where(kappa >= 0, 1, -1)
    else:
        labels = np.zeros(n, dtype=np.int64)
        start = int(calm[0])
        state = 0
        for j in range(n):
            i = (start + j) % n
            k = kappa[i]
            if state == 0:
                if abs(k) > K_IN:
                    state = 1 if k > 0 else -1
            elif state * k < K_OUT:
                state = 0
                if abs(k) > K_IN:
                    state = 1 if k > 0 else -1
            labels[i] = state
    runs = _runs(labels)

    def angle(r):
        idx = (r[1] + np.arange(r[2])) % n
        return math.degrees(float(kappa[idx].sum() * ds))

    # (a) tiny corners -> straight
    for r in runs:
        if r[0] != 0 and abs(angle(r)) < MIN_CORNER_DEG and len(runs) > 1:
            r[0] = 0
    runs = _join(runs, n)
    # (b) short straight between same-sign corners -> absorbed
    if len(runs) >= 3:
        m = len(runs)
        for i, r in enumerate(runs):
            if r[0] == 0 and r[2] * ds < MERGE_GAP_W:
                a, b = runs[(i - 1) % m][0], runs[(i + 1) % m][0]
                if a == b and a != 0:
                    r[0] = a
        runs = _join(runs, n)
    # a single remaining run of label 0 with nonzero turning (can't happen for a closed
    # loop, which turns 360 deg) -> keep as is
    return runs


def tokens(cl: np.ndarray, width: float) -> list[tuple[str, float, float, float]]:
    """The lap as tokens (kind, arc_w, signed_angle_deg, mean_radius_w), starting at the
    beginning of the longest straight (or at the corner start if there is none)."""
    p = prepare(cl, width)
    kappa, ds = curvature(p)
    return _tokens_from(kappa, ds, segment(kappa, ds))


def _tokens_from(kappa, ds, runs):
    n = len(kappa)
    toks = []
    for lab, s, ln in runs:
        idx = (s + np.arange(ln)) % n
        arc = ln * ds
        ang = math.degrees(float(kappa[idx].sum() * ds))
        if lab == 0:
            toks.append(("S", arc, ang, float("inf")))
        else:
            rad = arc / max(abs(math.radians(ang)), 1e-9)
            toks.append(("L" if lab > 0 else "R", arc, ang, rad))
    straights = [i for i, t in enumerate(toks) if t[0] == "S"]
    if straights:
        i0 = max(straights, key=lambda i: toks[i][1])
        toks = toks[i0:] + toks[:i0]
    return toks


# ---- whole-lap measures ------------------------------------------------------------
def _pairwise_min_clear(p: np.ndarray, ds: float) -> float:
    n = len(p)
    k = int(math.ceil(CLEAR_ARC_W / ds))
    if 2 * k >= n:
        return float("nan")
    best = np.inf
    idx = np.arange(n)
    for a in range(0, n, 512):
        b = min(n, a + 512)
        d = np.linalg.norm(p[a:b, None, :] - p[None, :, :], axis=2)
        sep = np.abs(idx[a:b, None] - idx[None, :])
        sep = np.minimum(sep, n - sep)
        d[sep <= k] = np.inf
        best = min(best, float(d.min()))
    return best


def _crossings(p: np.ndarray) -> int:
    """Count proper intersections between non-adjacent segments (chunked, vectorised)."""
    a = p
    r = np.roll(p, -1, axis=0) - p
    n = len(p)
    lo = np.minimum(a, a + r)
    hi = np.maximum(a, a + r)
    total = 0
    idx = np.arange(n)
    for s in range(0, n, 256):
        e = min(n, s + 256)
        ia = idx[s:e, None]
        # bbox prefilter
        ov = (
            (lo[s:e, None, 0] <= hi[None, :, 0]) & (hi[s:e, None, 0] >= lo[None, :, 0])
            & (lo[s:e, None, 1] <= hi[None, :, 1]) & (hi[s:e, None, 1] >= lo[None, :, 1])
        )
        sep = np.abs(ia - idx[None, :])
        sep = np.minimum(sep, n - sep)
        ov &= sep > 1
        ov &= idx[None, :] > ia  # count each pair once
        ii, jj = np.nonzero(ov)
        if len(ii) == 0:
            continue
        ii = ii + s
        pr, rr, qq, ss = a[ii], r[ii], a[jj], r[jj]
        rxs = rr[:, 0] * ss[:, 1] - rr[:, 1] * ss[:, 0]
        qp = qq - pr
        ok = np.abs(rxs) > 1e-12
        den = np.where(ok, rxs, 1.0)
        t = (qp[:, 0] * ss[:, 1] - qp[:, 1] * ss[:, 0]) / den
        u = (qp[:, 0] * rr[:, 1] - qp[:, 1] * rr[:, 0]) / den
        total += int(np.sum(ok & (t > 0) & (t <= 1) & (u > 0) & (u <= 1)))
    return total


def _corr_len(kappa: np.ndarray, ds: float) -> float:
    x = kappa - kappa.mean()
    f = np.fft.rfft(x)
    ac = np.fft.irfft(np.abs(f) ** 2, len(x))
    if ac[0] <= 1e-12:
        return float(len(x) * ds / 2)
    ac = ac / ac[0]
    below = np.nonzero(ac[: len(x) // 2] < 1 / math.e)[0]
    if len(below) == 0:
        return float(len(x) // 2 * ds)
    i = int(below[0])  # linear interpolation of the 1/e crossing between lag i-1 and i
    a, b = ac[i - 1], ac[i]
    frac = (a - 1 / math.e) / (a - b) if a != b else 0.0
    return float((i - 1 + frac) * ds)


def features(cl: np.ndarray, width: float) -> dict[str, float]:
    p = prepare(cl, width)
    kappa, ds = curvature(p)
    runs = segment(kappa, ds)
    toks = _tokens_from(kappa, ds, runs)
    return _features_from(p, kappa, ds, toks)


def _features_from(p, kappa, ds, toks) -> dict[str, float]:
    n = len(p)
    lap = n * ds
    straights = [t[1] for t in toks if t[0] == "S"]
    corners = [t for t in toks if t[0] != "S"]
    ang = np.array([abs(t[2]) for t in corners]) if corners else np.zeros(0)
    rad = np.array([t[3] for t in corners]) if corners else np.zeros(0)
    nc = len(corners)
    f: dict[str, float] = {}
    f["lap_w"] = lap
    f["straight_frac"] = sum(straights) / lap
    f["longest_straight_w"] = max(straights) if straights else 0.0
    f["longest_straight_frac"] = f["longest_straight_w"] / lap
    f["n_corners"] = float(nc)
    f["corner_density"] = 100.0 * nc / lap
    for name, lo, hi in zip(ANGLE_NAMES, ANGLE_BINS[:-1], ANGLE_BINS[1:]):
        c = float(np.sum((ang >= lo) & (ang < hi))) if nc else 0.0
        if name == "kinks":
            c = float(np.sum(ang < hi)) if nc else 0.0  # merged corners can sit just under 10
        f["n_" + name] = c
        f["frac_" + name] = c / nc if nc else 0.0
    f["angle_mean_deg"] = float(ang.mean()) if nc else 0.0
    f["angle_p90_deg"] = float(np.percentile(ang, 90)) if nc else 0.0
    f["radius_median_w"] = float(np.median(rad)) if nc else float("nan")
    f["radius_p10_w"] = float(np.percentile(rad, 10)) if nc else float("nan")
    f["radius_min_w"] = 1.0 / max(float(np.abs(kappa).max()), 1e-9)
    tot = float(np.abs(kappa).sum() * ds)
    neg = float(-kappa[kappa < 0].sum() * ds)  # counter-clockwise loop: net turning is +
    f["minority_turn_frac"] = neg / tot if tot > 0 else 0.0
    nch = 0
    m = len(toks)
    if m >= 2:
        for i in range(m):
            a = toks[i]
            if a[0] == "S":
                continue
            j = (i + 1) % m
            gap = 0.0
            if toks[j][0] == "S":
                gap = toks[j][1]
                j = (j + 1) % m
            b = toks[j]
            if j == i or b[0] == "S" or b[0] == a[0]:
                continue
            if gap <= CHICANE_GAP_W and abs(a[2]) >= CHICANE_MIN_DEG and abs(b[2]) >= CHICANE_MIN_DEG:
                nch += 1
    f["n_chicanes"] = float(nch)
    f["total_turn_rev"] = tot / (2 * math.pi)
    f["kappa_rms"] = float(np.sqrt(np.mean(kappa**2)))
    f["kappa_corr_len_w"] = _corr_len(kappa, ds)
    f["compactness"] = 4 * math.pi * abs(_signed_area(p)) / lap**2
    c = p - p.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    proj = c @ v
    ext = proj.max(axis=0) - proj.min(axis=0)
    f["aspect"] = float(ext.min() / max(ext.max(), 1e-9))
    f["min_clear_w"] = _pairwise_min_clear(p, ds)
    f["n_crossings"] = float(_crossings(p))
    return f


def features_and_tokens(cl: np.ndarray, width: float):
    p = prepare(cl, width)
    kappa, ds = curvature(p)
    toks = _tokens_from(kappa, ds, segment(kappa, ds))
    return _features_from(p, kappa, ds, toks), toks


def angle_histogram(toks) -> np.ndarray:
    ang = [abs(t[2]) for t in toks if t[0] != "S"]
    return np.histogram(ang, HIST_EDGES)[0]


def main() -> None:
    """Compute features + tokens for every real track; write tokens.json and features.npz."""
    import json
    from pathlib import Path

    from tools.real_tracks import load_npz

    root = Path(__file__).resolve().parents[1]
    tracks = load_npz()
    rows, tok_out = [], []
    for t in tracks:
        f, toks = features_and_tokens(t["cl"], t["width"])
        rows.append([f[k] for k in FEATURE_NAMES])
        tok_out.append(dict(
            name=t["name"], source=t["source"], category=t["category"], width_m=t["width"],
            lap_w=round(f["lap_w"], 2),
            tokens=[[k, round(a, 2), round(g, 1), None if math.isinf(r) else round(r, 2)]
                    for k, a, g, r in toks],
        ))
    out = root / "data" / "real_tracks"
    with open(out / "tokens.json", "w") as fh:
        json.dump(dict(
            format="tokens: [kind S/L/R, arc length in widths, signed angle deg (+ = same way as "
                   "the loop, loops are counter-clockwise), mean radius in widths or null]",
            tracks=tok_out), fh, indent=0, ensure_ascii=False)
    np.savez_compressed(out / "features.npz", names=np.array(FEATURE_NAMES), X=np.array(rows),
                        category=np.array([t["category"] for t in tracks]),
                        name=np.array([t["name"] for t in tracks]))
    X = np.array(rows)
    print(f"{'feature':24s} {'p10':>8s} {'median':>8s} {'p90':>8s}")
    for j, k in enumerate(FEATURE_NAMES):
        q = np.nanpercentile(X[:, j], [10, 50, 90])
        print(f"{k:24s} {q[0]:8.3f} {q[1]:8.3f} {q[2]:8.3f}")
    print(f"wrote tokens.json and features.npz for {len(tracks)} tracks")


if __name__ == "__main__":
    main()
