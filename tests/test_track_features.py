"""Feature extraction on shapes with known answers, plus invariances and the scorer."""

import math

import numpy as np
import pytest

from tools.track_features import features, tokens


def circle(r=5.0, n=400):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def stadium(straight=20.0, r=3.0, n=800):
    """Two straights joined by two semicircles (counter-clockwise), arc-length sampled."""
    L = 2 * straight + 2 * math.pi * r
    s = np.linspace(0, L, n, endpoint=False)
    pts = []
    for v in s:
        if v < straight:
            pts.append((v - straight / 2, -r))
        elif v < straight + math.pi * r:
            a = -math.pi / 2 + (v - straight) / r
            pts.append((straight / 2 + r * math.cos(a), r * math.sin(a)))
        elif v < 2 * straight + math.pi * r:
            pts.append((straight / 2 - (v - straight - math.pi * r), r))
        else:
            a = math.pi / 2 + (v - 2 * straight - math.pi * r) / r
            pts.append((-straight / 2 + r * math.cos(a), r * math.sin(a)))
    return np.array(pts)


def test_circle_is_one_full_corner():
    f = features(circle(5.0), 1.0)
    assert f["straight_frac"] == 0.0
    assert f["n_corners"] == 1
    toks = tokens(circle(5.0), 1.0)
    assert len(toks) == 1 and toks[0][0] == "L"
    assert abs(toks[0][2] - 360.0) < 1.0
    assert abs(toks[0][3] - 5.0) < 0.05
    assert abs(f["compactness"] - 1.0) < 1e-3
    assert f["minority_turn_frac"] < 1e-6


def test_big_circle_is_all_straight():
    # radius 40 widths is gentler than K_OUT (16 widths): flat out, all "straight"
    f = features(circle(40.0), 1.0)
    assert f["n_corners"] == 0 and f["straight_frac"] == 1.0


def test_stadium_counts():
    f = features(stadium(20.0, 3.0), 1.0)
    assert f["n_corners"] == 2
    assert f["n_hairpins"] == 2
    lap = 40 + 6 * math.pi
    assert abs(f["lap_w"] - lap) < 0.1
    # smoothing (sigma 0.5 w) shaves a little off each straight end
    assert abs(f["straight_frac"] - 40 / lap) < 0.05
    assert abs(f["longest_straight_w"] - 20) < 1.5
    assert f["n_chicanes"] == 0
    # nearest pair > 4 widths apart along the lap sits inside a semicircle:
    # chord 2 r sin(4 / (2 r)) = 3.71 (slightly more after resampling/rounding of k)
    assert 3.6 < f["min_clear_w"] < 4.2
    assert f["n_crossings"] == 0


def test_invariances():
    base = features(stadium(15.0, 2.5), 1.0)
    rot = np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
    variants = [
        features(stadium(15.0, 2.5) * 7.3, 7.3),  # scale (cl and width together)
        features(stadium(15.0, 2.5) @ rot.T + 100.0, 1.0),  # rotation + translation
        features(stadium(15.0, 2.5)[::-1], 1.0),  # direction
        features(np.roll(stadium(15.0, 2.5), 137, axis=0), 1.0),  # start point
    ]
    for v in variants:
        for k in ("lap_w", "n_corners", "n_hairpins", "compactness", "aspect", "min_clear_w"):
            assert v[k] == pytest.approx(base[k], rel=1e-2, abs=1e-2), k
        assert v["straight_frac"] == pytest.approx(base["straight_frac"], abs=0.02)


def test_esses_counted_as_chicane():
    # a rounded rectangle with an S-bend pushed into one long side
    s = stadium(30.0, 3.0, n=1200)
    x, y = s[:, 0], s[:, 1]
    bump = (y < 0) & (np.abs(x) < 6)
    y = y.copy()
    y[bump] += 2.5 * np.sin(np.pi * x[bump] / 6) * np.cos(np.pi * x[bump] / 12) ** 2
    f = features(np.stack([x, y], 1), 1.0)
    assert f["n_chicanes"] >= 1
    assert f["minority_turn_frac"] > 0.05


def test_score_population_runs_and_is_deterministic():
    from tools.track_score import score_population

    rng = np.random.default_rng(1)
    cls = [stadium(rng.uniform(10, 30), rng.uniform(2, 4)) for _ in range(12)]
    a = score_population(cls, 1.0)
    b = score_population(cls, 1.0)
    assert a == b
    assert 0 <= a["score"] <= 100
    assert set(a["parts"]) == {"marginal", "diversity", "precision", "coverage"}
