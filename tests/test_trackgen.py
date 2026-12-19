"""The track generator: valid, repeatable, varied, and scored against real circuits."""

import numpy as np

from engine.track_build import ASPHALT, COIN, SHORTCUT, WALL
from engine.trackgen import GRID, HALF_WIDTH, generate, make_track
from tools.trackgen_eval import check, evaluate


def test_layouts_pass_the_hard_rules():
    for seed in list(range(40)) + list(range(1_000_000, 1_000_020)):
        why, _ = check(np.asarray(generate(seed).cl, dtype=np.float64), GRID, HALF_WIDTH)
        assert why is None, f"seed {seed}: {why}"


def test_same_seed_same_track():
    a, b = make_track(123), make_track(123)
    assert np.array_equal(a.tiles, b.tiles) and np.array_equal(a.cl, b.cl)
    assert np.array_equal(a.shortcuts, b.shortcuts) and np.array_equal(a.coins, b.coins)
    assert not np.array_equal(a.tiles, make_track(124).tiles)


def test_track_features():
    tracks = [make_track(s) for s in range(60)]
    assert {t.info["family"] for t in tracks} == {"skeleton", "chain"}
    assert len({t.difficulty for t in tracks}) >= 4, "star ratings spread out"
    assert sum(t.n_shortcuts > 0 for t in tracks) >= 10, "shortcuts are common but not universal"
    assert sum(t.n_shortcuts == 0 for t in tracks) >= 10
    for t in tracks:
        assert t.tiles.shape == (GRID, GRID) and (t.tiles == ASPHALT).sum() > 300
        assert (t.tiles == COIN).sum() == t.n_coins
        for ax, ay, bx, by, _, gain in t.shortcuts[t.shortcuts[:, 5] > 0]:
            assert gain > 2.5 * np.hypot(bx - ax, by - ay)
            mid = t.tiles[int((ay + by) / 2), int((ax + bx) / 2)]
            assert mid == SHORTCUT, "the corridor is open in the middle"
        # The road is closed in: no asphalt on the map edge.
        edge = np.concatenate([t.tiles[0], t.tiles[-1], t.tiles[:, 0], t.tiles[:, -1]])
        assert not np.isin(edge, (ASPHALT, COIN, SHORTCUT)).any()
        assert (t.tiles == WALL).sum() > 200


def test_score_against_real_tracks():
    """The old blob generator scored 24; this must stay well clear of that."""
    out = evaluate("engine.trackgen", range(40000, 40200), "g96")
    assert out["valid_frac"] == 1.0 and out["same_seed"]
    assert out["final"] > 50.0, out["final"]
