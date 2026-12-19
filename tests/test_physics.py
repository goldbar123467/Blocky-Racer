"""Phase 1: batched kart physics on the GPU."""

import math

import numpy as np
import pytest
import torch

from engine import native, track_ref
from engine.track_build import SHORTCUT, WALL, build_track

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

THROTTLE, COAST, DRIFT = 0, 3, 6
LEFT, STRAIGHT, RIGHT = 0, 1, 2


def stadium(straight=36.0, radius=5.0, centre=(32.0, 32.0), n=400):
    """Two parallel straights joined by two hairpins, counter-clockwise."""
    per = 2 * straight + 2 * math.pi * radius
    pts = []
    for s in np.arange(n) * per / n:
        if s < straight:
            pts.append((-straight / 2 + s, -radius))
        elif s < straight + math.pi * radius:
            a = (s - straight) / radius - math.pi / 2
            pts.append((straight / 2 + radius * math.cos(a), radius * math.sin(a)))
        elif s < 2 * straight + math.pi * radius:
            pts.append((straight / 2 - (s - straight - math.pi * radius), radius))
        else:
            a = (s - 2 * straight - math.pi * radius) / radius + math.pi / 2
            pts.append((-straight / 2 + radius * math.cos(a), radius * math.sin(a)))
    return np.array(pts) + np.array(centre)


@pytest.fixture(scope="module")
def blob_tracks():
    return [build_track(track_ref.generate(s).cl, 64, 2.6, s) for s in range(8)]


@pytest.fixture(scope="module")
def fold_track():
    for seed in range(200):
        t = build_track(stadium(), 64, 2.0, seed)
        if t.n_shortcuts >= 1 and t.n_coins >= 3 and t.boosts >= 1:
            return t
    raise AssertionError("no seed gave the stadium a shortcut, coins and a boost pad")


def make_env(tracks, n, **kw):
    from engine.env import RacerEnv, TrackBank

    return RacerEnv(TrackBank.from_tracks(tracks), n=n, **kw)


def pursuit(env):
    """Steer at the next gate, lift when it is far off the nose."""
    bearing = env.aux[:, 4]
    steer = torch.where(bearing > 0.03, LEFT, torch.where(bearing < -0.03, RIGHT, STRAIGHT))
    mode = torch.where(bearing.abs() > 0.3, COAST, THROTTLE)
    return (mode + steer).to(torch.int64)


def test_philox_matches_reference():
    assert native.philox((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    for ctr, key in [((1, 2, 3, 4), (5, 6)), ((0xFFFFFFFF, 7, 0, 99), (0xDEADBEEF, 1))]:
        assert native.philox(ctr, key) == track_ref.philox4x32(ctr, key)


def test_reset_puts_karts_on_the_road(blob_tracks):
    env = make_env(blob_tracks, 512, seed=3)
    env.reset()
    x, y, slot = env.f("pos_x").long(), env.f("pos_y").long(), env.i("track_slot").long()
    tile = env.bank.tiles[slot, y, x]
    assert not (tile == WALL).any() and (tile != 0).all()
    assert len(torch.unique(slot)) == len(blob_tracks), "every track in the bank is used"
    assert len(torch.unique(env.i("spawn_idx"))) > 4, "random start gates"
    steps = env.i("step_count").float()
    assert steps.max() > 2000 and steps.min() < 1000, "staggered time-limit clocks"


def test_straight_line_speed(blob_tracks):
    env = make_env(blob_tracks, 64, random_start=False)
    env.reset(stagger=False)
    act = torch.full((64,), THROTTLE + STRAIGHT, dtype=torch.int64, device="cuda")
    speeds = []
    for _ in range(25):
        env.step(act)
        speeds.append(float(torch.hypot(env.f("vel_x"), env.f("vel_y")).mean()))
    assert all(b > a for a, b in zip(speeds, speeds[1:])), "accelerates from rest"
    assert 4.0 < speeds[-1] < env.params["vmax"]
    act[:] = COAST + STRAIGHT
    env.step(act, repeat=20)
    assert float(torch.hypot(env.f("vel_x"), env.f("vel_y")).mean()) < speeds[-1] - 1.0, "coasting slows down"


def test_walls_hold_under_random_actions(blob_tracks):
    env = make_env(blob_tracks, 2048, seed=1)
    env.reset()
    for _ in range(40):
        env.step(None, repeat=25)
        x, y, slot = env.f("pos_x"), env.f("pos_y"), env.i("track_slot").long()
        assert torch.isfinite(env.sf).all()
        assert (x > 0).all() and (x < 64).all() and (y > 0).all() and (y < 64).all()
        assert not (env.bank.tiles[slot, y.long(), x.long()] == WALL).any(), "a kart is inside a wall"
    assert int(env.i("n_wall").sum()) > 0, "random driving does hit walls"


def test_same_seed_same_run(blob_tracks):
    runs = []
    for _ in range(2):
        env = make_env(blob_tracks, 256, seed=11)
        env.reset()
        env.step(None, repeat=500)
        runs.append((env.sf.clone(), env.si.clone()))
    assert torch.equal(runs[0][0], runs[1][0]) and torch.equal(runs[0][1], runs[1][1])


def test_stuck_karts_respawn(blob_tracks):
    env = make_env(blob_tracks, 32, stuck_limit=300)
    env.reset(stagger=False)
    act = torch.full((32,), COAST + STRAIGHT, dtype=torch.int64, device="cuda")
    for step in range(1, 301):
        env.step(act)
        if step < 300:
            assert not env.done.any()
    assert (env.done == 1).all(), "stuck flag on the 300th idle step"
    assert (env.i("episode") == 2).all() and (env.i("ep_len") == 0).all()
    assert torch.allclose(env.info[:, env.info_names.index("ep_len")], torch.full((32,), 300.0, device="cuda"))


def test_pursuit_driver_completes_laps(blob_tracks):
    env = make_env(blob_tracks, 512, seed=5, max_steps=100000)
    env.reset(stagger=False)
    total = torch.zeros(512, device="cuda")
    for _ in range(1500):
        env.step(pursuit(env))
        total += env.reward
    laps = env.i("lap_count").float()
    assert float((laps >= 1).float().mean()) > 0.9, "a simple driver gets round"
    best = env.i("best_lap_ms")[laps >= 1].float() / 1000.0
    length = env.bank.length[env.i("track_slot").long()][laps >= 1]
    speed = length / best
    assert 3.0 < float(speed.mean()) < 14.0, "lap times are consistent with kart speeds"
    assert float(total.mean()) > 100.0


def test_shortcut_pays_the_distance_it_skips(fold_track):
    t = fold_track
    ax, ay, bx, by, s_a, gain = (float(v) for v in t.shortcuts[0])
    env = make_env([t], 4, random_start=False, max_steps=100000)
    env.reset(stagger=False)
    ds = t.length / len(t.cl)
    u = np.array([bx - ax, by - ay])
    dist = float(np.linalg.norm(u))
    u /= dist
    # Put the karts on the road just before the corridor mouth, pointing along it.
    env.f("pos_x")[:] = ax - 1.2 * u[0]
    env.f("pos_y")[:] = ay - 1.2 * u[1]
    env.f("heading")[:] = math.atan2(u[1], u[0])
    env.f("track_s")[:] = s_a
    env.i("cl_idx")[:] = int(round(s_a / ds))
    env.f("lap_prog")[:] = 0.0
    act = torch.full((4,), THROTTLE + STRAIGHT, dtype=torch.int64, device="cuda")
    on_dirt = False
    for _ in range(200):
        env.step(act)
        tile = int(env.bank.tiles[0, int(env.f("pos_y")[0]), int(env.f("pos_x")[0])])
        on_dirt |= tile == SHORTCUT
        if on_dirt and tile != SHORTCUT:
            break
    assert on_dirt, "the kart drove onto the shortcut"
    assert int(env.i("n_shortcut")[0]) == 1
    prog = float(env.f("lap_prog")[0])
    assert gain - 4.0 < prog < gain + 4.0, f"progress {prog:.1f} should be the skipped distance {gain:.1f}"
    assert gain > 2.5 * dist, "the shortcut is a real saving"
    j = int(env.i("cl_idx")[0])
    target = int(round((s_a + gain) / ds)) % len(t.cl)
    assert min((j - target) % len(t.cl), (target - j) % len(t.cl)) <= 4, "tracking resumes at the far end"


def test_coins_boost_pads_and_drift_pay(fold_track):
    env = make_env([fold_track], 256, seed=2, max_steps=100000)
    env.reset(stagger=False)
    for _ in range(1500):
        env.step(pursuit(env))
    assert int(env.i("n_coin").sum()) > 0, "coins are picked up"
    assert int(env.i("n_boost").sum()) > 0, "boost pads fire"
    assert int((env.i("n_coin") > fold_track.n_coins * (env.i("lap_count") + 1)).sum()) == 0, "one pickup per coin per lap"

    env = make_env([fold_track], 64, random_start=False)
    env.reset(stagger=False)
    act = torch.full((64,), THROTTLE + STRAIGHT, dtype=torch.int64, device="cuda")
    env.step(act, repeat=40)
    act[:] = DRIFT + LEFT
    env.step(act, repeat=14)
    assert float(env.f("drift_charge").mean()) > 0.33
    before = torch.hypot(env.f("vel_x"), env.f("vel_y")).clone()
    act[:] = THROTTLE + STRAIGHT
    env.step(act)
    after = torch.hypot(env.f("vel_x"), env.f("vel_y"))
    assert (env.i("n_drift") >= 1).all() and float((after - before).mean()) > 1.0, "releasing a drift pays a boost"


def test_step_is_zero_copy(blob_tracks):
    env = make_env(blob_tracks, 1024)
    env.reset()
    ptrs = [t.data_ptr() for t in (env.sf, env.si, env.reward, env.done, env.aux)]
    allocated = torch.cuda.memory_allocated()
    env.step(None, repeat=10)
    native.sync()
    assert ptrs == [t.data_ptr() for t in (env.sf, env.si, env.reward, env.done, env.aux)]
    assert torch.cuda.memory_allocated() == allocated


def test_observation_render(blob_tracks):
    env = make_env(blob_tracks, 64, seed=9)
    env.reset()
    for _ in range(60):
        env.step(pursuit(env))
    ptr = env.obs.data_ptr()
    obs = env.render()
    assert obs.shape == (64, 4, 64, 64) and obs.dtype == torch.uint8 and obs.data_ptr() == ptr
    rgb, mask = obs[:, :3].float(), obs[:, 3].float()
    # The kart is drawn at a fixed place in the ego view: white nose, cyan body.
    row, col = int(64 * 0.72), 32
    patch = rgb[:, :, row - 4:row + 2, col - 2:col + 2]
    assert (patch.amax(dim=(1, 2, 3)) == 255).all()
    # The tactical mask brightens in the driving direction: up the screen, on the road.
    ahead, behind = mask[:, row - 14:row - 6, col - 1:col + 2], mask[:, row + 4:row + 10, col - 1:col + 2]
    on_road = (ahead.amin(dim=(1, 2)) >= 40) & (behind.amin(dim=(1, 2)) >= 40)
    assert int(on_road.sum()) > 20
    brighter = (ahead.mean(dim=(1, 2)) > behind.mean(dim=(1, 2)) + 10)[on_road]
    assert float(brighter.float().mean()) > 0.9  # a kart knocked sideways by a wall is the exception
    # Walls and road are both in view and clearly apart in the picture.
    assert float((mask == 0).float().mean()) > 0.05 and float((mask >= 40).float().mean()) > 0.1
    env2 = make_env(blob_tracks, 64, seed=9, ego_view=False)
    env2.reset()
    assert not torch.equal(env2.render(), obs)


def test_generated_tracks_are_drivable():
    """The real generator's tracks: a centreline-following driver laps nearly all of them."""
    from engine.env import follow_centreline
    from engine.trackgen import make_track

    tracks = [make_track(s) for s in range(1_000_000, 1_000_032)]
    assert sum(t.n_shortcuts > 0 for t in tracks) >= 5 and all(t.n_coins > 0 for t in tracks)
    env = make_env(tracks, 512, seed=7, max_steps=100000, stuck_limit=100000, random_start=False)
    env.reset(stagger=False)
    for _ in range(3000):
        env.step(follow_centreline(env))
    lapped = env.i("lap_count") >= 1
    slots = env.i("track_slot").long()
    per_track = torch.zeros(len(tracks), device="cuda").index_add_(0, slots, lapped.float())
    count = torch.zeros(len(tracks), device="cuda").index_add_(0, slots, torch.ones_like(lapped, dtype=torch.float32))
    done_share = per_track[count > 0] / count[count > 0]
    assert float((done_share > 0.5).float().mean()) >= 0.95, f"tracks nobody can lap: {done_share.cpu().tolist()}"
    assert int(env.i("n_coin").sum()) > 0 and int(env.i("n_boost").sum()) > 0
