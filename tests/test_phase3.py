"""Phase 3: policy, static-buffer PPO, telemetry."""

import math
import time

import pytest
import torch

from engine.env import RacerEnv, TrackBank
from engine.policy import N_ACTIONS, Policy, load_policy
from engine.ppo_trainer import Config, Trainer
from engine.telemetry import Telemetry, compact, connect
from engine.trackgen import make_track

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def bank():
    return TrackBank.from_tracks([make_track(s) for s in (1000017, 3)])


@pytest.mark.parametrize("backbone", ["nature", "impala"])
def test_policy_shapes_and_bf16(backbone):
    policy = Policy(backbone).cuda()
    obs = torch.randint(0, 255, (16, 4, 64, 64), dtype=torch.uint8, device="cuda")
    aux = torch.randn(16, 6, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, value = policy(obs, aux)
    assert logits.shape == (16, N_ACTIONS) and value.shape == (16,)
    assert logits.dtype == torch.float32 and value.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    # A fresh policy is close to uniform over the nine actions.
    entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
    assert entropy > 0.98 * math.log(N_ACTIONS)


def test_render_into_rollout_buffer(bank):
    env = RacerEnv(bank, n=8, seed=1)
    env.reset()
    buf = torch.zeros((3, 8, 4, 64, 64), dtype=torch.uint8, device="cuda")
    env.render(buf[1])
    assert torch.equal(buf[1], env.render())
    assert buf[0].sum() == 0 and buf[2].sum() == 0
    with pytest.raises(ValueError):
        env.render(torch.zeros((8, 4, 32, 32), dtype=torch.uint8, device="cuda"))


def test_episode_summary_columns(bank):
    env = RacerEnv(bank, n=32, seed=2, max_steps=40)
    env.reset(stagger=False)
    for _ in range(40):
        env.step(None)
    names = env.info_names
    assert names[:4] == ["ep_return", "ep_len", "laps", "best_lap_s"]
    assert (env.done != 0).all()
    assert torch.all(env.info[:, names.index("ep_len")] == 40)
    assert torch.all(env.info[:, names.index("done_flag")] == 2)           # time limit
    assert set(env.info[:, names.index("track_slot")].tolist()) <= {0.0, 1.0}


def test_ppo_learns_and_buffers_stay_put(bank, tmp_path):
    cfg = Config(n_envs=256, horizon=32, compile=False, run="test")
    tel = Telemetry(root=tmp_path, flush_seconds=0.2)
    trainer = Trainer(bank, cfg, tel)
    ptr = trainer.obs.data_ptr()
    first = trainer.step()
    for _ in range(11):
        last = trainer.step()
    assert trainer.obs.data_ptr() == ptr, "rollout buffers must never be reallocated"
    assert last["total_steps"] == 12 * 256 * 32 * cfg.repeat
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "explained_variance", "sps"):
        assert math.isfinite(last[key]), key
    # Twelve small updates are enough to move off the uniform policy and to earn more.
    assert last["entropy"] < first["entropy"] - 0.02
    assert last["reward_mean"] > first["reward_mean"]

    path = tmp_path / "ck.pt"
    trainer.checkpoint(path, last)
    policy, meta = load_policy(path)
    assert meta["update"] == 12 and meta["backbone"] == "nature"
    obs, aux = trainer.obs[0], trainer.aux[0]
    with torch.no_grad():
        a, _ = policy(obs, aux)
        b, _ = trainer.policy(obs, aux)
    assert torch.allclose(a, b)

    tel.close()
    con = connect(tmp_path)
    assert con.execute("SELECT count(*), max(update) FROM updates WHERE run = 'test'").fetchone() == (12, 12)
    con.close()


def test_telemetry_parquet_roundtrip(tmp_path):
    import numpy as np

    tel = Telemetry(root=tmp_path, flush_seconds=0.1)
    names = ["ep_return", "ep_len", "laps", "best_lap_s", "track_slot", "done_flag", "n_wall", "n_boost", "n_drift",
             "n_coin", "n_shortcut", "n_clean"]
    for u in range(1, 4):
        tel.log_update(dict(run="r", update=u, sps=1000.0 * u, lap_time_s=float("nan") if u == 1 else 30.0 - u))
        rows = np.array([[10.0 * u, 600, 2, 21.5, 1, 2, 3, 1, 0, 4, 0, 1], [5.0, 300, 0, 0.0, 0, 1, 9, 0, 0, 0, 0, 0]], dtype=np.float32)
        tel.log_episodes("r", u, names, rows, [111, 222])
        time.sleep(0.15)
    tel.close()
    files = list((tmp_path / "updates").glob("*.parquet"))
    assert files, "nothing was written"
    con = connect(tmp_path)
    assert con.execute("SELECT count(*) FROM updates").fetchone()[0] == 3
    assert con.execute("SELECT count(*), sum(laps), min(seed), max(seed) FROM episodes").fetchone() == (6, 6, 111, 222)
    assert con.execute("SELECT current_setting('memory_limit')").fetchone()[0].replace(" ", "") in ("1.0GiB", "1GB", "953.6MiB")
    con.close()
    compact(tmp_path)
    assert len(list((tmp_path / "updates").glob("*.parquet"))) == 1
    con = connect(tmp_path)
    assert con.execute("SELECT count(*) FROM episodes").fetchone()[0] == 6
    con.close()
