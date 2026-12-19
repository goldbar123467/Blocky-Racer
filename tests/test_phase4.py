"""Phase 4: odds, the frame format, and the race room (without the web server)."""

import json
import struct

import numpy as np
import pytest
import torch

from engine import odds_engine


def test_elo_is_zero_sum_and_orders_winner_first():
    ratings = {"a": 1500.0, "b": 1500.0, "c": 1500.0}
    new = odds_engine.update_ratings(ratings, ["a", "b", "c"])
    assert new["a"] > new["b"] > new["c"]
    assert abs(sum(new.values()) - 4500.0) < 1e-6
    assert ratings == {"a": 1500.0, "b": 1500.0, "c": 1500.0}, "input must not be modified"
    # Karts sharing a policy do not rate against each other.
    assert odds_engine.update_ratings({"a": 1500.0}, ["a", "a", "a"]) == {"a": 1500.0}
    # An upset moves ratings more than an expected result.
    fav = {"a": 1700.0, "b": 1300.0}
    expected = odds_engine.update_ratings(fav, ["a", "b"])["a"] - 1700.0
    upset = 1300.0 - odds_engine.update_ratings(fav, ["b", "a"])["a"] + 400.0
    assert 0 < expected < upset


def test_win_probabilities():
    even = odds_engine.win_probabilities([1500] * 4, [10, 10, 10, 10], [0, 0, 0, 0], 900, 10)
    assert all(abs(p - 0.25) < 1e-9 for p in even)
    lead = odds_engine.win_probabilities([1500] * 4, [200, 180, 180, 180], [0, 0, 0, 0], 900, 10)
    assert abs(sum(lead) - 1) < 1e-9 and lead[0] == max(lead)
    # The same 20-tile lead is worth more near the finish.
    late = odds_engine.win_probabilities([1500] * 4, [880, 860, 860, 860], [0, 0, 0, 0], 900, 10)
    assert late[0] > lead[0]
    # Rating matters at the start; the critic nudges it.
    rated = odds_engine.win_probabilities([1700, 1500], [0, 0], [0, 0], 900, 10)
    assert rated[0] > 0.7
    critic = odds_engine.win_probabilities([1500, 1500], [0, 0], [2.0, 1.0], 900, 10)
    assert critic[0] > critic[1]


def test_moneyline():
    assert odds_engine.moneyline(0.5) == -100
    assert odds_engine.moneyline(0.64) == -178
    assert odds_engine.moneyline(0.29) == 245
    assert odds_engine.moneyline(0.0) > 0 and odds_engine.moneyline(1.0) < 0


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@needs_cuda
def test_race_room_track_message_and_frames(tmp_path, monkeypatch):
    from engine import server

    monkeypatch.setattr(server, "DATA", tmp_path)                # no checkpoints: the karts drive at random
    real_store = server.Store
    monkeypatch.setattr(server, "Store", lambda: real_store(tmp_path / "t.duckdb"))
    monkeypatch.setattr(server, "COUNTDOWN_S", 0.0)
    room = server.RaceRoom()
    room.request_seed(1000017)

    # Run the race loop in this thread for a few ticks.
    ticks = {"n": 0}
    real_pack = room._pack

    def pack(*a, **k):
        ticks["n"] += 1
        if ticks["n"] >= 20:
            room.stop = True
        return real_pack(*a, **k)

    room._pack = pack
    room._race()

    msg = json.loads(room.track_msg)
    assert msg["type"] == "track" and msg["meta"]["seed"] == 1000017 and msg["meta"]["pool"] == "championship"
    assert msg["grid"] == 96 and len(msg["tiles"]) == 96 * 96 and len(msg["height"]) == 96 * 96
    assert len(msg["karts"]) == server.N_KARTS and len(msg["palette"]["liveries"]) == 8
    assert 2 <= msg["meta"]["laps"] <= 4

    frame = room.frame
    assert len(frame) == server.HEADER.size + server.N_KARTS * server.KART.size
    h = server.HEADER.unpack_from(frame, 0)
    assert h[0] == server.FRAME_MAGIC and h[1] == server.FRAME_VERSION and h[2] == server.N_KARTS
    assert h[4] == 1000017 and h[9] in (server.STATE_GRID, server.STATE_RACING)
    karts = [server.KART.unpack_from(frame, server.HEADER.size + k * server.KART.size) for k in range(server.N_KARTS)]
    tiles = np.array(msg["tiles"]).reshape(96, 96)
    for k in karts:
        x, y, prob, place = k[3], k[4], k[11], k[14]
        assert 0 < x < 96 and 0 < y < 96
        assert tiles[int(y), int(x)] != 3, "a kart is inside a wall"
        assert 0.0 <= prob <= 1.0 and 0 <= place < server.N_KARTS
    assert abs(sum(k[11] for k in karts) - 1.0) < 1e-4
    assert sorted(k[14] for k in karts) == list(range(server.N_KARTS))


def test_frame_layout_matches_the_web_decoder():
    """web/src/protocol.ts reads fixed offsets; keep them in step with the structs."""
    from pathlib import Path

    from engine import server

    assert server.HEADER.size == 36 and server.KART.size == 48
    ts = (Path(server.ROOT) / "web" / "src" / "protocol.ts").read_text()
    assert "HEADER_BYTES = 36" in ts and "KART_BYTES = 48" in ts and "0xb10c" in ts
    assert struct.calcsize("<HBBIIffII") == 28      # state byte sits at offset 28
    assert "v.getUint8(28)" in ts and "v.getUint8(31) === 1" in ts and "getFloat32(32, true)" in ts
    assert struct.calcsize("<HBBfffffIIfff") == 44  # points u16 at 44, place at 46, coins at 47
    assert "getUint16(o + 44, true)" in ts and "getUint8(o + 46)" in ts
