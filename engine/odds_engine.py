"""Ratings and live odds for the broadcast (SPEC 6.2).

Ratings: Elo across races. A race with k finishers is scored as k*(k-1)/2 head-to-head
results, each kart's rating moving by the average of its pairwise updates.

Live win probability: a softmax over a per-kart strength that fuses three signals
  rating    the Elo expectation (what we knew before the race)
  position  distance ahead of the field, counted in seconds at the field's pace, and
            weighted more as the race runs out (a 2 s lead matters more on the last lap)
  critic    the policy's own value estimate V(s), relative to the field
"""

from __future__ import annotations

import math

ELO_START = 1500.0
ELO_K = 24.0


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def update_ratings(ratings: dict[str, float], order: list[str], k: float = ELO_K) -> dict[str, float]:
    """order: policy ids from first to last (an id may appear more than once: one entry
    per kart). Returns the new ratings; `ratings` is not modified."""
    ids = sorted(set(order))
    if len(ids) < 2:
        return dict(ratings)
    delta = {i: 0.0 for i in ids}
    pairs = {i: 0 for i in ids}
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            pa, pb = order[a], order[b]
            if pa == pb:
                continue
            e = expected(ratings.get(pa, ELO_START), ratings.get(pb, ELO_START))
            delta[pa] += k * (1.0 - e)
            delta[pb] -= k * (1.0 - e)
            pairs[pa] += 1
            pairs[pb] += 1
    out = dict(ratings)
    for i in ids:
        out[i] = ratings.get(i, ELO_START) + (delta[i] / pairs[i] if pairs[i] else 0.0)
    return out


def win_probabilities(ratings: list[float], progress: list[float], values: list[float], race_length: float,
                      pace: float) -> list[float]:
    """ratings: Elo per kart; progress: race distance covered (tiles); values: critic V(s);
    race_length: total race distance (tiles); pace: typical speed (tiles/s)."""
    n = len(ratings)
    if n == 0:
        return []
    mean_r = sum(ratings) / n
    lead = max(progress)
    mean_v = sum(values) / n
    spread_v = math.sqrt(sum((v - mean_v) ** 2 for v in values) / n) or 1.0
    done = min(1.0, max(0.0, lead / max(race_length, 1e-6)))
    remaining_s = max((race_length - lead) / max(pace, 1e-6), 1.0)
    strength = []
    for r, p, v in zip(ratings, progress, values):
        gap_s = (lead - p) / max(pace, 1e-6)              # seconds behind the leader
        s = (1.0 - 0.6 * done) * (r - mean_r) * math.log(10.0) / 400.0
        s -= 6.0 * gap_s / (remaining_s + 4.0)             # a gap is worth more late in the race
        s += 0.35 * (1.0 - done) * (v - mean_v) / spread_v
        strength.append(s)
    top = max(strength)
    w = [math.exp(s - top) for s in strength]
    total = sum(w)
    return [x / total for x in w]


def moneyline(p: float) -> int:
    """American odds for a win probability: 0.64 -> -178, 0.29 -> +245."""
    p = min(max(p, 0.005), 0.995)
    return -round(100.0 * p / (1.0 - p)) if p >= 0.5 else round(100.0 * (1.0 - p) / p)
