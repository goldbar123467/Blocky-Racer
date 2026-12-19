"""Load real race-track centerlines into one common form.

Sources (raw files live in data/real_tracks/raw/<source>/, git-ignored; see
data/real_tracks/SOURCES.md for URLs and licences):

* tum      TUMFTM/racetrack-database CSVs: x_m, y_m, w_tr_right_m, w_tr_left_m (metres,
           already smooth, track width known per point).
* bacinger bacinger/f1-circuits GeoJSON LineStrings in lon/lat (coarse, ~30 m vertex
           spacing, no width). Circuits also present in `tum` are skipped.
* osm      OpenStreetMap closed ways tagged highway=raceway + sport=karting (or
           sport=motor) with a name, fetched with the Overpass API. Width from the
           `width` tag when it is a plausible number, else a default.

Common form, one record per track:
    name, source, category (f1 / road / kart / oval / other),
    cl       (N=512, 2) float32 closed centerline at equal arc length, metres,
             counter-clockwise (positive signed area), centred on its centroid,
             the last point is NOT a copy of the first,
    width    full track width in metres (median of the source widths, or the default
             for the category when unknown), width_known (bool), length_m.

Processing per track:
    1. lat/lon -> local metres with an equirectangular projection about the
       track's mean latitude (error far below 0.1 % over a few km).
    2. Drop consecutive duplicate points and a duplicated closing point; an open
       polyline is closed by the straight segment from its last to its first point
       (only accepted when that gap is < 5 % of the length).
    3. Coarse polylines (bacinger, osm) are densified to <= 0.5 track width spacing and
       smoothed with 2 rounds of Chaikin corner cutting, which turns a vertex-drawn
       corner into a short arc without moving straights.
    4. Resample to N points at equal arc length; orient counter-clockwise.

OSM sport=motor ways (a mixed bag: stock-car ovals, autograss, test tracks, club
circuits) are labelled "oval" when the loop never turns against its direction and has at
most 4 corners, else "other"; neither category is in the scorer's default reference.

Quality filters (OSM only; counts are printed): lap length 250-2500 m for karting and
300-8000 m for motor; tracks whose centerline comes closer than 0.9 widths to a
non-adjacent part of itself are kept only if the loop really crosses itself (a bridge
figure-eight); outlines of the asphalt mistakenly tagged as raceway fail this test.
Duplicates (same name and lap length within 3 %) keep one copy.

Run:  uv run python -m tools.real_tracks
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "real_tracks" / "raw"
OUT = ROOT / "data" / "real_tracks" / "tracks.npz"

N = 512
EARTH_R = 6_371_000.0
DEFAULT_WIDTH = {"f1": 12.0, "road": 10.0, "oval": 15.0, "kart": 8.0, "other": 10.0}

# TUM file -> (display name, category)
TUM_META = {
    "Austin": ("Austin (COTA)", "f1"),
    "BrandsHatch": ("Brands Hatch", "road"),
    "Budapest": ("Budapest", "f1"),
    "Catalunya": ("Catalunya", "f1"),
    "Hockenheim": ("Hockenheim", "f1"),
    "IMS": ("Indianapolis (IMS road)", "road"),
    "Melbourne": ("Melbourne", "f1"),
    "MexicoCity": ("Mexico City", "f1"),
    "Montreal": ("Montreal", "f1"),
    "Monza": ("Monza", "f1"),
    "MoscowRaceway": ("Moscow Raceway", "road"),
    "Norisring": ("Norisring", "road"),
    "Nuerburgring": ("Nuerburgring GP", "f1"),
    "Oschersleben": ("Oschersleben", "road"),
    "Sakhir": ("Sakhir", "f1"),
    "SaoPaulo": ("Sao Paulo", "f1"),
    "Sepang": ("Sepang", "f1"),
    "Shanghai": ("Shanghai", "f1"),
    "Silverstone": ("Silverstone", "f1"),
    "Sochi": ("Sochi", "f1"),
    "Spa": ("Spa", "f1"),
    "Spielberg": ("Spielberg", "f1"),
    "Suzuka": ("Suzuka", "f1"),
    "YasMarina": ("Yas Marina", "f1"),
    "Zandvoort": ("Zandvoort", "f1"),
}

# bacinger circuits that duplicate a TUM track (by bacinger Name)
BACINGER_DUP = {
    "Albert Park Circuit", "Bahrain International Circuit", "Shanghai International Circuit",
    "Circuit de Barcelona-Catalunya", "Circuit Gilles-Villeneuve", "Red Bull Ring",
    "Silverstone Circuit", "Hockenheimring", "Hungaroring", "Circuit de Spa-Francorchamps",
    "Autodromo Nazionale Monza", "Sochi Autodrom", "Suzuka International Racing Course",
    "Circuit of the Americas", "Autódromo Hermanos Rodríguez",
    "Autódromo José Carlos Pace - Interlagos", "Yas Marina Circuit", "Nürburgring",
    "Sepang International Circuit", "Circuit Zandvoort", "Indianapolis Motor Speedway",
}
BACINGER_ROAD = {"Watkins Glen International", "Kyalami Grand Prix Circuit", "Autódromo Oscar y Juan Gálvez"}


# ---- geometry helpers --------------------------------------------------------------
def project_lonlat(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lat0 = math.radians(float(np.mean(lat)))
    x = np.radians(lon - np.mean(lon)) * EARTH_R * math.cos(lat0)
    y = np.radians(lat - np.mean(lat)) * EARTH_R
    return np.stack([x, y], axis=1)


def clean_loop(p: np.ndarray, max_gap_frac: float = 0.05) -> np.ndarray | None:
    """Remove repeated points and a duplicated closing point; reject big open gaps."""
    p = np.asarray(p, dtype=np.float64)
    keep = np.ones(len(p), bool)
    keep[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6
    p = p[keep]
    closed = len(p) > 2 and np.linalg.norm(p[-1] - p[0]) < 1e-3
    if closed:
        p = p[:-1]
    if len(p) < 4:
        return None
    if closed:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    gap = np.linalg.norm(p[-1] - p[0])
    if gap > max_gap_frac * (seg + gap):
        return None
    return p


def densify(p: np.ndarray, step: float) -> np.ndarray:
    q = np.roll(p, -1, axis=0)
    out = []
    for a, b in zip(p, q):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        t = np.arange(n)[:, None] / n
        out.append(a + (b - a) * t)
    return np.concatenate(out)


def chaikin(p: np.ndarray, rounds: int = 2) -> np.ndarray:
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], axis=1).reshape(-1, 2)
    return p


def resample_closed(p: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """Equal arc length resampling of a closed polyline (no repeated end point)."""
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    t = np.arange(n) * (length / n)
    x = np.interp(t, cum, q[:, 0])
    y = np.interp(t, cum, q[:, 1])
    return np.stack([x, y], axis=1), length


def signed_area(p: np.ndarray) -> float:
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def to_common(p: np.ndarray, width: float, smooth: bool) -> tuple[np.ndarray, float] | None:
    p = clean_loop(p)
    if p is None:
        return None
    if smooth:
        p = chaikin(densify(p, 0.5 * width), 2)
    cl, length = resample_closed(p, N)
    if signed_area(cl) < 0:
        cl = cl[::-1].copy()
        cl = np.roll(cl, 1, axis=0)
    cl -= cl.mean(axis=0)
    return cl.astype(np.float32), length


def self_crossings(cl: np.ndarray) -> int:
    """Number of proper crossings between non-adjacent segments of a closed polyline."""
    a = cl
    b = np.roll(cl, -1, axis=0)
    n = len(a)
    count = 0
    for i in range(n):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        if len(j) == 0:
            continue
        p, r = a[i], b[i] - a[i]
        q, s = a[j], b[j] - a[j]
        rxs = r[0] * s[:, 1] - r[1] * s[:, 0]
        qp = q - p
        ok = np.abs(rxs) > 1e-12
        t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, rxs, 1), -1)
        u = np.where(ok, (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / np.where(ok, rxs, 1), -1)
        count += int(np.sum(ok & (t > 0) & (t < 1) & (u > 0) & (u < 1)))
    return count


def min_clearance(cl: np.ndarray, length: float, width: float, arc_min_w: float = 4.0) -> float:
    """Min distance (metres) between points more than arc_min_w widths apart along the lap."""
    n = len(cl)
    ds = length / n
    k = int(math.ceil(arc_min_w * width / ds))
    if 2 * k >= n:
        return float("inf")
    d = np.linalg.norm(cl[:, None, :] - cl[None, :, :], axis=2)
    i = np.arange(n)
    sep = np.abs(i[:, None] - i[None, :])
    sep = np.minimum(sep, n - sep)
    d[sep <= k] = np.inf
    return float(d.min())


# ---- loaders -----------------------------------------------------------------------
def load_tum() -> list[dict]:
    out = []
    for f in sorted((RAW / "tum").glob("*.csv")):
        rows = [r for r in csv.reader(open(f)) if r and not r[0].startswith("#")]
        a = np.array(rows, dtype=np.float64)
        width = float(np.median(a[:, 2] + a[:, 3]))
        name, cat = TUM_META.get(f.stem, (f.stem, "road"))
        res = to_common(a[:, :2], width, smooth=False)
        if res is None:
            continue
        cl, length = res
        out.append(dict(name=name, source="tum", category=cat, cl=cl, width=width,
                        width_known=True, length_m=length))
    return out


def load_bacinger() -> list[dict]:
    path = RAW / "bacinger" / "f1-circuits.geojson"
    if not path.exists():
        return []
    out = []
    for feat in json.load(open(path))["features"]:
        name = feat["properties"]["Name"]
        if name in BACINGER_DUP:
            continue
        g = feat["geometry"]
        coords = g["coordinates"] if g["type"] == "LineString" else max(g["coordinates"], key=len)
        c = np.array(coords, dtype=np.float64)
        cat = "road" if name in BACINGER_ROAD else "f1"
        width = DEFAULT_WIDTH[cat]
        res = to_common(project_lonlat(c[:, 0], c[:, 1]), width, smooth=True)
        if res is None:
            continue
        cl, length = res
        out.append(dict(name=name, source="bacinger", category=cat, cl=cl, width=width,
                        width_known=False, length_m=length))
    return out


def _osm_width(tags: dict) -> float | None:
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(m)?\s*$", tags.get("width", ""))
    if m:
        w = float(m.group(1))
        if 4.0 <= w <= 20.0:
            return w
    return None


def _is_oval(cl: np.ndarray, width: float) -> bool:
    """Oval = never turns against the loop direction and has at most 4 corners."""
    from tools.track_features import features

    f = features(cl, width)
    return f["minority_turn_frac"] < 0.03 and f["n_corners"] <= 4


def load_osm(stats: dict) -> list[dict]:
    out = []
    seen: list[tuple[str, float]] = []
    for f in sorted((RAW / "osm").glob("*.json")):
        motor = f.name.startswith("motor")
        cat = "other" if motor else "kart"
        lo, hi = (300.0, 8000.0) if motor else (250.0, 2500.0)
        for el in json.load(open(f))["elements"]:
            stats["osm_ways"] = stats.get("osm_ways", 0) + 1
            tags = el.get("tags", {})
            geom = el.get("geometry") or []
            if len(geom) < 8:
                stats["osm_too_few_nodes"] = stats.get("osm_too_few_nodes", 0) + 1
                continue
            lon = np.array([g["lon"] for g in geom])
            lat = np.array([g["lat"] for g in geom])
            wtag = _osm_width(tags)
            width = wtag or DEFAULT_WIDTH[cat]
            res = to_common(project_lonlat(lon, lat), width, smooth=True)
            if res is None:
                stats["osm_not_closed"] = stats.get("osm_not_closed", 0) + 1
                continue
            cl, length = res
            if not lo <= length <= hi:
                stats["osm_length_out_of_range"] = stats.get("osm_length_out_of_range", 0) + 1
                continue
            name = tags.get("name", "?").strip()
            if any(n == name and abs(L - length) < 0.03 * length for n, L in seen):
                stats["osm_duplicate"] = stats.get("osm_duplicate", 0) + 1
                continue
            sub = cl[::2]
            if min_clearance(sub, length, width) < 0.9 * width and self_crossings(sub) == 0:
                stats["osm_overlapping_outline"] = stats.get("osm_overlapping_outline", 0) + 1
                continue
            seen.append((name, length))
            tcat = cat
            if motor:
                tcat = "oval" if _is_oval(cl, width) else "other"
                if wtag is None:
                    width = DEFAULT_WIDTH[tcat]
            out.append(dict(name=name, source="osm", category=tcat, cl=cl, width=width,
                            width_known=wtag is not None, length_m=length,
                            osm_id=int(el["id"])))
    return out


def load_all(stats: dict | None = None) -> list[dict]:
    stats = {} if stats is None else stats
    return load_tum() + load_bacinger() + load_osm(stats)


def save(tracks: list[dict], path: Path = OUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cl=np.stack([t["cl"] for t in tracks]).astype(np.float32),
        width=np.array([t["width"] for t in tracks], np.float32),
        width_known=np.array([t["width_known"] for t in tracks]),
        length_m=np.array([t["length_m"] for t in tracks], np.float32),
        name=np.array([t["name"] for t in tracks]),
        source=np.array([t["source"] for t in tracks]),
        category=np.array([t["category"] for t in tracks]),
    )


def load_npz(path: Path = OUT) -> list[dict]:
    z = np.load(path)
    return [
        dict(cl=z["cl"][i], width=float(z["width"][i]), width_known=bool(z["width_known"][i]),
             length_m=float(z["length_m"][i]), name=str(z["name"][i]), source=str(z["source"][i]),
             category=str(z["category"][i]))
        for i in range(len(z["width"]))
    ]


def main() -> None:
    stats: dict = {}
    tracks = load_all(stats)
    save(tracks)
    print(f"{'name':40s} {'source':9s} {'cat':5s} {'len_m':>7s} {'width':>6s} {'len_w':>6s}")
    for t in tracks:
        print(f"{t['name'][:40]:40s} {t['source']:9s} {t['category']:5s} {t['length_m']:7.0f} "
              f"{t['width']:5.1f}{'' if t['width_known'] else '*'} {t['length_m'] / t['width']:6.0f}")
    from collections import Counter

    print("\n* = default width for the category")
    print("by source:", dict(Counter(t["source"] for t in tracks)))
    print("by category:", dict(Counter(t["category"] for t in tracks)))
    print("osm filter stats:", stats)
    print(f"saved {len(tracks)} tracks -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
