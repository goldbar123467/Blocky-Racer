"""Pictures of the real-track set and of real-vs-generator feature distributions.

    uv run python -m tools.track_plots [--generator engine.track_ref:generate --seeds 0:500]

Writes out/real_tracks/sheet.png (every real track as a road-width ribbon, normalised to
the same box; straights grey, corners coloured by turning angle: kinks yellow, medium
orange, 90-ish red, sharp magenta, hairpins violet), out/real_tracks/sheet_generator.png
(the first 48 generated tracks drawn the same way) and out/real_tracks/features.png
(histograms: kart tracks, F1/road circuits, generator).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.track_features import FEATURE_NAMES, curvature, prepare, segment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "real_tracks"

BG = (246, 244, 239)
INK = (40, 40, 46)
GRASS = (226, 233, 220)
STRAIGHT = (120, 124, 132)
ANGLE_COLORS = [(10, (230, 190, 40)), (30, (240, 140, 40)), (75, (220, 60, 50)),
                (120, (190, 50, 150)), (150, (100, 60, 200))]
C_KART, C_CIRC, C_GEN = (40, 140, 110), (60, 100, 200), (220, 90, 40)


def _font(size: int):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _angle_color(a: float):
    c = ANGLE_COLORS[0][1]
    for lo, col in ANGLE_COLORS:
        if abs(a) >= lo:
            c = col
    return c


def draw_track(img: ImageDraw.ImageDraw, cl, width, box, label=None, sub=None, font=None):
    x0, y0, x1, y1 = box
    p = prepare(cl, width)  # in widths, ccw
    kappa, ds = curvature(p)
    runs = segment(kappa, ds)
    lo, hi = p.min(0), p.max(0)
    pad = 0.08 * (x1 - x0)
    label_h = 30 if label else 0
    s = min((x1 - x0 - 2 * pad) / max(hi[0] - lo[0], 1e-9), (y1 - y0 - 2 * pad - label_h) / max(hi[1] - lo[1], 1e-9))
    cx = (x0 + x1) / 2 - s * (lo[0] + hi[0]) / 2
    cy = (y0 + label_h + y1) / 2 + s * (lo[1] + hi[1]) / 2
    pts = [(cx + s * x, cy - s * y) for x, y in p]
    lw = max(1, int(round(s * 1.0)))
    n = len(pts)
    rr = max(0.6, s * 0.5)  # ribbon half width = half a track width
    cols = [STRAIGHT] * n
    for lab, st, ln in runs:
        if lab != 0:
            ang = math.degrees(float(kappa[[(st + i) % n for i in range(ln)]].sum() * ds))
            for i in range(ln):
                cols[(st + i) % n] = _angle_color(ang)
    for (x, y), col in zip(pts, cols):  # discs along the line give a clean ribbon
        img.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col)
    img.line(pts + pts[:1], fill=(255, 255, 255), width=1)
    # start/direction marker
    img.ellipse([pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3], fill=INK)
    if label:
        img.text((x0 + 6, y0 + 4), label[:30], fill=INK, font=font)
    if sub:
        img.text((x0 + 6, y0 + 17), sub, fill=(110, 110, 116), font=_font(10))


def contact_sheet(items, path: Path, cols: int = 12, cell: int = 150, title: str = ""):
    rows = math.ceil(len(items) / cols)
    head = 56
    im = Image.new("RGB", (cols * cell, rows * cell + head), BG)
    d = ImageDraw.Draw(im)
    f = _font(11)
    d.text((10, 8), title, fill=INK, font=_font(18))
    x = 10
    d.text((x, 34), "straight", fill=STRAIGHT, font=f)
    x += 60
    for (lo, col), nm in zip(ANGLE_COLORS, ["kink <30", "30-75", "75-120", "120-150", "hairpin >150"]):
        d.text((x, 34), nm, fill=col, font=f)
        x += 95
    for k, it in enumerate(items):
        r, c = divmod(k, cols)
        box = (c * cell, head + r * cell, (c + 1) * cell, head + (r + 1) * cell)
        d.rectangle([box[0] + 2, box[1] + 2, box[2] - 2, box[3] - 2], fill=(252, 251, 248), outline=(225, 222, 215))
        draw_track(d, it["cl"], it["width"], box, it.get("label"), it.get("sub"), f)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)
    return path


def features_figure(groups, path: Path, keys):
    """groups: list of (name, color, X matrix rows in FEATURE_NAMES order)."""
    cols = 4
    rows = math.ceil(len(keys) / cols)
    W, H = 330, 190
    head = 60
    im = Image.new("RGB", (cols * W, rows * H + head), BG)
    d = ImageDraw.Draw(im)
    f, fs = _font(12), _font(10)
    d.text((10, 8), "Feature distributions (lengths in track widths)", fill=INK, font=_font(18))
    x = 10
    for name, col, _ in groups:
        d.rectangle([x, 38, x + 12, 50], fill=col)
        d.text((x + 16, 37), name, fill=INK, font=f)
        x += 16 + int(d.textlength(name, font=f)) + 24
    for k, key in enumerate(keys):
        r, c = divmod(k, cols)
        ox, oy = c * W, head + r * H
        j = FEATURE_NAMES.index(key)
        logx = key in ("lap_w", "longest_straight_w", "radius_median_w", "kappa_corr_len_w", "min_clear_w")
        vals = [np.asarray(X[:, j], float) for _, _, X in groups]
        vals = [v[np.isfinite(v)] for v in vals]
        tv = [np.log10(np.maximum(v, 1e-3)) if logx else v for v in vals]
        allv = np.concatenate(tv)
        lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)
        if hi <= lo:
            hi = lo + 1
        edges = np.linspace(lo, hi, 25)
        px0, py0, px1, py1 = ox + 30, oy + 28, ox + W - 14, oy + H - 30
        d.rectangle([ox + 4, oy + 4, ox + W - 4, oy + H - 4], fill=(252, 251, 248), outline=(225, 222, 215))
        d.text((ox + 10, oy + 8), key + (" (log)" if logx else ""), fill=INK, font=f)
        hs = [np.histogram(np.clip(v, lo, hi), edges)[0] / max(len(v), 1) for v in tv]
        top = max(h.max() for h in hs) or 1
        bw = (px1 - px0) / (len(edges) - 1)
        for (name, col, _), h in zip(groups, hs):
            pts = []
            for i, hv in enumerate(h):
                xa = px0 + i * bw
                ya = py1 - (py1 - py0) * hv / top
                pts += [(xa, ya), (xa + bw, ya)]
            d.line([(px0, py1)] + pts + [(px1, py1)], fill=col, width=2)
            med = np.median(tv[[g[0] for g in groups].index(name)])
            xm = px0 + (px1 - px0) * (med - lo) / (hi - lo)
            d.line([(xm, py0), (xm, py1)], fill=col, width=1)
        d.line([(px0, py1), (px1, py1)], fill=INK)
        for t in (lo, (lo + hi) / 2, hi):
            lab = f"{10 ** t:.3g}" if logx else f"{t:.3g}"
            xt = px0 + (px1 - px0) * (t - lo) / (hi - lo)
            d.text((xt - 12, py1 + 4), lab, fill=(110, 110, 116), font=fs)
    im.save(path, optimize=True)
    return path


PLOT_KEYS = ["lap_w", "straight_frac", "longest_straight_frac", "corner_density", "angle_mean_deg",
             "frac_hairpins", "radius_median_w", "minority_turn_frac", "total_turn_rev",
             "kappa_corr_len_w", "compactness", "aspect", "min_clear_w", "n_chicanes",
             "n_corners", "frac_kinks"]


def main(argv=None):
    from tools.real_tracks import load_npz
    from tools.track_score import generate_population, population_features, real_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="engine.track_ref:generate")
    ap.add_argument("--seeds", default="0:500")
    a = ap.parse_args(argv)
    tracks = load_npz()
    order = sorted(range(len(tracks)), key=lambda i: ({"f1": 0, "road": 1, "kart": 2}.get(tracks[i]["category"], 3), -tracks[i]["length_m"]))
    items = [dict(cl=tracks[i]["cl"], width=tracks[i]["width"], label=tracks[i]["name"],
                  sub=f"{tracks[i]['category']} {tracks[i]['source']} {tracks[i]['length_m']:.0f} m "
                      f"{tracks[i]['length_m'] / tracks[i]['width']:.0f} w")
             for i in order]
    print(contact_sheet(items, OUT / "sheet.png", cols=14,
                        title=f"{len(items)} real tracks (ribbon = road width; each scaled to its box)"))
    lo, hi = (int(x) for x in a.seeds.split(":"))
    cls, widths, _ = generate_population(a.generator, range(lo, hi))
    gi = [dict(cl=c, width=w, label=f"seed {lo + k}", sub=f"{len(c)} pts") for k, (c, w) in enumerate(zip(cls[:48], widths[:48]))]
    print(contact_sheet(gi, OUT / "sheet_generator.png", cols=12, title=f"{a.generator} seeds {lo}..{lo + 47}"))
    Xr, cat = real_features()
    Xg = population_features(cls, widths)
    groups = [("kart (OSM)", C_KART, Xr[cat == "kart"]),
              ("F1 + road circuits", C_CIRC, Xr[np.isin(cat, ["f1", "road"])]),
              (f"generator {a.generator.split(':')[0]}", C_GEN, Xg)]
    print(features_figure(groups, OUT / "features.png", PLOT_KEYS))


if __name__ == "__main__":
    main()
