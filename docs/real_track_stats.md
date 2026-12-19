# What real race tracks look like, in track widths

Data, code and pictures:

* `data/real_tracks/SOURCES.md`: sources, licences, data-quality notes.
* `tools/real_tracks.py`: loader, writes `data/real_tracks/tracks.npz`.
* `tools/track_features.py`: feature definitions (see its docstring) and the tokenizer;
  writes `data/real_tracks/features.npz` and `data/real_tracks/tokens.json`.
* `tools/track_score.py`: `score_population()` and the CLI scorer.
* `tools/track_plots.py`: `out/real_tracks/sheet.png` (all real tracks),
  `out/real_tracks/sheet_generator.png`, `out/real_tracks/features.png`.

```
uv run python -m tools.real_tracks          # rebuild tracks.npz from raw/
uv run python -m tools.track_features       # features.npz + tokens.json
uv run python -m tools.track_score --generator engine.track_ref:generate --seeds 0:500
uv run python -m tools.track_plots
```

## Sources and counts

268 real closed centerlines:

| source | licence | f1 | road | kart | oval | other |
|---|---|---|---|---|---|---|
| TUM racetrack-database (widths known) | LGPL-3.0 | 20 | 5 | | | |
| bacinger/f1-circuits (GeoJSON) | MIT | 16 | 3 | | | |
| OpenStreetMap, Overpass (`highway=raceway`) | ODbL | | | 189 | 19 | 16 |

The scorer's reference set is the 233 kart + F1 + road tracks. Ovals and "other" (OSM
`sport=motor`: stock-car ovals, autograss, test tracks) are loaded and drawn but not used
for scoring. Only 38 tracks have a measured width (25 TUM, 13 OSM `width` tags). The others
use a default: kart 8 m, F1 12 m, road 10 m. A wrong kart width scales every "in widths"
number for that track; ±25 % is realistic.

## Definitions in one paragraph

Everything is in track widths W. Curvature kappa is in 1/W, smoothed with sigma = 0.5 W.
A corner starts when the radius drops below 8 W and ends when it rises above 16 W
(hysteresis). Corners turning less than 10 deg count as straight, and same-direction
corners less than 1 W apart are merged. So a **"straight" is anything with a radius over
about 16 W**: on an F1 track that includes flat-out sweepers, which is why F1 circuits
look about 80 % straight. A **chicane/ess** is two consecutive opposite-direction corners,
each at least 20 deg, at most 3 W apart. **minority_turn_frac** is the share of all
turning that goes against the loop's overall direction. Full definitions are in
`tools/track_features.py`.

## Real tracks vs the baseline generator

Median, with the 10th–90th percentile in brackets. "Generator" is
`engine.track_ref:generate`, seeds 0–499, width = 2 * HALF_WIDTH = 5.2 tiles.

| feature | all karts+circuits (233) | kart (189) | F1+road (44) | generator (500) |
|---|---|---|---|---|
| lap_w | 102 (42.7–427) | 90.9 (40.6–142) | 429 (357–517) | 28.2 (26.2–30) |
| straight_frac | 0.467 (0.215–0.781) | 0.417 (0.179–0.563) | 0.788 (0.719–0.87) | 0.176 (0.103–0.261) |
| longest_straight_w | 13.5 (3.85–86.9) | 11 (3.25–19.5) | 88.4 (61.8–156) | 1.75 (1–3.01) |
| longest_straight_frac | 0.133 (0.068–0.235) | 0.121 (0.064–0.184) | 0.212 (0.153–0.3) | 0.063 (0.036–0.111) |
| n_corners | 12 (7–17) | 11 (6.8–16) | 15 (9–20.7) | 7 (5–10) |
| corner_density (/100 W) | 11.4 (3.66–17.2) | 12.2 (8.64–17.6) | 3.57 (1.79–4.85) | 26.4 (18.6–34.9) |
| angle_mean_deg | 112 (73.6–151) | 120 (89.8–152) | 74.9 (61.4–98.9) | 67.6 (55–85.3) |
| n_kinks (<30 deg) | 1 (0–4) | 1 (0–3) | 2 (0–6) | 2 (1–4) |
| n_ninety (75–120 deg) | 2 (1–5) | 2 (0–4) | 4 (2–7.7) | 2 (0–4) |
| n_hairpins (>150 deg) | 3 (1–6) | 4 (2–7) | 1 (0–3) | 0 (0–1) |
| frac_hairpins | 0.333 (0.056–0.597) | 0.375 (0.198–0.6) | 0.061 (0–0.2) | 0 (0–0.17) |
| radius_median_w | 2.5 (1.81–4.89) | 2.3 (1.74–3.31) | 4.89 (3.25–5.98) | 2.78 (2.23–3.39) |
| radius_p10_w | 1.82 (1.36–2.77) | 1.67 (1.32–2.27) | 2.61 (2.03–4.47) | 1.99 (1.67–2.49) |
| radius_min_w | 0.97 (0.70–1.47) | 0.92 (0.68–1.22) | 1.4 (1.02–2.59) | 1.06 (0.92–1.33) |
| minority_turn_frac | 0.37 (0.287–0.402) | 0.367 (0.274–0.402) | 0.378 (0.334–0.403) | 0.154 (0.085–0.216) |
| n_chicanes | 4 (1–8) | 5 (2–9) | 2 (0–4.7) | 4 (0–6) |
| total_turn_rev | 3.86 (2.35–5.12) | 3.75 (2.22–5.12) | 4.09 (3.01–5.01) | 1.44 (1.2–1.76) |
| kappa_corr_len_w | 2.0 (1.47–3.13) | 1.93 (1.42–2.61) | 2.93 (1.78–5.45) | 0.85 (0.76–0.96) |
| compactness (4πA/L²) | 0.187 (0.121–0.372) | 0.18 (0.118–0.375) | 0.199 (0.155–0.369) | 0.864 (0.788–0.917) |
| aspect | 0.573 (0.32–0.822) | 0.591 (0.363–0.83) | 0.427 (0.267–0.71) | 0.816 (0.672–0.914) |
| min_clear_w | 1.83 (1.1–3.46) | 1.67 (1.06–2.66) | 3.24 (2–4.06) | 3.25 (2.81–3.58) |
| n_crossings | 0 | 0 | 0 | 0 |

Kart vs F1 in one line: kart tracks are F1 tracks folded up. They have about the same
number of corners per lap (11 vs 15) in a lap a quarter as long in widths (91 vs 429 W),
and those corners are much sharper: 38 % are hairpins and the median radius is 2.3 W.

## Baseline score

`uv run python -m tools.track_score --generator engine.track_ref:generate --seeds 0:500`

**Score 24.4 / 100** against the default reference (all karts + circuits, each group
weighted half). Parts: marginal 0.327, diversity 0.618 (the generated tracks are only 62 %
as varied as real ones), precision 0.016, coverage 0.005. Against karts only it scores
22.0; against circuits only, 22.5. It takes about 15 s to generate 500 tracks and 0.5 s to
extract features and score them.

To show what the scale means, here are real tracks scored the same way: half the karts vs
the kart reference score 93.8; all karts + circuits vs the default reference, 87.1; F1/road
circuits vs the kart reference, 29.1; OSM ovals vs the default reference, 37.6. **So 85+
means it could pass for real tracks, and below 40 means a different family of shapes.**

Biggest gaps, measured as normalised Wasserstein distance (lowest similarity first):

1. **compactness** 0.86 vs 0.19 (similarity 0.01). Every baseline track is a round blob,
   while real tracks are folded, elongated shapes with switchbacks.
2. **corner_density** 26 vs 7–12 per 100 W. The blob's curvature wobbles all the way
   round, so the hysteresis cuts it into many short, gentle corners.
3. **minority_turn_frac** 0.15 vs 0.37. Real tracks turn against the loop direction for
   over a third of all their turning (esses, kinks the other way, folded sections). The
   baseline almost always turns the same way.
4. **total_turn_rev** 1.4 vs 3.9 revolutions. Real laps turn through about 4 full
   revolutions; the baseline barely more than the minimum 1.
5. **kappa_corr_len_w** 0.85 vs 2.0 W. Baseline curvature changes faster than real
   curvature (narrow wobbles, not held corners).
6. **longest_straight** 1.75 W vs 11 W (kart) / 88 W (F1), and **straight_frac** 0.18 vs
   0.42 (kart). There are essentially no straights.
7. **lap length** 28 W vs 91 W (kart). This is partly a grid limit (see below).
8. **hairpins**: the median baseline track has none; the median kart track has 4.

The baseline already matches some things: corner radii (median 2.8 W vs 2.3–2.5 W), the
mix of medium and 90-degree corners, and chicane counts per lap.

## What this means for a generator on a 64x64 tile grid

Real kart tracks in widths:

* lap length 91 W (p10–p90: 41–142 W);
* median corner radius 2.3 W, tightest radius 0.9 W, longest straight 11 W;
* footprint: the bounding square (after the best rotation, road included) has side
  19 W at the median (p10 11.6, p25 14.6, p75 24.6, p90 29.3 W).

The footprint in tiles is that side times the road width W in tiles, plus the walls. At
64x64, with about 4 tiles lost to the wall bands and margins, the usable square is
60 / W widths wide:

| road width W (tiles) | usable box (widths) | share of real kart footprints that fit |
|---|---|---|
| 5.2 (current) | 11.5 | 10 % |
| 4.0 | 15 | 30 % |
| 3.0 | 20 | 55 % |
| 2.6 | 23 | 69 % |
| 2.0 | 30 | 92 % |

Or keep W = 5.2 tiles and grow the grid instead: 96x96 fits 46 % of kart footprints,
128x128 fits 71 %, 160x160 fits 92 %.

What we recommend:

* **At 64x64 with the current 5.2-tile road**, a real-kart-like layout is possible, but
  only the small end of the real distribution: a lap of about 40–55 W (210–290 tiles,
  about twice the current 127-tile lap), 6–9 corners, 2–3 hairpins of radius 1–1.5 W
  (5–8 tiles), a longest straight of 8–12 W (40–60 tiles, the full width of the grid), and
  compactness 0.2–0.35. That means switchbacks and folded legs, not a blob. The clearance
  rule must allow hairpin legs and neighbouring parallel legs about 1.5–2 W apart (8–10
  tiles centre to centre). Real karts have min_clear 1.1–2.7 W, while the current
  MIN_CLEAR = 9.6 tiles = 1.85 W rules out the tighter half of real layouts.
* **For a median kart layout** (lap about 90 W, box about 19 W): a road width of about
  3 tiles at 64x64, or 5.2 tiles on about a 100x100 grid. A 96x96 or 128x128 grid at
  W = 4–5 tiles covers most real kart shapes.
* **Hairpins**: real kart minimum radii of 0.7–1.2 W mean MAX_KAPPA = 1/3.1 tiles
  (0.6 W) is already tight enough. The baseline's problem is that it never builds a
  180-degree turn, not that it cannot turn tightly.
* Scale-free targets a generator can hit at any grid size: straight_frac ~0.4,
  longest_straight_frac ~0.12, hairpin share ~0.35, minority_turn_frac ~0.35,
  total_turn_rev ~3.5–4, compactness ~0.2, kappa_corr_len ~2 W.

`data/real_tracks/tokens.json` holds every real lap as a corner sequence
`[kind S/L/R, arc W, signed angle deg, mean radius W]`, starting at the longest straight.
An n-gram model over (kind, binned angle, binned length) fitted to the 189 kart sequences
is a direct way to sample realistic corner sequences, which can then be closed and laid
out on the grid.

## Caveats

* The kart set is biased by OSM: it only holds loops mapped as one closed way, mostly in
  Western/Central Europe and North America, with an 8 m default width. Some ways may
  include pit lanes or merged layouts that the overlap filter did not catch. Look at
  `out/real_tracks/sheet.png`: a few loops (e.g. Shenington)
  look like partial or combined layouts.
* bacinger F1 geometry is coarse (about 30–60 m vertex spacing). Smoothing rounds tight
  corners slightly, so its radii are probably a little too large.
* Feature values depend on the thresholds (8 W / 16 W hysteresis, 0.5 W smoothing). They
  are the same for real and generated tracks, so comparisons are fair, but absolute
  numbers such as "F1 is 79 % straight" only make sense under these definitions.
* The scorer's precision term caps each real track's neighbourhood ball at the 75th
  percentile radius. Without the cap, the baseline scored precision 1.0 by falling inside
  the huge balls of a few odd indoor rental loops.
