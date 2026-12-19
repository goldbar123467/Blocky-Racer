# Real track sources

Raw downloads live in `data/real_tracks/raw/<source>/` (git-ignored). Only data files were
downloaded; no third-party code was cloned or run. `tools/real_tracks.py` turns them into
`tracks.npz` (268 tracks, derived); `tools/track_features.py` writes `features.npz` and
`tokens.json` from that. Fetched 2026-12-19.

| source | URL | licence | what was taken | tracks kept |
|---|---|---|---|---|
| TUM racetrack-database | https://github.com/TUMFTM/racetrack-database (`tracks/*.csv`, raw.githubusercontent.com) | LGPL-3.0 (copy in `raw/tum/LICENSE`) | 25 CSVs: centerline x/y in metres plus left/right track width per point | 25 (20 F1, 5 road: Brands Hatch, IMS road course, Moscow Raceway, Norisring, Oschersleben) |
| bacinger/f1-circuits | https://github.com/bacinger/f1-circuits (`f1-circuits.geojson`) | MIT (copy in `raw/bacinger/LICENSE.md`) | 40 circuit LineStrings (lon/lat). 21 duplicate a TUM track and are skipped | 19 (16 F1, 3 road: Watkins Glen, Kyalami, Buenos Aires) |
| OpenStreetMap via Overpass API | https://overpass-api.de/api/interpreter | ODbL 1.0, © OpenStreetMap contributors | closed, named ways with `highway=raceway` + `sport=karting` (bboxes: W Europe 35..60N 11W..8E, central Europe 36..56N 8..25E, North America 25..50N 125..66W) and `sport=motor` (UK/Ireland 49.8..59N 8.5W..2E); `out tags geom` | 224 (189 kart, 19 oval, 16 other) |

Overpass queries (5 total, generic User-Agent, run one at a time with back-off when the
server was busy):

```
[out:json][timeout:180];
way["highway"="raceway"]["sport"="karting"]["name"]["area"!="yes"](if:is_closed())(S,W,N,E);
out tags geom qt;
```

(and the same with `"sport"="motor"` for the UK file). Files: `raw/osm/kart_eu_west.json`,
`kart_eu_central.json`, `kart_north_america.json`, `motor_uk.json`.

## Known data-quality issues

* OSM: of 407 ways fetched, 144 had a lap outside the length window (mostly < 250 m
  fun/kiddie loops), 34 were rejected as self-overlapping (centerline within 0.9 widths of
  a far part of itself without crossing: typically the asphalt outline mapped as a
  raceway, or two parallel layouts merged), 5 had too few nodes. Remaining issues we
  could not filter: pit lanes or alternative layouts drawn into the same closed way,
  mapping from rough imagery (corners drawn with 2-3 vertices), and generic names ("Kart",
  "Circuit 1"). Only 13 OSM tracks carry a usable `width` tag; the rest use the default
  8 m (kart), 10 m (other) or 15 m (oval). Real rental tracks are often 6-8 m and
  championship tracks 8-10 m, so lengths in widths for OSM karts carry roughly ±25 %
  uncertainty.
* OSM ways only exist where the whole loop is one closed way; circuits split into several
  ways (common for big circuits and for kart tracks with bridges) are missing, so the
  kart set is biased towards simple single-way loops and contains no figure-of-eights.
* bacinger: coarse (about 30-60 m vertex spacing), no width (12 m F1 / 10 m road
  default). Corners are rounded by Chaikin smoothing; tight hairpins may look slightly
  wider than they are.
* `sport=motor` in OSM is a mixed bag (stock-car ovals, autograss, motocross, test
  tracks, club circuits). They are labelled `oval` / `other` and are not part of the
  scorer's default reference.

## Licence of the derived files in this folder

`tracks.npz`, `features.npz` and `tokens.json` are derived from the three sources above
and keep their terms:

* Tracks with source `osm` contain information from OpenStreetMap, which is made available
  under the Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/
  © OpenStreetMap contributors, https://www.openstreetmap.org/copyright. That part of
  these files is offered under the ODbL as well.
* Tracks with source `tum` come from the TUM racetrack-database, LGPL-3.0:
  https://github.com/TUMFTM/racetrack-database
* Tracks with source `bacinger` come from bacinger/f1-circuits, MIT:
  https://github.com/bacinger/f1-circuits

The `source` field of each track in `tracks.npz` says which of these applies to it.
