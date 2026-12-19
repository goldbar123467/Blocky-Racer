---
name: blocky-racer-art
description: Art direction and Blender look-dev workflow for Blocky Racer. Use before creating or changing anything visual in this repo - Blender scenes, kart or track assets, the Three.js broadcast view, HUD colours, the hologram/tactical view, or renders to show Clark.
---

# Blocky Racer art direction

Two looks, chosen by Clark from real renders on 2026-12-19. Both show the same track and
the same eight karts; they are two views of one race, not two themes to pick between.

| Look | What it is | Used for |
| --- | --- | --- |
| **Voxel** | A floating island of pixel-textured blocks at golden hour: grass with dirt sides, trees, hedge banks, red/cream barrier blocks, long warm shadows | The race world: the live broadcast view |
| **Hologram** | The track as a glowing projection on black: cyan grid, wire-frame barrier cubes, smooth bright edge lines, self-lit karts on rings | The tactical/data view: track cards, the Pit Wall drawer, ghost replays, mass-training views |

Reference renders are in `art/renders/` (`voxel_*.jpg`, `holo_*.jpg`). Compare new work
against them. The tokens (colours, light, bloom) live in `art/blender/palette.py`; the
web view must use the same values.

## What was rejected, and why it matters

- **Toy-block diorama**: smooth bevelled blocks, flat untextured colour, cream walls, a
  kelly-green checker, a board on a plinth. Clark: "i hate that aesthetic". Do not drift
  back to it. Its tells are bevels, flat fills and a tabletop.
- **Neon night street** was shown and not picked.

## Voxel rules

- Blocks are hard-edged cubes: no bevels, no rounding, no smooth shading.
- Every surface has texel grain: 8 texels per block, per-texel lightness noise (about
  5-15%), aligned to the world grid. In Three.js that means nearest-neighbour sampling,
  never a blurred texture and never a flat fill.
- Grass blocks have dirt sides with a one-texel grass lip. The island has a dirt body.
- Terrain steps in half blocks, only away from the road. The road itself stays flat.
- The wall tiles that touch the road are the barrier (cream and grey checker, red and
  cream in corners). Wall tiles behind them are a raised hedge bank, not more barrier.
- Painted lines (checkpoints, start checker) are thin and follow the track direction.
- Shortcuts are sunken sandy-dirt corridors cut through the barrier; coins are small
  gold slabs standing on the road, facing along the track.
- Light: one low warm sun (about 31 degrees up) with a blue sky fill, so shadow sides go
  cool. Shadows must be visible and soft-edged, not black.
- Karts: blocky, 8-sided wheels, saturated body colour, contrasting helmet and wings.

## Hologram rules

- Nothing is lit by a sun: everything visible is emissive, on near-black.
- The ground is a dim cyan grid that fades out away from the track. The road grid is
  brighter than the ground grid.
- Barriers are wire-frame cubes with faint glass, only on the ring touching the road;
  orange where the corner is sharp.
- The road edges are smooth, continuous bright lines. They are the one non-blocky
  element and they carry the shape of the track.
- Karts are self-lit in their livery colour, each on a ground ring of the same colour.
- Shortcuts are road plates with an amber grid; coins are small yellow diamonds.
- Bloom is on, but restrained: lines glow, they do not smear into fog.

## Karts and liveries

- Eight identities, the same in both looks: Marigold, Sky, Clover, Lemon, Cobalt,
  Vermilion, Orchid, Chalk (`LIVERIES` for lit scenes, `LIVERIES_GLOW` for hologram).
- `web/public/models/kart.glb` is the web asset: +Y up, nose toward +Z, length 1 unit,
  wheels on y=0, about 400 triangles. Its materials are named `body`, `stripe`, `tire`,
  `hub`, `dark`, `suit`, `visor`, `glow`; recolour `body` and `stripe` per livery.
- Never identify a kart by colour alone in the HUD: pair it with its name or number.

## Working in Blender

Blender 5.3 runs on Windows and is driven live through the Blender MCP server. It must be
open with the "MCP for Blender" add-on running.

- Tracks come from `engine/trackgen.py` (96x96 tiles, road 4 tiles wide); the track
  JSON Blender reads is written by `uv run python -m engine.trackgen out/tracks <seed>`.
- Build and render both looks: `art/render.sh [seed] [voxel|holo ...]`. Renders go to
  `art/renders/<style>_<grid|mid|overview>.png` (git keeps the `.jpg` copies); scenes "Voxel" and "Holo" are replaced
  in the open file (`art/lookdev.blend`, not committed).
- One-off calls: `python3 tools/bmcp.py call <tool> '<json>'`, or
  `python3 tools/bmcp.py code <file.py>` to run Python in Blender.
- Scene code is `art/blender/bloxy_scene.py`. Tiles are merged into one mesh per
  material (the `Batches` class); do not create one object per tile.
- Re-export the kart with `bloxy_scene.export_kart(path)`, then check the .glb (node and
  material names, bounding box) before relying on it.
- Do not use the MCP server's paid or online tools (generate_3d, generate_image,
  generate_video, render_cloud, import_asset) unless Clark asks.

## The web view (Three.js)

`web/src/voxelWorld.ts` and `web/src/holoWorld.ts` mirror `style_voxel()` and
`style_holo()` block for block, with the same hashes (`geo.ts`), so a seed looks the same
in the browser as in Blender. Change a look in both places.

- Colours come from `palette.py` through the server's track message; do not hard-code a
  second copy in the web code.
- Voxel grain is a shader patch on a Lambert material (`grainMaterial`), not a texture.
  It fades out when a texel is smaller than a pixel, so the circuit view does not shimmer.
- Lighting was tuned against the renders: sun 4.6, sky fill lifted 40% toward white at
  2.2. With a weaker or more saturated fill the road goes navy and the grass goes dark.
- The sun's shadow map is rendered once per track. Karts get a contact-shadow quad.
- Hologram brightness is set by the colour gains in `holoWorld.ts` and the kart
  materials in `isoScene.ts`. Above about 1.0 a cluster of karts blooms into a white blob.
- HUD: slate panels (`#12151C`), one gold accent (`#F2B632`), Barlow Condensed for
  numbers and names, slanted slab ends. Chart lines use `#C98F1C`, which passes the
  dataviz lightness check on the dark panel; the brighter gold does not.
- Screenshots without a visible browser: `tools/webshot.sh NAME "look=holo&camera=circuit"`
  (headless Windows Chrome, real GPU) writes `out/web/NAME.png`. Deep links: `look`,
  `camera`, `pit=1`, `zoom`, `shadows=0`.

## Review loop (do this before showing anything)

1. Render `grid` (close) and `overview` (whole track) for the look you touched.
2. Open the images and judge them: at thumbnail size, can you tell the road, the
   barriers and each kart apart? At full size, is anything flat, bevelled, jagged by
   accident, or washed out by bloom?
3. Fix what you see, re-render, and only then show Clark. Show images, not descriptions.
