// The Voxel look: a floating island of pixel-grained blocks at golden hour.
// Mirrors style_voxel() in art/blender/bloxy_scene.py; colours come from the palette the
// server sends (art/blender/palette.py).

import * as THREE from "three";
import { Geo, TILE, TrackData, addChevron, color, hash01, vnoise } from "./geo";

const ISLAND_BOTTOM = -5.75;

/** Lambert material with per-texel lightness noise: 8 texels per block, on the world grid. */
export function grainMaterial(): THREE.MeshLambertMaterial {
  const m = new THREE.MeshLambertMaterial({ vertexColors: true });
  m.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute float grain;\nvarying float vGrain;\nvarying vec3 vWPos;\nvarying vec3 vWNrm;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvGrain = grain;\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWNrm = normal;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying float vGrain;\nvarying vec3 vWPos;\nvarying vec3 vWNrm;")
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
        {
          vec3 q = (vWPos - vWNrm * 0.004) * 8.0;
          vec3 texel = floor(q);
          float n = fract(sin(dot(texel, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
          // Fade the grain out once a texel is smaller than a pixel, so the overview does not shimmer.
          float px = max(fwidth(q.x), max(fwidth(q.y), fwidth(q.z)));
          float fade = clamp(1.7 - 0.9 * px, 0.0, 1.0);
          diffuseColor.rgb *= 1.0 + vGrain * fade * (n * 2.0 - 1.0);
        }`,
      );
  };
  return m;
}

export interface VoxelWorld {
  group: THREE.Group;
  coins: THREE.InstancedMesh;
  coinBase: { x: number; y: number; z: number; ang: number }[];
  dispose(): void;
}

export function buildVoxelWorld(T: TrackData): VoxelWorld {
  const S = T.msg.palette.styles.voxel;
  const G = T.G;
  const C = {
    grass: color(S.grass), grassAlt: color(S.grass_alt), dirt: color(S.dirt), road: color(S.road),
    roadSide: color(S.road_side), curbA: color(S.curb_a), curbB: color(S.curb_b), wall: color(S.wall),
    wallHot: color(S.wall_hot), wallAlt: color("#CFCBC0"), hedge: color("#3F8A3C"), hedgeAlt: color("#48963F"),
    hedgeSide: color("#2F6E30"), boostPad: color(S.boost_pad), boost: color(S.boost, 1.5), line: color(S.line),
    chkL: color(S.check_light), chkD: color(S.check_dark), gate: color(S.gate), trunk: color(S.trunk),
    leaf: color(S.leaf), leafAlt: color(S.leaf_alt), path: color(S.shortcut), pathAlt: color(S.shortcut_alt),
  };

  // Height field: each tile is one column.
  interface Col { top: number; c: THREE.Color; side: THREE.Color; grain: number; lip: boolean }
  const cols: Col[] = new Array(G * G);
  for (let iy = 0; iy < G; iy++) {
    for (let ix = 0; ix < G; ix++) {
      const k = iy * G + ix;
      const t = T.tiles[k], h = T.h[k], s = T.seg[k];
      const even = (ix + iy) % 2 === 0;
      let col: Col;
      if (t === TILE.grass) {
        const cl = T.clear[k];
        const bump = cl >= 2 ? 0.5 * Math.floor(Math.min(cl - 1, 3) * 1.25 * vnoise(ix / 6, iy / 6, 7)) : 0;
        col = { top: h + bump, c: even ? C.grass : C.grassAlt, side: C.dirt, grain: 0.1, lip: true };
      } else if (t === TILE.curb) {
        const c = s % 2 === 0 ? C.curbA : C.curbB;
        col = { top: h + 0.0625, c, side: c, grain: 0.05, lip: false };
      } else if (t === TILE.wall) {
        if (T.inner[k]) {
          const hot = Math.abs(T.kappa[s]) > 0.085;
          const c = hot ? (even ? C.wallHot : C.wall) : even ? C.wall : C.wallAlt;
          col = { top: h + 0.625, c, side: c, grain: 0.06, lip: false };
        } else {
          col = { top: h + 0.5 + 0.25 * Math.round(hash01(ix, iy, 9)), c: even ? C.hedge : C.hedgeAlt, side: C.hedgeSide, grain: 0.16, lip: false };
        }
      } else if (t === TILE.boost) {
        col = { top: h, c: C.boostPad, side: C.roadSide, grain: 0.05, lip: false };
      } else if (t === TILE.shortcut) {
        col = { top: h - 0.0625, c: hash01(ix, iy, 11) < 0.6 ? C.path : C.pathAlt, side: C.dirt, grain: 0.14, lip: false };
      } else {
        col = { top: h, c: C.road, side: C.roadSide, grain: 0.07, lip: false };
      }
      cols[k] = col;
    }
  }

  const g = new Geo();
  const glow = new Geo();
  const dirs: [number, number][] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  for (let iy = 0; iy < G; iy++) {
    for (let ix = 0; ix < G; ix++) {
      const k = iy * G + ix;
      const col = cols[k];
      g.quad([ix, iy, col.top], [ix + 1, iy, col.top], [ix + 1, iy + 1, col.top], [ix, iy + 1, col.top], [0, 0, 1], col.c, col.grain);
      for (const [dx, dy] of dirs) {
        const jx = ix + dx, jy = iy + dy;
        const low = jx < 0 || jx >= G || jy < 0 || jy >= G ? ISLAND_BOTTOM : cols[jy * G + jx].top;
        if (low >= col.top - 1e-6) continue;
        // The shared edge, in track space.
        const e0: [number, number] = dx === 1 ? [ix + 1, iy] : dy === 1 ? [ix, iy + 1] : [ix, iy];
        const e1: [number, number] = dx === -1 ? [ix, iy + 1] : dy === -1 ? [ix + 1, iy] : [ix + 1, iy + 1];
        const side = (z0: number, z1: number, c: THREE.Color, grain: number) =>
          g.quad([e0[0], e0[1], z0], [e1[0], e1[1], z0], [e1[0], e1[1], z1], [e0[0], e0[1], z1], [dx, dy, 0], c, grain);
        if (col.lip) {
          const lip = Math.max(low, col.top - 0.125);
          side(lip, col.top, col.c, col.grain);
          if (low < lip) side(low, lip, col.side, 0.1);
        } else {
          // Deep faces (the island's rim) turn to dirt a block below the surface.
          const deep = col.top - 1.25;
          side(Math.max(low, deep), col.top, col.side, col.grain);
          if (low < deep) side(low, deep, C.dirt, 0.1);
        }
      }
      const t = T.tiles[k];
      if (t === TILE.grass && T.clear[k] >= 3 && hash01(ix, iy, 3) < 0.06) {
        const lm = hash01(ix, iy, 4) < 0.5 ? C.leaf : C.leafAlt;
        const th = 0.75 + (0.5 * Math.round(hash01(ix, iy, 5) * 2)) / 2;
        const x = ix + 0.5, y = iy + 0.5;
        g.box(x, y, col.top + th / 2, 0.375, 0.375, th, 0, C.trunk, 0.1);
        g.box(x, y, col.top + th + 0.4375, 1.375, 1.375, 0.875, 0, lm, 0.14, undefined, true);
        g.box(x, y, col.top + th + 1.125, 0.875, 0.875, 0.5, 0, lm, 0.14);
      } else if (t === TILE.boost) {
        addChevron(glow, ix + 0.5, iy + 0.5, col.top + 0.03, T.segTangent(T.seg[k]), C.boost);
      }
    }
  }
  // Underside of the island.
  g.quad([0, 0, ISLAND_BOTTOM], [G, 0, ISLAND_BOTTOM], [G, G, ISLAND_BOTTOM], [0, G, ISLAND_BOTTOM], [0, 0, -1], C.dirt, 0.1);

  // Painted lines: thin, following the track direction.
  for (let gi = 1; gi < T.gates; gi++) {
    const f = T.frame((gi * T.M) / T.gates);
    g.box(f.p[0], f.p[1], T.heightAt(f.p[0], f.p[1]) + 0.012, 0.25, 2 * T.hw - 0.5, 0.02, f.ang, C.line, 0.04);
  }
  {
    const f = T.frame(0);
    const cell = 0.5, rows = 4, colsN = Math.floor((2 * T.hw - 0.4) / cell);
    const z = T.heightAt(f.p[0], f.p[1]) + 0.012;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < colsN; c++) {
        const a = (r - (rows - 1) / 2) * cell, b = (c - (colsN - 1) / 2) * cell;
        g.box(f.p[0] + f.tan[0] * a + f.nrm[0] * b, f.p[1] + f.tan[1] * a + f.nrm[1] * b, z, cell, cell, 0.02, f.ang,
          (r + c) % 2 === 0 ? C.chkL : C.chkD, 0.04);
      }
    }
  }
  // Arches over the start line and three more gates.
  const reach = T.hw + 0.75;
  for (let gi = 0; gi < T.gates; gi += Math.max(1, Math.floor(T.gates / 4))) {
    const f = T.frame((gi * T.M) / T.gates);
    const start = gi === 0;
    const postH = start ? 3.2 : 2.4;
    const nAng = Math.atan2(f.nrm[1], f.nrm[0]);
    let top = -Infinity;
    for (const sgn of [-1, 1]) {
      const qx = f.p[0] + f.nrm[0] * reach * sgn, qy = f.p[1] + f.nrm[1] * reach * sgn;
      const ix = Math.min(G - 1, Math.max(0, Math.floor(qx))), iy = Math.min(G - 1, Math.max(0, Math.floor(qy)));
      const z = cols[iy * G + ix].top;
      top = Math.max(top, z + postH);
      g.box(qx, qy, z + postH / 2, 0.34, 0.34, postH, 0, C.gate, 0.05);
    }
    if (start) {
      const n = 12, segLen = (2 * reach) / n;
      for (let j = 0; j < n; j++) {
        const d = -reach + (j + 0.5) * segLen;
        g.box(f.p[0] + f.nrm[0] * d, f.p[1] + f.nrm[1] * d, top - 0.27, segLen, 0.3, 0.55, nAng, j % 2 === 0 ? C.chkL : C.chkD, 0.04, undefined, true);
      }
    } else {
      g.box(f.p[0], f.p[1], top - 0.13, 2 * reach + 0.34, 0.2, 0.26, nAng, C.chkL, 0.04, undefined, true);
    }
  }

  const group = new THREE.Group();
  const mat = grainMaterial();
  const mesh = new THREE.Mesh(g.build(), mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);
  const glowMat = new THREE.MeshBasicMaterial({ vertexColors: true });
  const glowMesh = new THREE.Mesh(glow.build(), glowMat);
  group.add(glowMesh);

  // Coins: small gold slabs standing on the road, facing along the track.
  const coinMat = new THREE.MeshStandardMaterial({ color: S.coin, metalness: 0.55, roughness: 0.35, emissive: S.coin, emissiveIntensity: 0.35 });
  const coinGeo = new THREE.BoxGeometry(0.125, 0.5, 0.5);
  const coins = new THREE.InstancedMesh(coinGeo, coinMat, Math.max(1, T.msg.coins.length));
  coins.count = T.msg.coins.length;
  coins.castShadow = true;
  const coinBase = T.msg.coins.map(([x, y]) => {
    const k = Math.floor(y) * G + Math.floor(x);
    return { x, y, z: T.heightAt(x, y) + 0.5, ang: T.segTangent(T.seg[k]) };
  });
  group.add(coins);

  return {
    group, coins, coinBase,
    dispose() {
      mesh.geometry.dispose(); mat.dispose(); glowMesh.geometry.dispose(); glowMat.dispose(); coinGeo.dispose(); coinMat.dispose();
    },
  };
}
