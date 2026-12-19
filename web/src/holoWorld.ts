// The Hologram look: the track as a projection on black. Nothing is lit; every visible
// element is emissive. Mirrors style_holo() in art/blender/bloxy_scene.py.

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { Geo, TILE, TrackData, addChevron, color } from "./geo";

export interface HoloWorld {
  group: THREE.Group;
  coins: THREE.InstancedMesh;
  coinBase: { x: number; y: number; z: number; ang: number }[];
  lineMaterial: LineMaterial;
  dispose(): void;
}

/** The 12 edges of a box as line segments, appended to pos/col. */
function wireBox(pos: number[], col: number[], x: number, y: number, z: number, sx: number, sy: number, sz: number, c: THREE.Color): void {
  const hx = sx / 2, hy = sy / 2, hz = sz / 2;
  const v = (i: number): [number, number, number] => [x + (i & 1 ? hx : -hx), z + (i & 4 ? hz : -hz), -(y + (i & 2 ? hy : -hy))];
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (const [a, b] of edges) {
    pos.push(...v(a), ...v(b));
    col.push(c.r, c.g, c.b, c.r, c.g, c.b);
  }
}

export function buildHoloWorld(T: TrackData): HoloWorld {
  const S = T.msg.palette.styles.holo;
  const G = T.G;
  const C = {
    plate: color(S.ground), seam: color(S.seam, 0.5), plateRoad: color(S.road), seamRoad: color(S.road_seam, 0.8),
    seamShortcut: color(S.shortcut, 1.0), curbA: color(S.curb_a, 1.3), curbB: color(S.curb_b, 0.9), frame: color(S.wall, 1.05),
    frameHot: color(S.trim_hot, 1.25), edge: color(S.wall, 2.4), boost: color(S.boost, 1.9), line: color(S.line, 0.85),
    chkL: color(S.check_light, 0.7), chkD: color(S.check_dark), gate: color(S.gate, 1.6), coin: color(S.coin, 1.9),
  };

  const g = new Geo();
  const glass = new Geo();
  const wirePos: number[] = [];
  const wireCol: number[] = [];
  const flat = (x: number, y: number, z: number, size: number, c: THREE.Color) => {
    const r = size / 2;
    g.quad([x - r, y - r, z], [x + r, y - r, z], [x + r, y + r, z], [x - r, y + r, z], [0, 0, 1], c);
  };
  for (let iy = 0; iy < G; iy++) {
    for (let ix = 0; ix < G; ix++) {
      const k = iy * G + ix;
      const t = T.tiles[k], h = T.h[k], s = T.seg[k];
      const x = ix + 0.5, y = iy + 0.5;
      const ground = t === TILE.grass || (t === TILE.wall && !T.inner[k]);
      if (ground) {
        // The projection fades out away from the track.
        const far = t === TILE.grass ? T.clear[k] : 0;
        if (far > 5) continue;
        flat(x, y, h - 0.03, 1, color(S.seam, 0.5 * (1 - far / 7)));
        flat(x, y, h, 0.9, C.plate);
        continue;
      }
      flat(x, y, h - 0.03, 1, t === TILE.shortcut ? C.seamShortcut : C.seamRoad);
      flat(x, y, h, 0.9, C.plateRoad);
      if (t === TILE.wall) {
        const hot = Math.abs(T.kappa[s]) > 0.085;
        wireBox(wirePos, wireCol, x, y, h + 0.32, 0.9, 0.9, 0.6, hot ? C.frameHot : C.frame);
        glass.box(x, y, h + 0.32, 0.86, 0.86, 0.56, 0, hot ? C.frameHot : C.frame);
      } else if (t === TILE.boost) {
        addChevron(g, x, y, h + 0.02, T.segTangent(s), C.boost);
      }
    }
  }

  // Road edges: smooth, continuous bright lines. The one un-blocky element.
  const loop = T.smoothLoop(4);
  const n = loop.length;
  for (const lateral of [T.hw - 0.1, -(T.hw - 0.1)]) {
    const pts: [number, number, number][] = [];
    for (let i = 0; i < n; i++) {
      const a = loop[(i - 1 + n) % n], b = loop[(i + 1) % n];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
      pts.push([loop[i][0] + nx * lateral, loop[i][1] + ny * lateral, T.heightAt(loop[i][0], loop[i][1]) + 0.06]);
    }
    for (let i = 0; i < n; i++) {
      const p = pts[i], q = pts[(i + 1) % n];
      wirePos.push(p[0], p[2], -p[1], q[0], q[2], -q[1]);
      wireCol.push(C.edge.r, C.edge.g, C.edge.b, C.edge.r, C.edge.g, C.edge.b);
    }
  }

  // Rumble strips on the inside of corners.
  for (let j = 0; j < T.M * 2; j++) {
    const s = j * 0.5;
    const k = T.kappa[Math.floor(s) % T.M];
    if (Math.abs(k) < 0.085) continue;
    const f = T.frame(s);
    const side = k > 0 ? 1 : -1;
    const qx = f.p[0] + f.nrm[0] * side * (T.hw - 0.55), qy = f.p[1] + f.nrm[1] * side * (T.hw - 0.55);
    g.box(qx, qy, T.heightAt(qx, qy) + 0.045, T.ds * 0.5 * 0.98, 0.7, 0.03, f.ang, j % 2 === 0 ? C.curbA : C.curbB);
  }
  for (let gi = 1; gi < T.gates; gi++) {
    const f = T.frame((gi * T.M) / T.gates);
    g.box(f.p[0], f.p[1], T.heightAt(f.p[0], f.p[1]) + 0.03, 0.1, 2 * T.hw - 0.5, 0.02, f.ang, C.line);
  }
  {
    const f = T.frame(0);
    const cell = 0.5, rows = 3, colsN = Math.floor((2 * T.hw - 0.4) / cell);
    const z = T.heightAt(f.p[0], f.p[1]) + 0.03;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < colsN; c++) {
        const a = (r - (rows - 1) / 2) * cell, b = (c - (colsN - 1) / 2) * cell;
        g.box(f.p[0] + f.tan[0] * a + f.nrm[0] * b, f.p[1] + f.tan[1] * a + f.nrm[1] * b, z, cell, cell, 0.02, f.ang, (r + c) % 2 === 0 ? C.chkL : C.chkD);
      }
    }
  }
  // Arches: wire posts and a beam.
  const reach = T.hw + 0.75;
  for (let gi = 0; gi < T.gates; gi += Math.max(1, Math.floor(T.gates / 4))) {
    const f = T.frame((gi * T.M) / T.gates);
    const postH = gi === 0 ? 3.2 : 2.4;
    let top = -Infinity;
    for (const sgn of [-1, 1]) {
      const qx = f.p[0] + f.nrm[0] * reach * sgn, qy = f.p[1] + f.nrm[1] * reach * sgn;
      const z = T.heightAt(qx, qy);
      top = Math.max(top, z + postH);
      wireBox(wirePos, wireCol, qx, qy, z + postH / 2, 0.4, 0.4, postH, C.gate);
    }
    g.box(f.p[0], f.p[1], top - 0.13, 2 * reach + 0.34, 0.2, 0.26, Math.atan2(f.nrm[1], f.nrm[0]), gi === 0 ? C.chkL : C.gate, 0, undefined, true);
  }

  const group = new THREE.Group();
  const flatMat = new THREE.MeshBasicMaterial({ vertexColors: true });
  const flatMesh = new THREE.Mesh(g.build(), flatMat);
  group.add(flatMesh);

  const glassMat = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.07, depthWrite: false });
  const glassMesh = new THREE.Mesh(glass.build(), glassMat);
  glassMesh.renderOrder = 2;
  group.add(glassMesh);

  const lineGeo = new LineSegmentsGeometry();
  lineGeo.setPositions(wirePos);
  lineGeo.setColors(wireCol);
  const lineMaterial = new LineMaterial({ vertexColors: true, worldUnits: true, linewidth: 0.05 });
  const lines = new LineSegments2(lineGeo, lineMaterial);
  group.add(lines);

  // A black table far below so the projection reads as floating in the dark.
  const tableMat = new THREE.MeshBasicMaterial({ color: S.table });
  const table = new THREE.Mesh(new THREE.PlaneGeometry(900, 900), tableMat);
  table.rotation.x = -Math.PI / 2;
  table.position.set(G / 2, -0.6, -G / 2);
  group.add(table);

  // Coins: small yellow diamonds.
  const coinMat = new THREE.MeshBasicMaterial({ color: C.coin });
  const coinGeo = new THREE.OctahedronGeometry(0.22);
  const coins = new THREE.InstancedMesh(coinGeo, coinMat, Math.max(1, T.msg.coins.length));
  coins.count = T.msg.coins.length;
  const coinBase = T.msg.coins.map(([x, y]) => ({ x, y, z: T.heightAt(x, y) + 0.45, ang: 0 }));
  group.add(coins);

  return {
    group, coins, coinBase, lineMaterial,
    dispose() {
      flatMesh.geometry.dispose(); flatMat.dispose(); glassMesh.geometry.dispose(); glassMat.dispose();
      lineGeo.dispose(); lineMaterial.dispose(); table.geometry.dispose(); tableMat.dispose(); coinGeo.dispose(); coinMat.dispose();
    },
  };
}
