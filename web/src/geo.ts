// Merged-geometry builder shared by both looks, plus the track helpers that mirror
// art/blender/bloxy_scene.py (same hashes, so the web island matches the Blender renders).
//
// Track space is (x, y) in tiles with z up. Three.js space is (x, z, -y): a rotation, not a
// mirror, so headings and the kart model keep their handedness.

import * as THREE from "three";
import type { TrackMsg } from "./protocol";

export const TILE = { grass: 0, asphalt: 1, curb: 2, wall: 3, boost: 4, gate: 5, start: 6, shortcut: 7, coin: 8 } as const;

export function hash01(ix: number, iy: number, salt = 0): number {
  let n = (Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(salt, 83492791)) >>> 0;
  n = Math.imul(n ^ (n >>> 13), 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) & 0xffff) / 65535;
}

export function vnoise(x: number, y: number, salt = 0): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  let fx = x - x0;
  let fy = y - y0;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  const a = hash01(x0, y0, salt);
  const b = hash01(x0 + 1, y0, salt);
  const c = hash01(x0, y0 + 1, salt);
  const d = hash01(x0 + 1, y0 + 1, salt);
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}

export function color(hex: string, gain = 1): THREE.Color {
  return new THREE.Color(hex).multiplyScalar(gain);
}

type V3 = [number, number, number];

export class Geo {
  private pos: number[] = [];
  private nrm: number[] = [];
  private col: number[] = [];
  private grain: number[] = [];
  private idx: number[] = [];

  /** Four corners in track space (x, y, z-up), in order around the face. */
  quad(a: V3, b: V3, c: V3, d: V3, n: V3, col: THREE.Color, grain = 0): void {
    const base = this.pos.length / 3;
    for (const p of [a, b, c, d]) {
      this.pos.push(p[0], p[2], -p[1]);
      this.nrm.push(n[0], n[2], -n[1]);
      this.col.push(col.r, col.g, col.b);
      this.grain.push(grain);
    }
    // Wind the triangles to face along n.
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const facing = (uy * vz - uz * vy) * n[0] + (uz * vx - ux * vz) * n[1] + (ux * vy - uy * vx) * n[2];
    if (facing >= 0) this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    else this.idx.push(base, base + 2, base + 1, base, base + 3, base + 2);
  }

  /** Box centred at (x, y, z) in track space, size (sx, sy, sz), turned by `rot` about up. */
  box(x: number, y: number, z: number, sx: number, sy: number, sz: number, rot: number, col: THREE.Color, grain = 0,
      top?: THREE.Color, bottom = false): void {
    const c = Math.cos(rot), s = Math.sin(rot);
    const P = (lx: number, ly: number, lz: number): V3 => [x + lx * c - ly * s, y + lx * s + ly * c, z + lz];
    const N = (lx: number, ly: number): V3 => [lx * c - ly * s, lx * s + ly * c, 0];
    const hx = sx / 2, hy = sy / 2, hz = sz / 2;
    this.quad(P(-hx, -hy, hz), P(hx, -hy, hz), P(hx, hy, hz), P(-hx, hy, hz), [0, 0, 1], top ?? col, grain);
    if (bottom) this.quad(P(-hx, -hy, -hz), P(hx, -hy, -hz), P(hx, hy, -hz), P(-hx, hy, -hz), [0, 0, -1], col, grain);
    this.quad(P(hx, -hy, -hz), P(hx, hy, -hz), P(hx, hy, hz), P(hx, -hy, hz), N(1, 0), col, grain);
    this.quad(P(-hx, -hy, -hz), P(-hx, hy, -hz), P(-hx, hy, hz), P(-hx, -hy, hz), N(-1, 0), col, grain);
    this.quad(P(-hx, hy, -hz), P(hx, hy, -hz), P(hx, hy, hz), P(-hx, hy, hz), N(0, 1), col, grain);
    this.quad(P(-hx, -hy, -hz), P(hx, -hy, -hz), P(hx, -hy, hz), P(-hx, -hy, hz), N(0, -1), col, grain);
  }

  get empty(): boolean {
    return this.idx.length === 0;
  }

  build(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(this.nrm, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(this.col, 3));
    g.setAttribute("grain", new THREE.Float32BufferAttribute(this.grain, 1));
    g.setIndex(new THREE.Uint32BufferAttribute(this.idx, 1));
    return g;
  }
}

/** Derived per-track data both looks need. */
export class TrackData {
  readonly G: number;
  readonly tiles: number[];
  readonly h: number[];
  readonly seg: number[];
  readonly kappa: number[];
  readonly cl: [number, number][];
  readonly M: number;
  readonly hw: number;
  readonly gates: number;
  readonly ds: number;
  /** Chebyshev distance (capped) from each grass tile to the nearest non-grass tile. */
  readonly clear: Uint8Array;
  /** Wall tiles that touch the road: the barrier ring. */
  readonly inner: Uint8Array;

  constructor(readonly msg: TrackMsg) {
    const G = (this.G = msg.grid);
    this.tiles = msg.tiles;
    this.h = msg.height.map((v) => v / msg.height_units);
    this.seg = msg.seg;
    this.kappa = msg.kappa;
    this.cl = msg.centerline;
    this.M = this.cl.length;
    this.hw = msg.half_width;
    this.gates = msg.gates;
    this.ds = msg.meta.length / this.M;

    let clear = new Uint8Array(G * G);
    for (let k = 0; k < G * G; k++) clear[k] = this.tiles[k] !== TILE.grass ? 0 : 9;
    for (let pass = 0; pass < 5; pass++) {
      const next = new Uint8Array(clear);
      for (let iy = 0; iy < G; iy++) {
        for (let ix = 0; ix < G; ix++) {
          const k = iy * G + ix;
          if (clear[k] === 0) continue;
          let m = 9;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const jx = ix + dx, jy = iy + dy;
              if (jx >= 0 && jx < G && jy >= 0 && jy < G) m = Math.min(m, clear[jy * G + jx]);
            }
          }
          next[k] = Math.min(clear[k], m + 1);
        }
      }
      clear = next;
    }
    this.clear = clear;

    this.inner = new Uint8Array(G * G);
    for (let iy = 0; iy < G; iy++) {
      for (let ix = 0; ix < G; ix++) {
        if (this.tiles[iy * G + ix] !== TILE.wall) continue;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const jx = ix + dx, jy = iy + dy;
            if (jx < 0 || jx >= G || jy < 0 || jy >= G) continue;
            const t = this.tiles[jy * G + jx];
            if (t !== TILE.grass && t !== TILE.wall) this.inner[iy * G + ix] = 1;
          }
        }
      }
    }
  }

  heightAt(x: number, y: number): number {
    const ix = Math.min(this.G - 1, Math.max(0, Math.floor(x)));
    const iy = Math.min(this.G - 1, Math.max(0, Math.floor(y)));
    const k = iy * this.G + ix;
    return this.h[k] - (this.tiles[k] === TILE.shortcut ? 0.0625 : 0);
  }

  /** Centreline point and unit tangent at fractional index s. */
  frame(s: number): { p: [number, number]; tan: [number, number]; nrm: [number, number]; ang: number } {
    const M = this.M;
    const i = ((Math.floor(s) % M) + M) % M;
    const t = s - Math.floor(s);
    const a = this.cl[i], b = this.cl[(i + 1) % M], prev = this.cl[(i - 1 + M) % M];
    let tx = b[0] - prev[0], ty = b[1] - prev[1];
    const len = Math.hypot(tx, ty) || 1;
    tx /= len;
    ty /= len;
    return { p: [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], tan: [tx, ty], nrm: [-ty, tx], ang: Math.atan2(ty, tx) };
  }

  segTangent(s: number): number {
    const a = this.cl[s % this.M], b = this.cl[(s + 1) % this.M];
    return Math.atan2(b[1] - a[1], b[0] - a[0]);
  }

  /** Catmull-Rom subdivision of the centreline: the smooth loop the edge lines follow. */
  smoothLoop(sub = 4): [number, number][] {
    const out: [number, number][] = [];
    const M = this.M;
    for (let i = 0; i < M; i++) {
      const p0 = this.cl[(i - 1 + M) % M], p1 = this.cl[i], p2 = this.cl[(i + 1) % M], p3 = this.cl[(i + 2) % M];
      for (let k = 0; k < sub; k++) {
        const t = k / sub;
        const f = (j: 0 | 1) =>
          0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t * t +
            (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t * t * t);
        out.push([f(0), f(1)]);
      }
    }
    return out;
  }

  /** Bounding box of everything that is not grass, in track space. */
  bounds(): { x0: number; y0: number; x1: number; y1: number } {
    let x0 = this.G, y0 = this.G, x1 = 0, y1 = 0;
    for (let iy = 0; iy < this.G; iy++) {
      for (let ix = 0; ix < this.G; ix++) {
        if (this.tiles[iy * this.G + ix] === TILE.grass) continue;
        x0 = Math.min(x0, ix); y0 = Math.min(y0, iy); x1 = Math.max(x1, ix + 1); y1 = Math.max(y1, iy + 1);
      }
    }
    return { x0, y0, x1, y1 };
  }
}

// Boost-pad arrow, pointing along +x, in a unit tile.
export const CHEVRON: [number, number][] = [[-0.3, -0.34], [0.02, -0.34], [0.34, 0], [0.02, 0.34], [-0.3, 0.34], [0.02, 0]];

export function addChevron(g: Geo, x: number, y: number, z: number, ang: number, col: THREE.Color): void {
  const c = Math.cos(ang), s = Math.sin(ang);
  const P = (i: number): [number, number, number] => [x + CHEVRON[i][0] * c - CHEVRON[i][1] * s, y + CHEVRON[i][0] * s + CHEVRON[i][1] * c, z];
  g.quad(P(0), P(1), P(2), P(5), [0, 0, 1], col);
  g.quad(P(5), P(2), P(3), P(4), [0, 0, 1], col);
}
