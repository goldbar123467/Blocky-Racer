// Wire format of the race server (engine/server.py, pack_frame). Little endian.

export const TICK_S = 1 / 30;
export const HEADER_BYTES = 36;
export const KART_BYTES = 48;
export const MODES = ["live", "championship", "ghost"] as const;
export type Mode = (typeof MODES)[number];
export const STATE = { grid: 0, racing: 1, finished: 2, replay: 3 } as const;
export const FLAG = { drift: 1, shortcut: 2, finished: 4, ghost: 8, boost: 16 } as const;

export interface KartState {
  slot: number;
  roster: number;
  lap: number;
  flags: number;
  x: number;
  y: number;
  heading: number;
  speed: number;
  drift: number;
  lapMs: number;
  bestMs: number;
  value: number;
  winProb: number;
  progress: number;
  points: number;
  place: number;
  coins: number;
}

export interface Frame {
  tick: number;
  seed: number;
  sps: number;
  gpuUtil: number;
  recordMs: number;
  raceMs: number;
  state: number;
  mode: Mode;
  raceLaps: number;
  totalStepsM: number;
  karts: KartState[];
  ghost: KartState | null;
  received: number;
}

export interface Livery {
  name: string;
  body: string;
  stripe: string;
}

export interface TrackMsg {
  type: "track";
  grid: number;
  tiles: number[];
  height: number[];
  height_units: number;
  seg: number[];
  kappa: number[];
  half_width: number;
  gates: number;
  centerline: [number, number][];
  shortcuts: number[][];
  coins: [number, number][];
  meta: {
    seed: number;
    length: number;
    total_curvature: number;
    hairpins: number;
    boosts: number;
    coins: number;
    shortcuts: number;
    elevation: number;
    difficulty: number;
    pool: string;
    family: string;
    mode: Mode;
    laps: number;
    record_ms: number;
    record_kart: string;
  };
  palette: {
    styles: { voxel: Record<string, any>; holo: Record<string, any> };
    kart: Record<string, string>;
    liveries: Livery[];
    liveries_glow: Livery[];
  };
  points: Record<string, number>;
  karts: { slot: number; name: string; policy: string; update: number; elo: number }[];
}

export interface ResultRow {
  place: number;
  kart: number;
  name: string;
  policy: string;
  finish_ms: number | null;
  best_ms: number;
  points: number;
}

export interface ResultsMsg {
  type: "results";
  seed: number;
  result: ResultRow[];
  ratings: Record<string, number>;
}

export interface RecordMsg {
  type: "record";
  seed: number;
  lap_ms: number;
  kart: number;
  name: string;
}

export type ServerMsg = TrackMsg | ResultsMsg | RecordMsg;

function readKart(v: DataView, o: number, slot: number): KartState {
  return {
    slot,
    roster: v.getUint16(o, true),
    lap: v.getUint8(o + 2),
    flags: v.getUint8(o + 3),
    x: v.getFloat32(o + 4, true),
    y: v.getFloat32(o + 8, true),
    heading: v.getFloat32(o + 12, true),
    speed: v.getFloat32(o + 16, true),
    drift: v.getFloat32(o + 20, true),
    lapMs: v.getUint32(o + 24, true),
    bestMs: v.getUint32(o + 28, true),
    value: v.getFloat32(o + 32, true),
    winProb: v.getFloat32(o + 36, true),
    progress: v.getFloat32(o + 40, true),
    points: v.getUint16(o + 44, true),
    place: v.getUint8(o + 46),
    coins: v.getUint8(o + 47),
  };
}

export function decodeFrame(buf: ArrayBuffer, received: number): Frame | null {
  const v = new DataView(buf);
  if (buf.byteLength < HEADER_BYTES || v.getUint16(0, true) !== 0xb10c || v.getUint8(2) !== 1) return null;
  const n = v.getUint8(3);
  const hasGhost = v.getUint8(31) === 1;
  if (buf.byteLength < HEADER_BYTES + (n + (hasGhost ? 1 : 0)) * KART_BYTES) return null;
  const karts: KartState[] = [];
  for (let k = 0; k < n; k++) karts.push(readKart(v, HEADER_BYTES + k * KART_BYTES, k));
  return {
    tick: v.getUint32(4, true),
    seed: v.getUint32(8, true),
    sps: v.getFloat32(12, true),
    gpuUtil: v.getFloat32(16, true),
    recordMs: v.getUint32(20, true),
    raceMs: v.getUint32(24, true),
    state: v.getUint8(28),
    mode: MODES[v.getUint8(29)] ?? "live",
    raceLaps: v.getUint8(30),
    totalStepsM: v.getFloat32(32, true),
    karts,
    ghost: hasGhost ? readKart(v, HEADER_BYTES + n * KART_BYTES, -1) : null,
    received,
  };
}

/** American odds for a win probability: 0.64 -> "-178", 0.29 -> "+245". */
export function moneyline(p: number): string {
  const q = Math.min(Math.max(p, 0.005), 0.995);
  return q >= 0.5 ? `-${Math.round((100 * q) / (1 - q))}` : `+${Math.round((100 * (1 - q)) / q)}`;
}

export function lapClock(ms: number): string {
  if (!ms || ms <= 0 || ms > 3_600_000) return "--.---";
  const s = ms / 1000;
  const m = Math.floor(s / 60);
  const rest = (s - m * 60).toFixed(3).padStart(6, "0");
  return m > 0 ? `${m}:${rest}` : rest;
}
