// WebSocket client: decodes the 30 Hz race frames, interpolates between them at display
// rate, and drives the scene and the HUD.

import "@fontsource/barlow-condensed/500.css";
import "@fontsource/barlow-condensed/600.css";
import "@fontsource/barlow-condensed/700.css";
import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "./style.css";

import { CasinoHud } from "./casinoHud";
import { CameraMode, IsoScene, KartPose, Look } from "./isoScene";
import { PitWallDrawer } from "./pitWallDrawer";
import { Frame, KartState, Mode, ServerMsg, TICK_S, TrackMsg, decodeFrame } from "./protocol";

const canvas = document.getElementById("scene") as HTMLCanvasElement;
const hudRoot = document.getElementById("hud") as HTMLElement;
const scene = new IsoScene(canvas);
const pit = new PitWallDrawer(hudRoot);

const query = new URLSearchParams(location.search);
// Frame-rate budget. The browser shares the GPU with the trainer, and every frame it draws
// is time the trainer does not get: measured on the RTX 5070, about 1% of training
// throughput per 10 frames a second. So while training is live the page draws at the
// stream's own 30 ticks a second, and at 60 when the trainer is idle. ?fps=N overrides.
const FPS_OVERRIDE = Number(query.get("fps")) || 0;
let trainingLive = false;

let look: Look = "voxel";
let cameraMode: CameraMode = "follow";
let focus: number | null = null;
let frames: Frame[] = [];
let trackSeed = -1;
let pendingTrack: TrackMsg | null = null;
let ready = false;

const post = (url: string, body?: unknown) =>
  fetch(url, { method: "POST", headers: body ? { "content-type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined }).catch(() => undefined);

const hud = new CasinoHud(hudRoot, {
  spin: () => void post("/api/seed/spin"),
  setMode: (mode: Mode) => void post("/api/mode", { mode }),
  setLook: (l) => setLook(l),
  setCamera: (m) => setCamera(m),
  focus: (slot) => {
    focus = slot;
    hud.setFocus(slot);
    if (slot !== null) setCamera("follow");
  },
  togglePitWall: () => pit.toggle(),
});

function setLook(l: Look): void {
  look = l;
  scene.setLook(l);
  hud.setLook(l);
}

function setCamera(m: CameraMode): void {
  cameraMode = m;
  scene.setCameraMode(m);
  hud.setCamera(m);
}

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "s") hud.requestSpin();
  else if (k === "v") setLook(look === "voxel" ? "holo" : "voxel");
  else if (k === "c") setCamera(cameraMode === "follow" ? "circuit" : "follow");
  else if (k === "p") pit.toggle();
  else if (k === "escape" && pit.isOpen) pit.toggle(false);
});

function applyTrack(msg: TrackMsg): void {
  trackSeed = msg.meta.seed;
  frames = [];
  scene.setTrack(msg);
  hud.setTrack(msg);
  focus = null;
}

function connect(): void {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/race`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => hud.setConnection(true);
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      const msg = JSON.parse(e.data) as ServerMsg;
      if (msg.type === "track") {
        if (ready) applyTrack(msg);
        else pendingTrack = msg;
      } else if (msg.type === "record") hud.showRecord(msg);
      else if (msg.type === "results") hud.showResults(msg);
      return;
    }
    const f = decodeFrame(e.data as ArrayBuffer, performance.now());
    if (!f || f.seed !== (trackSeed >>> 0)) return;
    frames.push(f);
    if (frames.length > 8) frames.shift();
  };
  ws.onclose = () => {
    hud.setConnection(false);
    window.setTimeout(connect, 1500);
  };
}

function lerpAngle(a: number, b: number, t: number): number {
  const d = Math.atan2(Math.sin(b - a), Math.cos(b - a));
  return a + d * t;
}

function mix(a: KartState, b: KartState, t: number): KartPose {
  // A respawn or grid reset is a jump, not a slide.
  if (Math.hypot(b.x - a.x, b.y - a.y) > 4) return { x: b.x, y: b.y, heading: b.heading, speed: b.speed, flags: b.flags };
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, heading: lerpAngle(a.heading, b.heading, t), speed: a.speed + (b.speed - a.speed) * t, flags: b.flags };
}

let last = performance.now();
let shown = 0;
let shownSince = performance.now();
let slow = 0;
let lastDraw = 0;
function loop(now: number): void {
  const frameMs = 1000 / (FPS_OVERRIDE || (trainingLive ? 30 : 60));
  // Ask for the next animation frame only when one is due. Requesting every display
  // refresh and skipping most of them still wakes the browser's GPU process each time.
  const wait = frameMs - (now - lastDraw) - 5;
  if (wait > 4) {
    window.setTimeout(() => requestAnimationFrame(loop), wait);
    return;
  }
  requestAnimationFrame(loop);
  if (now - lastDraw < frameMs - 2) return;
  lastDraw = now;
  shown++;
  if (now - last > frameMs * 1.6) slow++;
  if (now - shownSince >= 2000) {
    // The server keeps the latest figure in /api/state.
    void post("/api/viewer", { fps: (shown * 1000) / (now - shownSince), slow_frames: slow, look, renderer: scene.gpuName });
    shown = slow = 0;
    shownSince = now;
  }
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (frames.length) {
    // Render two ticks behind the newest frame so there is always a pair to interpolate.
    const newest = frames[frames.length - 1];
    trainingLive = newest.sps > 0;
    const renderTick = newest.tick - 2 + (now - newest.received) / (TICK_S * 1000);
    let a = frames[0], b = frames[0];
    for (let i = 0; i < frames.length - 1; i++) {
      if (frames[i].tick <= renderTick) {
        a = frames[i];
        b = frames[i + 1];
      }
    }
    const t = Math.min(1, Math.max(0, (renderTick - a.tick) / Math.max(1, b.tick - a.tick)));
    const same = a.karts.length === b.karts.length;
    const poses = b.karts.map((k, i) => (same ? mix(a.karts[i], k, t) : { x: k.x, y: k.y, heading: k.heading, speed: k.speed, flags: k.flags }));
    const ghost = b.ghost ? (a.ghost ? mix(a.ghost, b.ghost, t) : b.ghost) : null;
    const leader = b.karts.findIndex((k) => k.place === 0);
    scene.update(dt, poses, ghost, focus ?? Math.max(0, leader), hud.insets());
    hud.update(b, b.karts, b.karts.map((_, i) => scene.project(i)), ghost);
  }
  scene.render();
}

// Deep links: ?look=holo&camera=circuit&pit=1 open a given view. ?hold=N keeps the page
// "loading" for N seconds so a headless screenshot (tools/webshot.sh) catches the race.
if (query.get("look") === "holo") setLook("holo");
if (query.get("camera") === "circuit") setCamera("circuit");
if (query.get("pit") === "1") pit.toggle(true);
if (query.has("hold")) {
  const s = document.createElement("script");
  s.src = `/api/hold/${Number(query.get("hold")) || 0}`;
  document.head.append(s);
}

void scene.load().then(() => {
  ready = true;
  if (pendingTrack) applyTrack(pendingTrack);
  pendingTrack = null;
  if (query.get("spin") === "1") window.setTimeout(() => hud.requestSpin(), 1500);
});
connect();
requestAnimationFrame(loop);
