// Broadcast graphics over the race: timing tower with live moneyline odds, the track
// handicap card, Seed Roulette, record alerts and the race result.

import { FLAG, Frame, KartState, Mode, RecordMsg, ResultsMsg, STATE, TrackMsg, lapClock, moneyline } from "./protocol";

export interface HudActions {
  spin(): void;
  setMode(mode: Mode): void;
  setLook(look: "voxel" | "holo"): void;
  setCamera(mode: "follow" | "circuit"): void;
  focus(slot: number | null): void;
  togglePitWall(): void;
}

const ROW_H = 38;
const MODE_LABEL: Record<Mode, string> = { live: "Live table", championship: "Championship", ghost: "Ghost replay" };
const MODE_HELP: Record<Mode, string> = {
  live: "Eight karts on the newest policy, straight from training.",
  championship: "Saved policies head to head on held-out tracks.",
  ghost: "Replays the record lap for a track.",
};

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

function compact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return `${Math.round(n)}`;
}

interface Row {
  root: HTMLButtonElement;
  place: HTMLElement;
  gap: HTMLElement;
  odds: HTMLElement;
  trend: HTMLElement;
  points: HTMLElement;
  bar: HTMLElement;
  lastProb: number;
  lastProbAt: number;
}

export class CasinoHud {
  private rows: Row[] = [];
  private tags: HTMLElement[] = [];
  private track: TrackMsg | null = null;
  private tower = el("section", "tower");
  private towerList = el("div", "tower-rows");
  private towerNote = el("p", "tower-note");
  private card = el("section", "card");
  private status = el("section", "status");
  private training = el("section", "training");
  private controls = el("section", "controls");
  private alert = el("div", "alert");
  private results = el("section", "results");
  private roulette = el("div", "roulette");
  private tagLayer = el("div", "tags");
  private modeButtons = new Map<Mode, HTMLButtonElement>();
  private lookButtons = new Map<string, HTMLButtonElement>();
  private camButtons = new Map<string, HTMLButtonElement>();
  private miniDots: SVGCircleElement[] = [];
  private miniGhost: SVGCircleElement | null = null;
  private focusSlot: number | null = null;
  private spinning = false;
  private spinTimer = 0;
  private alertTimer = 0;
  private statusLap = el("strong", "status-lap");
  private statusClock = el("span", "status-clock");
  private statusNote = el("span", "status-note");
  private trainCells: Record<string, HTMLElement> = {};
  private recordValue = el("strong", "card-record-time");
  private recordHolder = el("span", "card-record-holder");

  constructor(private root: HTMLElement, private actions: HudActions) {
    // Top bar: wordmark and the three tables.
    const top = el("header", "topbar");
    const mark = el("div", "wordmark");
    mark.append(el("span", "wordmark-a", "Blocky"), el("span", "wordmark-b", "Racer"));
    const modes = el("nav", "modes");
    modes.setAttribute("aria-label", "Race mode");
    (Object.keys(MODE_LABEL) as Mode[]).forEach((m) => {
      const b = el("button", "mode", MODE_LABEL[m]);
      b.title = MODE_HELP[m];
      b.addEventListener("click", () => actions.setMode(m));
      this.modeButtons.set(m, b);
      modes.append(b);
    });
    top.append(mark, modes);

    const th = el("div", "tower-head");
    th.append(el("span", "th-pos", "Pos"), el("span", "th-name", "Kart"), el("span", "th-gap", "Gap"), el("span", "th-odds", "Odds"), el("span", "th-pts", "Pts"));
    this.tower.append(th, this.towerList, this.towerNote);
    this.tower.setAttribute("aria-label", "Timing tower");

    // Race status and the training strip.
    this.status.append(this.statusLap, this.statusClock, this.statusNote);
    for (const [key, label] of [["sps", "Training steps per second"], ["steps", "Steps trained"], ["gpu", "GPU load"]]) {
      const cell = el("div", "train-cell");
      const value = el("strong", "", "0");
      cell.append(value, el("span", "", label));
      this.trainCells[key] = value;
      this.training.append(cell);
    }

    // Controls.
    const spin = el("button", "spin", "Spin a new seed");
    spin.title = "Seed Roulette (S)";
    spin.addEventListener("click", () => this.requestSpin());
    const seg = (label: string, opts: [string, string][], store: Map<string, HTMLButtonElement>, fn: (v: string) => void) => {
      const g = el("div", "seg");
      g.setAttribute("role", "group");
      g.setAttribute("aria-label", label);
      for (const [value, text] of opts) {
        const b = el("button", "", text);
        b.addEventListener("click", () => fn(value));
        store.set(value, b);
        g.append(b);
      }
      return g;
    };
    const look = seg("View", [["voxel", "Broadcast"], ["holo", "Tactical"]], this.lookButtons, (v) => actions.setLook(v as "voxel" | "holo"));
    const cam = seg("Camera", [["follow", "Follow"], ["circuit", "Circuit"]], this.camButtons, (v) => actions.setCamera(v as "follow" | "circuit"));
    const pit = el("button", "pit", "Pit wall");
    pit.title = "Training telemetry (P)";
    pit.addEventListener("click", () => actions.togglePitWall());
    this.controls.append(spin, look, cam, pit);

    this.alert.setAttribute("role", "status");
    this.results.hidden = true;
    this.roulette.hidden = true;
    root.append(this.tagLayer, top, this.tower, this.card, this.status, this.training, this.controls, this.alert, this.results, this.roulette);
    this.setLook("voxel");
    this.setCamera("follow");
  }

  setLook(look: string): void {
    this.lookButtons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === look)));
    this.root.dataset.look = look;
  }

  setCamera(mode: string): void {
    this.camButtons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === mode)));
  }

  setFocus(slot: number | null): void {
    this.focusSlot = slot;
    this.rows.forEach((r, i) => r.root.setAttribute("aria-pressed", String(i === slot)));
  }

  /** Width the side panels cover, so the circuit camera can centre the track between them. */
  insets(): { left: number; right: number } {
    const narrow = window.innerWidth < 900;
    return { left: narrow ? 0 : this.tower.offsetWidth + 24, right: narrow ? 0 : this.card.offsetWidth + 24 };
  }

  requestSpin(): void {
    if (this.spinning) return;
    this.spinning = true;
    this.results.hidden = true;
    this.roulette.hidden = false;
    this.roulette.replaceChildren(el("span", "roulette-label", "Seed Roulette"));
    const reels = el("div", "reels");
    for (let i = 0; i < 7; i++) reels.append(el("span", "reel", "0"));
    this.roulette.append(reels);
    window.clearInterval(this.spinTimer);
    this.spinTimer = window.setInterval(() => {
      reels.querySelectorAll<HTMLElement>(".reel:not(.set)").forEach((r) => (r.textContent = String(Math.floor(Math.random() * 10))));
    }, 45);
    this.actions.spin();
  }

  private landRoulette(seed: number): void {
    const digits = String(seed).padStart(7, "0").split("");
    const reels = [...this.roulette.querySelectorAll<HTMLElement>(".reel")];
    reels.forEach((r, i) => window.setTimeout(() => {
      r.textContent = digits[i];
      r.classList.add("set");
    }, 120 + i * 90));
    window.setTimeout(() => {
      window.clearInterval(this.spinTimer);
      this.roulette.hidden = true;
      this.spinning = false;
    }, 120 + 7 * 90 + 900);
  }

  setTrack(msg: TrackMsg): void {
    this.track = msg;
    this.results.hidden = true;
    if (this.spinning) this.landRoulette(msg.meta.seed);
    this.modeButtons.forEach((b, m) => b.setAttribute("aria-pressed", String(m === msg.meta.mode)));

    // Timing tower rows, one per kart.
    this.towerList.replaceChildren();
    this.tagLayer.replaceChildren();
    this.rows = [];
    this.tags = [];
    this.towerList.style.height = `${msg.karts.length * ROW_H}px`;
    const samePolicy = new Set(msg.karts.map((k) => k.policy)).size === 1;
    msg.karts.forEach((k, i) => {
      const liv = msg.palette.liveries[i % msg.palette.liveries.length];
      const root = el("button", "row");
      root.title = `Follow ${k.name}`;
      root.addEventListener("click", () => this.actions.focus(this.focusSlot === i ? null : i));
      const place = el("span", "row-pos", String(i + 1));
      const chip = el("span", "chip");
      chip.style.setProperty("--body", liv.body);
      chip.style.setProperty("--stripe", liv.stripe);
      const name = el("span", "row-name");
      name.append(el("span", "row-kart", k.name), el("span", "row-policy", samePolicy ? `No. ${i + 1}` : k.policy === "live" ? "live policy" : `update ${k.update}`));
      const gap = el("span", "row-gap", "");
      const oddsWrap = el("span", "row-odds");
      const trend = el("span", "trend", "");
      trend.setAttribute("aria-hidden", "true");
      const odds = el("span", "", "");
      oddsWrap.append(trend, odds);
      const points = el("span", "row-pts", "0");
      const bar = el("span", "row-bar");
      root.append(place, chip, name, gap, oddsWrap, points, bar);
      this.towerList.append(root);
      this.rows.push({ root, place, gap, odds, trend, points, bar, lastProb: 1 / msg.karts.length, lastProbAt: 0 });

      const tag = el("span", "tag", String(i + 1));
      tag.style.setProperty("--body", liv.body);
      this.tagLayer.append(tag);
      this.tags.push(tag);
    });
    const P = msg.points;
    this.towerNote.textContent = samePolicy
      ? `All eight karts run the same policy (update ${msg.karts[0]?.update ?? 0}). Points: lap ${P.lap}, clean lap +${P.clean}, shortcut +${P.shortcut}, drift boost +${P.drift}, boost pad +${P.boost}, coin +${P.coin}, wall hit ${P.wall}.`
      : `Points: lap ${P.lap}, clean lap +${P.clean}, shortcut +${P.shortcut}, drift boost +${P.drift}, boost pad +${P.boost}, coin +${P.coin}, wall hit ${P.wall}.`;
    this.buildCard(msg);
    this.setFocus(null);
    this.actions.focus(null);
  }

  private buildCard(msg: TrackMsg): void {
    const m = msg.meta;
    this.card.replaceChildren();
    this.card.setAttribute("aria-label", "Track handicap");
    const head = el("div", "card-head");
    const top = el("div", "card-top");
    const kicker = el("span", "card-kicker", m.pool === "championship" ? "Championship track" : "Training track");
    kicker.title = m.pool === "championship" ? "Seeds 1,000,000 to 1,000,999 are never trained on." : "Seeds 0 to 999,999 are the training pool.";
    const stars = el("div", "stars");
    stars.setAttribute("role", "img");
    stars.setAttribute("aria-label", `Difficulty ${m.difficulty} of 5`);
    for (let i = 1; i <= 5; i++) stars.append(el("span", i <= m.difficulty ? "star on" : "star"));
    top.append(kicker, stars);
    head.append(top, el("strong", "", `Seed ${m.seed.toLocaleString("en-US")}`));

    // Minimap: the centreline, with a dot per kart.
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    const xs = msg.centerline.map((p) => p[0]), ys = msg.centerline.map((p) => p[1]);
    const x0 = Math.min(...xs) - 4, x1 = Math.max(...xs) + 4, y0 = Math.min(...ys) - 4, y1 = Math.max(...ys) + 4;
    // Track y grows "north"; flip it so the minimap matches the view from above.
    svg.setAttribute("viewBox", `${x0} ${-y1} ${x1 - x0} ${y1 - y0}`);
    svg.setAttribute("class", "minimap");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Track map");
    const d = msg.centerline.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)} ${(-p[1]).toFixed(2)}`).join("") + "Z";
    for (const cls of ["mini-edge", "mini-road"]) {
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("class", cls);
      svg.append(path);
    }
    for (const sc of msg.shortcuts) {
      const line = document.createElementNS(NS, "line");
      line.setAttribute("x1", String(sc[0])); line.setAttribute("y1", String(-sc[1]));
      line.setAttribute("x2", String(sc[2])); line.setAttribute("y2", String(-sc[3]));
      line.setAttribute("class", "mini-shortcut");
      svg.append(line);
    }
    const start = document.createElementNS(NS, "circle");
    start.setAttribute("cx", String(msg.centerline[0][0])); start.setAttribute("cy", String(-msg.centerline[0][1]));
    start.setAttribute("r", "1.6"); start.setAttribute("class", "mini-start");
    svg.append(start);
    this.miniGhost = document.createElementNS(NS, "circle");
    this.miniGhost.setAttribute("r", "2"); this.miniGhost.setAttribute("class", "mini-ghost");
    svg.append(this.miniGhost);
    this.miniDots = msg.karts.map((_, i) => {
      const c = document.createElementNS(NS, "circle");
      c.setAttribute("r", "2.2");
      c.setAttribute("class", "mini-kart");
      c.style.fill = msg.palette.liveries[i % msg.palette.liveries.length].body;
      svg.append(c);
      return c;
    });

    const stats = el("dl", "card-stats");
    const stat = (label: string, value: string) => {
      const w = el("div");
      w.append(el("dt", "", label), el("dd", "", value));
      stats.append(w);
    };
    stat("Lap length", `${Math.round(m.length)} tiles`);
    stat("Hairpins", String(m.hairpins));
    stat("Shortcuts", String(m.shortcuts));
    stat("Coins", String(m.coins));
    stat("Boost pads", String(m.boosts));
    stat("Layout", m.family === "chain" ? "Flowing" : "Folded");

    const rec = el("div", "card-record");
    rec.append(el("span", "card-kicker", "Track record"), this.recordValue, this.recordHolder);
    this.setRecord(m.record_ms, m.record_kart);
    this.card.append(head, svg, stats, rec);
  }

  private setRecord(ms: number, holder: string): void {
    this.recordValue.textContent = ms > 0 ? lapClock(ms) : "No lap set yet";
    this.recordHolder.textContent = ms > 0 && holder ? holder : "";
  }

  showRecord(msg: RecordMsg): void {
    this.setRecord(msg.lap_ms, msg.name);
    this.alert.replaceChildren(el("span", "alert-kicker", "New track record"), el("strong", "", lapClock(msg.lap_ms)), el("span", "alert-who", msg.name));
    this.alert.classList.remove("show");
    void this.alert.offsetWidth;
    this.alert.classList.add("show");
    window.clearTimeout(this.alertTimer);
    this.alertTimer = window.setTimeout(() => this.alert.classList.remove("show"), 4200);
  }

  showResults(msg: ResultsMsg): void {
    this.results.replaceChildren();
    this.results.append(el("h2", "", `Race result, seed ${msg.seed.toLocaleString("en-US")}`));
    const table = el("table");
    const head = el("tr");
    const rated = msg.result.some((r) => msg.ratings[r.policy] !== undefined) && new Set(msg.result.map((r) => r.policy)).size > 1;
    for (const h of ["Pos", "Kart", ...(rated ? ["Policy"] : []), "Race time", "Best lap", "Points", ...(rated ? ["Rating"] : [])]) head.append(el("th", "", h));
    table.append(head);
    for (const r of msg.result) {
      const tr = el("tr");
      const rating = msg.ratings[r.policy];
      const cells = [String(r.place), r.name, ...(rated ? [r.policy] : []), r.finish_ms ? lapClock(r.finish_ms) : "Did not finish", lapClock(r.best_ms), String(r.points), ...(rated ? [rating ? String(rating) : ""] : [])];
      for (const v of cells) tr.append(el("td", "", v));
      table.append(tr);
    }
    this.results.append(table);
    this.results.hidden = false;
  }

  update(frame: Frame, karts: KartState[], tagPos: ({ x: number; y: number } | null)[], ghost: { x: number; y: number } | null): void {
    const now = performance.now();
    const leader = karts.reduce<KartState | null>((a, k) => (a === null || k.place < a.place ? k : a), null);
    const pace = Math.max(6, karts.reduce((s, k) => s + k.speed, 0) / Math.max(1, karts.length));
    karts.forEach((k, i) => {
      const r = this.rows[i];
      if (!r) return;
      r.root.style.transform = `translateY(${k.place * ROW_H}px)`;
      r.root.classList.toggle("lead", k.place === 0);
      r.place.textContent = String(k.place + 1);
      if (k.flags & FLAG.finished) r.gap.textContent = "Finished";
      else if (!leader || k === leader) r.gap.textContent = frame.state === STATE.grid ? "On grid" : "Leader";
      else r.gap.textContent = `+${((leader.progress - k.progress) / pace).toFixed(1)}`;
      // Once the race is decided there is no price left to quote.
      r.odds.textContent = k.winProb >= 0.995 ? "Won" : k.winProb <= 0.005 ? "Off" : moneyline(k.winProb);
      r.points.textContent = String(k.points);
      r.bar.style.transform = `scaleX(${Math.min(1, Math.max(0.01, k.winProb)).toFixed(3)})`;
      if (now - r.lastProbAt > 1500) {
        const d = k.winProb - r.lastProb;
        r.trend.textContent = d > 0.02 ? "▲" : d < -0.02 ? "▼" : "";
        r.trend.className = d > 0.02 ? "trend up" : d < -0.02 ? "trend down" : "trend";
        r.lastProb = k.winProb;
        r.lastProbAt = now;
      }
      const tag = this.tags[i], p = tagPos[i];
      if (tag && p) {
        tag.textContent = String(k.place + 1);
        tag.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px) translate(-50%, -100%) translateY(-6px)`;
      }
      const dot = this.miniDots[i];
      if (dot) {
        dot.setAttribute("cx", k.x.toFixed(2));
        dot.setAttribute("cy", (-k.y).toFixed(2));
      }
    });
    this.tagLayer.hidden = karts.length === 0;
    this.tower.classList.toggle("empty", karts.length === 0);
    if (this.miniGhost) {
      this.miniGhost.style.display = ghost ? "" : "none";
      if (ghost) {
        this.miniGhost.setAttribute("cx", ghost.x.toFixed(2));
        this.miniGhost.setAttribute("cy", (-ghost.y).toFixed(2));
      }
    }

    // Race status.
    const lap = leader ? Math.min(frame.raceLaps, leader.lap + 1) : 0;
    if (frame.state === STATE.replay) {
      this.statusLap.textContent = "Ghost replay";
      this.statusClock.textContent = lapClock(frame.recordMs);
      this.statusNote.textContent = "The record lap for this track";
    } else {
      this.statusLap.textContent = `Lap ${lap} of ${frame.raceLaps}`;
      this.statusClock.textContent = lapClock(frame.raceMs);
      this.statusNote.textContent = frame.state === STATE.grid ? "On the grid" : frame.state === STATE.finished ? "Chequered flag" : leader && leader.flags & FLAG.drift ? "Leader drifting" : "Racing";
    }
    if (frame.recordMs > 0 && this.track && this.recordValue.textContent === "No lap set yet") this.setRecord(frame.recordMs, "");

    // Training strip.
    const live = frame.sps > 0;
    this.training.classList.toggle("idle", !live);
    this.trainCells.sps.textContent = live ? Math.round(frame.sps).toLocaleString("en-US") : "Trainer idle";
    this.trainCells.steps.textContent = compact(frame.totalStepsM * 1e6);
    this.trainCells.gpu.textContent = `${Math.round(frame.gpuUtil)}%`;
  }

  setConnection(ok: boolean): void {
    this.root.classList.toggle("offline", !ok);
    if (!ok) {
      this.statusLap.textContent = "Race server offline";
      this.statusClock.textContent = "";
      this.statusNote.textContent = "Start it with: uv run python -m engine.server";
    }
  }
}
