// The Pit Wall: training telemetry from the Parquet/DuckDB store (GET /api/pitwall).
// One measure per chart (small multiples, never two y-scales), each a single 2px line with
// a crosshair readout; a table view carries the same numbers.

interface PitData {
  run: string | null;
  updates: Record<string, (number | null)[]>;
  pareto: { block: number; lap_s: number; walls_per_lap: number; laps: number }[];
  runs: { run: string; updates: number; steps: number }[];
}

const NS = "http://www.w3.org/2000/svg";
const LINE = "#C98F1C"; // passes the dark-surface lightness band (validated against #12151C)
const W = 400, H = 118, PAD = { l: 44, r: 12, t: 8, b: 20 };

const CHARTS: { key: string; title: string; unit: string; digits: number; note: string }[] = [
  { key: "lap_time_s", title: "Mean lap time", unit: "s", digits: 2, note: "Lower is faster. Averaged over every lap finished in the update." },
  { key: "lap_speed", title: "Mean lap speed", unit: "tiles/s", digits: 2, note: "Lap length divided by lap time, so tracks of different length compare." },
  { key: "ep_clean_laps", title: "Clean laps per episode", unit: "", digits: 2, note: "Laps finished without touching a wall." },
  { key: "ep_walls", title: "Wall hits per episode", unit: "", digits: 1, note: "Counted over episodes that ended in the update." },
  { key: "sps", title: "Training throughput", unit: "steps/s", digits: 0, note: "Physics steps per second, rollout and PPO update together." },
  { key: "entropy", title: "Policy entropy", unit: "nats", digits: 3, note: "Falls as the policy commits; ln 9 = 2.197 is uniform." },
  { key: "approx_kl", title: "Policy change per update", unit: "KL", digits: 4, note: "Approximate KL divergence between old and new policy." },
  { key: "explained_variance", title: "Critic explained variance", unit: "", digits: 2, note: "1.0 means the value estimate predicts returns exactly." },
];

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

function fmt(v: number, digits: number): string {
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function niceTicks(lo: number, hi: number, n = 3): number[] {
  if (hi <= lo) return [lo];
  const raw = (hi - lo) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}

function tickLabel(v: number): string {
  const a = Math.abs(v);
  if (a < 1e-9) return "0";
  if (a >= 10000) return `${Math.round(v / 1000)}K`;
  if (a >= 100 || Number.isInteger(v)) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return String(parseFloat(v.toPrecision(3)));
}

export class PitWallDrawer {
  private root = document.createElement("aside");
  private body = document.createElement("div");
  private title = document.createElement("p");
  private timer = 0;
  private open = false;
  private showTable = false;
  private data: PitData | null = null;

  constructor(parent: HTMLElement) {
    this.root.className = "pitwall";
    this.root.setAttribute("aria-label", "Pit wall: training telemetry");
    this.root.inert = true;
    const head = document.createElement("header");
    const h = document.createElement("h2");
    h.textContent = "Pit wall";
    this.title.className = "pit-run";
    const tableBtn = document.createElement("button");
    tableBtn.textContent = "Table";
    tableBtn.setAttribute("aria-pressed", "false");
    tableBtn.addEventListener("click", () => {
      this.showTable = !this.showTable;
      tableBtn.setAttribute("aria-pressed", String(this.showTable));
      this.render();
    });
    const close = document.createElement("button");
    close.textContent = "Close";
    close.addEventListener("click", () => this.toggle(false));
    const text = document.createElement("div");
    text.append(h, this.title);
    head.append(text, tableBtn, close);
    this.body.className = "pit-body";
    this.root.append(head, this.body);
    parent.append(this.root);
  }

  get isOpen(): boolean {
    return this.open;
  }

  toggle(force?: boolean): void {
    this.open = force ?? !this.open;
    this.root.classList.toggle("open", this.open);
    this.root.inert = !this.open;
    window.clearInterval(this.timer);
    if (this.open) {
      void this.refresh();
      this.timer = window.setInterval(() => void this.refresh(), 5000);
    }
  }

  private async refresh(): Promise<void> {
    try {
      const r = await fetch("/api/pitwall");
      if (!r.ok) throw new Error(String(r.status));
      this.data = (await r.json()) as PitData;
      this.render();
    } catch {
      this.title.textContent = "Telemetry is not reachable.";
    }
  }

  private render(): void {
    const d = this.data;
    if (!d) return;
    const scroll = this.body.scrollTop;
    this.body.replaceChildren();
    if (!d.run || !d.updates.update?.length) {
      this.title.textContent = "No training run recorded yet.";
      const p = document.createElement("p");
      p.className = "pit-empty";
      p.textContent = "Start one with: uv run python -m engine.ppo_trainer";
      this.body.append(p);
      return;
    }
    const steps = d.updates.total_steps ?? [];
    const lastSteps = steps[steps.length - 1] ?? 0;
    this.title.textContent = `Run ${d.run}: ${d.updates.update[d.updates.update.length - 1]} updates, ${(Number(lastSteps) / 1e6).toFixed(1)}M steps`;
    if (this.showTable) {
      this.body.append(this.table(d));
      return;
    }
    for (const c of CHARTS) {
      const ys = d.updates[c.key];
      if (ys && ys.some((v) => v !== null)) this.body.append(this.lineChart(c, d.updates.update as number[], ys));
    }
    if (d.pareto.length >= 2) this.body.append(this.scatter(d));
    this.body.scrollTop = scroll;
  }

  private lineChart(c: (typeof CHARTS)[number], xs: number[], ys: (number | null)[]): HTMLElement {
    const fig = document.createElement("figure");
    fig.className = "chart";
    const cap = document.createElement("figcaption");
    const name = document.createElement("span");
    name.textContent = c.title;
    const pts: [number, number][] = [];
    ys.forEach((v, i) => { if (v !== null && Number.isFinite(v)) pts.push([xs[i], v]); });
    const last = pts[pts.length - 1];
    const now = document.createElement("strong");
    now.textContent = `${fmt(last[1], c.digits)}${c.unit ? ` ${c.unit}` : ""}`;
    cap.append(name, now);
    cap.title = c.note;

    const x0 = pts[0][0], x1 = Math.max(pts[pts.length - 1][0], x0 + 1);
    let lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
    if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
    const pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    const X = (v: number) => PAD.l + ((v - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
    const Y = (v: number) => H - PAD.b - ((v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);

    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${c.title} by update; latest ${now.textContent}` });
    for (const t of niceTicks(lo, hi)) {
      s.append(svg("line", { x1: PAD.l, x2: W - PAD.r, y1: Y(t), y2: Y(t), class: "grid" }));
      const label = svg("text", { x: PAD.l - 6, y: Y(t) + 3.5, class: "tick", "text-anchor": "end" });
      label.textContent = tickLabel(t);
      s.append(label);
    }
    for (const [v, anchor] of [[x0, "start"], [x1, "end"]] as [number, string][]) {
      const label = svg("text", { x: X(v), y: H - 5, class: "tick", "text-anchor": anchor });
      label.textContent = `update ${Math.round(v)}`;
      s.append(label);
    }
    s.append(svg("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join(""), class: "line", stroke: LINE }));
    s.append(svg("circle", { cx: X(last[0]), cy: Y(last[1]), r: 4, fill: LINE, class: "end" }));

    // Crosshair: snaps to the nearest update; the readout sits in the caption.
    const cross = svg("line", { y1: PAD.t, y2: H - PAD.b, class: "cross" });
    const dot = svg("circle", { r: 4, fill: LINE, class: "end" });
    cross.style.display = dot.style.display = "none";
    s.append(cross, dot);
    const restore = now.textContent;
    const at = (clientX: number) => {
      const box = s.getBoundingClientRect();
      const vx = ((clientX - box.left) / box.width) * W;
      let best = pts[0];
      for (const p of pts) if (Math.abs(X(p[0]) - vx) < Math.abs(X(best[0]) - vx)) best = p;
      cross.setAttribute("x1", String(X(best[0]))); cross.setAttribute("x2", String(X(best[0])));
      dot.setAttribute("cx", String(X(best[0]))); dot.setAttribute("cy", String(Y(best[1])));
      cross.style.display = dot.style.display = "";
      now.textContent = `${fmt(best[1], c.digits)}${c.unit ? ` ${c.unit}` : ""} at update ${best[0]}`;
    };
    s.addEventListener("pointermove", (e) => at(e.clientX));
    s.addEventListener("pointerleave", () => {
      cross.style.display = dot.style.display = "none";
      now.textContent = restore;
    });
    fig.append(cap, s);
    return fig;
  }

  /** Lap time against wall hits: each dot is a block of updates, darker = earlier. */
  private scatter(d: PitData): HTMLElement {
    const fig = document.createElement("figure");
    fig.className = "chart";
    const cap = document.createElement("figcaption");
    const name = document.createElement("span");
    name.textContent = "Speed against safety";
    const now = document.createElement("strong");
    const restore = "Best lap vs wall hits per lap";
    now.textContent = restore;
    cap.append(name, now);
    cap.title = "Each dot is a block of training updates. Down and left is better: faster laps with fewer wall hits.";
    const HH = 190;
    const pts = d.pareto;
    const xl = Math.min(...pts.map((p) => p.walls_per_lap)), xh = Math.max(...pts.map((p) => p.walls_per_lap));
    const yl = Math.min(...pts.map((p) => p.lap_s)), yh = Math.max(...pts.map((p) => p.lap_s));
    const px = (xh - xl || 1) * 0.08, py = (yh - yl || 1) * 0.1;
    const X = (v: number) => PAD.l + ((v - (xl - px)) / (xh - xl + 2 * px || 1)) * (W - PAD.l - PAD.r);
    const Y = (v: number) => HH - 30 - ((v - (yl - py)) / (yh - yl + 2 * py || 1)) * (HH - 30 - PAD.t);
    const s = svg("svg", { viewBox: `0 0 ${W} ${HH}`, role: "img", "aria-label": "Best lap time against wall hits per lap, one dot per block of updates" });
    for (const t of niceTicks(yl - py, yh + py)) {
      s.append(svg("line", { x1: PAD.l, x2: W - PAD.r, y1: Y(t), y2: Y(t), class: "grid" }));
      const label = svg("text", { x: PAD.l - 6, y: Y(t) + 3.5, class: "tick", "text-anchor": "end" });
      label.textContent = `${tickLabel(t)} s`;
      s.append(label);
    }
    for (const t of niceTicks(xl - px, xh + px, 4)) {
      const label = svg("text", { x: X(t), y: HH - 16, class: "tick", "text-anchor": "middle" });
      label.textContent = tickLabel(t);
      s.append(label);
    }
    const axis = svg("text", { x: (PAD.l + W - PAD.r) / 2, y: HH - 3, class: "tick", "text-anchor": "middle" });
    axis.textContent = "wall hits per lap";
    s.append(axis);
    const b0 = pts[0].block, b1 = pts[pts.length - 1].block;
    pts.forEach((p) => {
      // Sequential, one hue: early blocks dim, late blocks bright.
      const f = (p.block - b0) / Math.max(1, b1 - b0);
      const c = svg("circle", { cx: X(p.walls_per_lap), cy: Y(p.lap_s), r: 4.5, fill: LINE, "fill-opacity": (0.3 + 0.7 * f).toFixed(2), class: "end" });
      const hit = svg("circle", { cx: X(p.walls_per_lap), cy: Y(p.lap_s), r: 12, fill: "transparent" });
      hit.addEventListener("pointerenter", () => {
        c.setAttribute("r", "6");
        now.textContent = `${p.lap_s.toFixed(2)} s, ${p.walls_per_lap.toFixed(2)} hits per lap (block ${p.block}, ${p.laps.toLocaleString("en-US")} laps)`;
      });
      hit.addEventListener("pointerleave", () => {
        c.setAttribute("r", "4.5");
        now.textContent = restore;
      });
      s.append(c, hit);
    });
    const key = document.createElement("p");
    key.className = "chart-key";
    key.textContent = "Dim dots are early training, bright dots are recent.";
    fig.append(cap, s, key);
    return fig;
  }

  private table(d: PitData): HTMLElement {
    const wrap = document.createElement("div");
    wrap.className = "pit-table";
    const t = document.createElement("table");
    const cols = ["update", ...CHARTS.map((c) => c.key).filter((k) => d.updates[k])];
    const head = document.createElement("tr");
    for (const c of cols) {
      const th = document.createElement("th");
      th.textContent = c === "update" ? "Update" : CHARTS.find((x) => x.key === c)!.title;
      head.append(th);
    }
    t.append(head);
    const n = d.updates.update.length;
    const stride = Math.max(1, Math.floor(n / 40));
    for (let i = n - 1; i >= 0; i -= stride) {
      const tr = document.createElement("tr");
      for (const c of cols) {
        const td = document.createElement("td");
        const v = d.updates[c][i];
        const spec = CHARTS.find((x) => x.key === c);
        td.textContent = v === null || v === undefined ? "" : spec ? fmt(v, spec.digits) : String(v);
        tr.append(td);
      }
      t.append(tr);
    }
    wrap.append(t);
    return wrap;
  }
}
