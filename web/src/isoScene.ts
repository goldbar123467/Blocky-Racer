// The race world in Three.js: one track, eight karts, two looks.
//   voxel  the broadcast view (lit island, static sun shadows)
//   holo   the tactical view (emissive projection with bloom)
// Orthographic camera at 30 degrees, like the reference renders in art/renders/.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { TrackData } from "./geo";
import { HoloWorld, buildHoloWorld } from "./holoWorld";
import { FLAG, TrackMsg } from "./protocol";
import { VoxelWorld, buildVoxelWorld } from "./voxelWorld";

export type Look = "voxel" | "holo";
export type CameraMode = "follow" | "circuit";

export interface KartPose {
  x: number;
  y: number;
  heading: number;
  speed: number;
  flags: number;
}

const KART_SCALE = 1.25;
const PITCH = (30 * Math.PI) / 180;
const YAW = (45 * Math.PI) / 180;
const BACK = new THREE.Vector3(-Math.cos(PITCH) * Math.cos(YAW), Math.sin(PITCH), Math.cos(PITCH) * Math.sin(YAW));
const FOLLOW_HEIGHT = 27;
const TRAIL_POINTS = 26;

class KartVis {
  readonly root = new THREE.Group();
  readonly voxel: THREE.Object3D;
  readonly holo: THREE.Object3D;
  readonly shadow: THREE.Mesh;
  readonly ring: THREE.Mesh;
  readonly trail: THREE.Mesh;
  private trailPts: THREE.Vector3[] = [];
  private lastHeading = 0;
  private slide = 0;
  private glowMats: THREE.Material[] = [];
  private glowBase: THREE.Color[] = [];

  constructor(model: THREE.Object3D, body: string, stripe: string, glowBody: string, glowStripe: string, kart: Record<string, string>, ghost = false) {
    const lit: Record<string, THREE.Material> = {
      body: new THREE.MeshStandardMaterial({ color: body, roughness: 0.45, metalness: 0.1, flatShading: true }),
      stripe: new THREE.MeshStandardMaterial({ color: stripe, roughness: 0.5, flatShading: true }),
      tire: new THREE.MeshStandardMaterial({ color: kart.tire, roughness: 0.9, flatShading: true }),
      hub: new THREE.MeshStandardMaterial({ color: kart.hub, roughness: 0.5, flatShading: true }),
      dark: new THREE.MeshStandardMaterial({ color: kart.dark, roughness: 0.7, flatShading: true }),
      suit: new THREE.MeshStandardMaterial({ color: kart.suit, roughness: 0.8, flatShading: true }),
      visor: new THREE.MeshStandardMaterial({ color: kart.visor, roughness: 0.2, flatShading: true }),
      glow: new THREE.MeshBasicMaterial({ color: new THREE.Color(stripe).multiplyScalar(1.4) }),
    };
    const dim = new THREE.Color(glowBody).multiplyScalar(0.16);
    const self: Record<string, THREE.Material> = {
      body: new THREE.MeshBasicMaterial({ color: new THREE.Color(glowBody).multiplyScalar(0.95) }),
      stripe: new THREE.MeshBasicMaterial({ color: new THREE.Color(glowStripe).multiplyScalar(0.9) }),
      tire: new THREE.MeshBasicMaterial({ color: dim }),
      hub: new THREE.MeshBasicMaterial({ color: new THREE.Color(glowBody).multiplyScalar(0.7) }),
      dark: new THREE.MeshBasicMaterial({ color: dim }),
      suit: new THREE.MeshBasicMaterial({ color: new THREE.Color(glowStripe).multiplyScalar(0.6) }),
      visor: new THREE.MeshBasicMaterial({ color: 0x05080d }),
      glow: new THREE.MeshBasicMaterial({ color: new THREE.Color(glowStripe).multiplyScalar(1.2) }),
    };
    if (ghost) {
      for (const set of [lit, self]) {
        for (const m of Object.values(set)) {
          m.transparent = true;
          m.opacity = 0.38;
          m.depthWrite = false;
        }
      }
    }
    const dress = (set: Record<string, THREE.Material>, shadows: boolean) => {
      const o = model.clone(true);
      o.traverse((c) => {
        const mesh = c as THREE.Mesh;
        if (!mesh.isMesh) return;
        mesh.material = set[mesh.name] ?? set[(mesh.material as THREE.Material).name] ?? set.dark;
        mesh.receiveShadow = shadows && !ghost;
      });
      o.scale.setScalar(KART_SCALE);
      return o;
    };
    this.voxel = dress(lit, true);
    this.holo = dress(self, false);
    this.glowMats = [lit.glow, self.glow];
    this.glowBase = this.glowMats.map((m) => (m as THREE.MeshBasicMaterial).color.clone());
    this.root.add(this.voxel, this.holo);

    // Voxel: a soft contact shadow (the sun's shadow map is static).
    const sh = new THREE.Mesh(
      new THREE.PlaneGeometry(1.05 * KART_SCALE, 0.7 * KART_SCALE),
      new THREE.MeshBasicMaterial({ color: 0x10131c, transparent: true, opacity: ghost ? 0 : 0.34, depthWrite: false }),
    );
    sh.rotation.x = -Math.PI / 2;
    sh.rotation.z = Math.PI / 2;
    sh.position.set(-0.12, 0.02, -0.05);
    this.shadow = sh;
    this.root.add(sh);

    // Hologram: a ground ring in the livery colour, and a fading trail.
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.62 * KART_SCALE, 0.7 * KART_SCALE, 40),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(glowBody).multiplyScalar(0.9), transparent: ghost, opacity: ghost ? 0.4 : 1, side: THREE.DoubleSide }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.05;
    this.ring = ring;
    this.root.add(ring);

    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(TRAIL_POINTS * 2 * 3), 3));
    const tc = new Float32Array(TRAIL_POINTS * 2 * 3);
    const base = new THREE.Color(glowBody);
    for (let i = 0; i < TRAIL_POINTS; i++) {
      const f = Math.pow(1 - i / (TRAIL_POINTS - 1), 1.6) * (ghost ? 0.2 : 0.5);
      for (let j = 0; j < 2; j++) tc.set([base.r * f, base.g * f, base.b * f], (i * 2 + j) * 3);
    }
    tg.setAttribute("color", new THREE.Float32BufferAttribute(tc, 3));
    const idx: number[] = [];
    for (let i = 0; i < TRAIL_POINTS - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
    tg.setIndex(idx);
    this.trail = new THREE.Mesh(tg, new THREE.MeshBasicMaterial({ vertexColors: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, transparent: true }));
    this.trail.frustumCulled = false;
  }

  setLook(look: Look): void {
    this.voxel.visible = this.shadow.visible = look === "voxel";
    this.holo.visible = this.ring.visible = this.trail.visible = look === "holo";
  }

  resetTrail(): void {
    this.trailPts = [];
  }

  place(p: KartPose, z: number, dt: number): void {
    this.root.position.set(p.x, z, -p.y);
    // A drifting kart points into the corner more than it travels: show the slide.
    let dh = p.heading - this.lastHeading;
    dh = Math.atan2(Math.sin(dh), Math.cos(dh));
    this.lastHeading = p.heading;
    const want = p.flags & FLAG.drift && dt > 0 ? THREE.MathUtils.clamp((dh / dt) * 0.16, -0.5, 0.5) : 0;
    this.slide += (want - this.slide) * Math.min(1, dt * 8);
    this.root.rotation.y = p.heading + Math.PI / 2 + this.slide;
    const hot = p.flags & (FLAG.boost | FLAG.drift) ? 1 : 0;
    this.glowMats.forEach((m, i) => (m as THREE.MeshBasicMaterial).color.copy(this.glowBase[i]).multiplyScalar(hot ? 1.6 : 0.45));

    const here = new THREE.Vector3(p.x, z + 0.08, -p.y);
    const last = this.trailPts[0];
    if (!last || last.distanceToSquared(here) > 0.09) {
      if (last && last.distanceToSquared(here) > 25) this.trailPts = [];
      this.trailPts.unshift(here);
      if (this.trailPts.length > TRAIL_POINTS) this.trailPts.pop();
    }
    if (!this.trail.visible) return;
    const pos = this.trail.geometry.getAttribute("position") as THREE.BufferAttribute;
    const n = this.trailPts.length;
    for (let i = 0; i < TRAIL_POINTS; i++) {
      const a = this.trailPts[Math.min(i, n - 1)], b = this.trailPts[Math.min(i + 1, n - 1)];
      let tx = a.x - b.x, tz = a.z - b.z;
      const len = Math.hypot(tx, tz) || 1;
      tx /= len;
      tz /= len;
      const w = 0.13 * (i < n ? 1 : 0);
      pos.setXYZ(2 * i, a.x - tz * w, a.y, a.z + tx * w);
      pos.setXYZ(2 * i + 1, a.x + tz * w, a.y, a.z - tx * w);
    }
    pos.needsUpdate = true;
  }
}

export class IsoScene {
  readonly renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 1200);
  private composer: EffectComposer;
  private bloom: UnrealBloomPass;
  private sun = new THREE.DirectionalLight(0xffffff, 3);
  private hemi = new THREE.HemisphereLight(0xffffff, 0x444444, 1.5);
  private skyTex: THREE.Texture;
  private track: TrackData | null = null;
  private voxel: VoxelWorld | null = null;
  private holo: HoloWorld | null = null;
  private model: THREE.Object3D | null = null;
  private karts: KartVis[] = [];
  private ghost: KartVis | null = null;
  private kartLayer = new THREE.Group();
  private look: Look = "voxel";
  private cameraMode: CameraMode = "follow";
  private focus = new THREE.Vector3();
  private target = new THREE.Vector3();
  private viewHeight = FOLLOW_HEIGHT;
  private wantHeight = FOLLOW_HEIGHT;
  private zoom = Number(new URLSearchParams(location.search).get("zoom")) || 1;
  private clock = 0;
  private dummy = new THREE.Object3D();
  private snap = true;

  /** The graphics adapter the browser gave us, as it names itself. */
  gpuName = "";

  constructor(private canvas: HTMLCanvasElement) {
    // ?gpu=low asks the browser for the integrated GPU, which leaves the training GPU alone.
    // Browsers on Windows mostly ignore this; the per-app setting in Windows does work.
    const low = new URLSearchParams(location.search).get("gpu") === "low";
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: low ? "low-power" : "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    const gl = this.renderer.getContext();
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    this.gpuName = String(info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
    this.renderer.shadowMap.enabled = new URLSearchParams(location.search).get("shadows") !== "0";
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;

    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const rt = new THREE.WebGLRenderTarget(size.x, size.y, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(this.renderer, rt);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(size.x, size.y), 0.42, 0.3, 0.9);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun, this.sun.target, this.hemi, this.kartLayer);

    // Golden-hour sky behind the island.
    const c = document.createElement("canvas");
    c.width = 4;
    c.height = 256;
    const ctx = c.getContext("2d")!;
    const grad = ctx.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, "#7FB4E6");
    grad.addColorStop(0.55, "#BCD9F2");
    grad.addColorStop(1, "#F1DDBB");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 4, 256);
    this.skyTex = new THREE.CanvasTexture(c);
    this.skyTex.colorSpace = THREE.SRGBColorSpace;

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.zoom = THREE.MathUtils.clamp(this.zoom * Math.exp(e.deltaY * 0.0012), 0.45, 2.2);
    }, { passive: false });
    window.addEventListener("resize", () => this.resize());
    this.resize();
  }

  async load(): Promise<void> {
    const gltf = await new GLTFLoader().loadAsync("/models/kart.glb");
    this.model = gltf.scene;
  }

  setTrack(msg: TrackMsg): void {
    this.voxel?.dispose();
    this.holo?.dispose();
    if (this.voxel) this.scene.remove(this.voxel.group);
    if (this.holo) this.scene.remove(this.holo.group);
    const T = (this.track = new TrackData(msg));
    this.voxel = buildVoxelWorld(T);
    this.holo = buildHoloWorld(T);
    this.scene.add(this.voxel.group, this.holo.group);

    // Sun: low and warm, from the right of the camera so shadows fall toward the viewer's left.
    const S = msg.palette.styles.voxel;
    const elev = (S.sun[2] * Math.PI) / 180;
    const horiz = new THREE.Vector3(1.5, 0, 0.5).normalize();
    const dir = new THREE.Vector3(horiz.x * Math.cos(elev), Math.sin(elev), horiz.z * Math.cos(elev));
    const centre = new THREE.Vector3(T.G / 2, 0, -T.G / 2);
    this.sun.color.set(S.sun[0]);
    this.sun.intensity = 4.6;
    this.sun.position.copy(centre).addScaledVector(dir, 180);
    this.sun.target.position.copy(centre);
    const cam = this.sun.shadow.camera;
    const r = T.G * 0.78;
    cam.left = -r; cam.right = r; cam.top = r; cam.bottom = -r; cam.near = 20; cam.far = 400;
    cam.updateProjectionMatrix();
    // Sky fill: the palette's blue, lifted toward white so shade goes cool without going dark.
    this.hemi.color.set(S.fill[0]).lerp(new THREE.Color(1, 1, 1), 0.4);
    this.hemi.groundColor.set("#A89674");
    this.hemi.intensity = 2.2;
    this.renderer.shadowMap.needsUpdate = true;

    // Karts.
    this.kartLayer.clear();
    for (const k of this.karts) this.scene.remove(k.trail);
    if (this.ghost) this.scene.remove(this.ghost.trail);
    this.karts = [];
    if (this.model) {
      const P = msg.palette;
      msg.karts.forEach((_, i) => {
        const a = P.liveries[i % P.liveries.length], b = P.liveries_glow[i % P.liveries_glow.length];
        const k = new KartVis(this.model!, a.body, a.stripe, b.body, b.stripe, P.kart);
        this.karts.push(k);
        this.kartLayer.add(k.root);
        this.scene.add(k.trail);
      });
      this.ghost = new KartVis(this.model, "#FFFFFF", "#DDE6F2", "#FFFFFF", "#FFFFFF", P.kart, true);
      this.ghost.root.visible = false;
      this.kartLayer.add(this.ghost.root);
      this.scene.add(this.ghost.trail);
    }
    this.snap = true;
    this.applyLook();
  }

  setLook(look: Look): void {
    this.look = look;
    this.applyLook();
  }

  setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
  }

  private applyLook(): void {
    const voxel = this.look === "voxel";
    if (this.voxel) this.voxel.group.visible = voxel;
    if (this.holo) this.holo.group.visible = !voxel;
    this.sun.visible = this.hemi.visible = voxel;
    this.scene.background = voxel ? this.skyTex : new THREE.Color(this.track?.msg.palette.styles.holo.table ?? "#020409");
    this.renderer.toneMapping = voxel ? THREE.NeutralToneMapping : THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;
    for (const k of this.karts) k.setLook(this.look);
    this.ghost?.setLook(this.look);
  }

  private resize(): void {
    const w = this.canvas.clientWidth || window.innerWidth, h = this.canvas.clientHeight || window.innerHeight;
    this.renderer.setSize(w, h, false);
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.composer.setSize(w, h);
    this.bloom.resolution.set(size.x, size.y);
    this.holo?.lineMaterial.resolution.set(size.x, size.y);
  }

  /** Screen position (CSS pixels) of a kart, for HUD tags. */
  project(slot: number): { x: number; y: number } | null {
    const k = this.karts[slot];
    if (!k) return null;
    const v = k.root.position.clone();
    v.y += 0.85;
    v.project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.canvas.clientWidth, y: (-v.y * 0.5 + 0.5) * this.canvas.clientHeight };
  }

  /**
   * poses: one per kart slot. focusSlot: the kart the follow camera tracks.
   * insets: HUD panels covering the left/right of the canvas, in CSS pixels.
   */
  update(dt: number, poses: KartPose[], ghost: KartPose | null, focusSlot: number, insets = { left: 0, right: 0 }): void {
    const T = this.track;
    if (!T) return;
    this.clock += dt;
    poses.forEach((p, i) => {
      const k = this.karts[i];
      if (!k) return;
      k.root.visible = true;
      k.place(p, T.heightAt(p.x, p.y), dt);
    });
    for (let i = poses.length; i < this.karts.length; i++) this.karts[i].root.visible = false;
    if (this.ghost) {
      this.ghost.root.visible = ghost !== null;
      this.ghost.trail.visible = ghost !== null && this.look === "holo";
      if (ghost) this.ghost.place(ghost, T.heightAt(ghost.x, ghost.y), dt);
    }

    // Coins turn.
    for (const world of [this.voxel, this.holo]) {
      if (!world || !world.group.visible) continue;
      world.coinBase.forEach((c, i) => {
        this.dummy.position.set(c.x, c.z + (world === this.holo ? 0.06 * Math.sin(this.clock * 3 + i) : 0), -c.y);
        this.dummy.rotation.set(0, world === this.holo ? this.clock * 1.6 + i : c.ang + Math.sin(this.clock * 1.4 + i) * 0.5, 0);
        this.dummy.updateMatrix();
        world.coins.setMatrixAt(i, this.dummy.matrix);
      });
      world.coins.instanceMatrix.needsUpdate = true;
    }

    // Camera.
    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
    const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), BACK).normalize();
    const up = new THREE.Vector3().crossVectors(BACK, right).normalize();
    const lead = poses[focusSlot] ?? ghost ?? poses[0];
    if (this.cameraMode === "follow" && lead) {
      const ahead = 2.5 + lead.speed * 0.22;
      this.focus.set(lead.x + Math.cos(lead.heading) * ahead, T.heightAt(lead.x, lead.y), -(lead.y + Math.sin(lead.heading) * ahead));
      this.wantHeight = FOLLOW_HEIGHT * this.zoom;
    } else {
      // Fit the whole circuit between the HUD panels.
      const b = T.bounds();
      let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
      for (const [x, y] of [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]]) {
        const p = new THREE.Vector3(x, 0.5, -y);
        u0 = Math.min(u0, p.dot(right)); u1 = Math.max(u1, p.dot(right));
        v0 = Math.min(v0, p.dot(up)); v1 = Math.max(v1, p.dot(up));
      }
      const wPx = Math.max(200, this.canvas.clientWidth - insets.left - insets.right);
      const usable = wPx / Math.max(1, this.canvas.clientHeight);
      const fit = Math.max((v1 - v0) * 1.16, ((u1 - u0) * 1.08) / usable);
      this.wantHeight = fit * this.zoom;
      const shift = ((insets.left - insets.right) / 2 / Math.max(1, this.canvas.clientHeight)) * this.wantHeight;
      const cu = (u0 + u1) / 2 - shift, cv = (v0 + v1) / 2;
      this.focus.copy(right).multiplyScalar(cu).addScaledVector(up, cv);
    }
    const ease = this.snap ? 1 : 1 - Math.exp(-dt * (this.cameraMode === "follow" ? 3.2 : 2.2));
    this.snap = false;
    this.target.lerp(this.focus, ease);
    this.viewHeight += (this.wantHeight - this.viewHeight) * ease;
    const halfH = this.viewHeight / 2, halfW = halfH * aspect;
    this.camera.left = -halfW; this.camera.right = halfW; this.camera.top = halfH; this.camera.bottom = -halfH;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(this.target).addScaledVector(BACK, 400);
    this.camera.lookAt(this.target);
  }

  render(): void {
    if (this.look === "voxel") this.renderer.render(this.scene, this.camera);
    else this.composer.render();
  }
}
