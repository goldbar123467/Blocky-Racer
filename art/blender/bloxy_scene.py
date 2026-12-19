"""Look-dev scenes for Blocky Racer, one Blender scene per candidate style.

Built for a live Blender driven over MCP (tools/bmcp.py), and also runnable headless:

    import bloxy_scene; bloxy_scene.build("voxel", r"<track json>", out_dir=r"<dir>")

Each style gets its own scene ("Voxel", "Holo") so they can be compared side by
side in one .blend. Track tiles are merged into one mesh per material, so a scene is a
few dozen objects rather than ten thousand.
"""

import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib  # noqa: E402

import palette as P  # noqa: E402

importlib.reload(P)

GRASS, ASPHALT, CURB, WALL, BOOST, GATE, START, SHORTCUT, COIN = range(9)
KART_SCALE = 1.1


# ---- colour / small utils ------------------------------------------------------------
def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgba(hexcol, a=1.0):
    h = hexcol.lstrip("#")
    return tuple(_lin(int(h[i : i + 2], 16) / 255) for i in (0, 2, 4)) + (a,)


def safe_set(obj, attr, value):
    try:
        setattr(obj, attr, value)
        return True
    except Exception as e:
        print(f"[warn] {attr}={value!r}: {e}")
        return False


def hash01(ix, iy, salt=0):
    n = ((ix * 73856093) ^ (iy * 19349663) ^ (salt * 83492791)) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, y, salt=0):
    x0, y0 = math.floor(x), math.floor(y)
    fx, fy = x - x0, y - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = hash01(x0, y0, salt), hash01(x0 + 1, y0, salt)
    c, d = hash01(x0, y0 + 1, salt), hash01(x0 + 1, y0 + 1, salt)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


# ---- materials ---------------------------------------------------------------------
def make_mat(name, hexcol, rough=0.6, metal=0.0, emit=0.0, jit=0.0, alpha=1.0, pixel=0.0, side=None, lip=False):
    """Principled material.
    jit: per-block lightness variation from the mesh attribute "jit".
    pixel: per-texel lightness noise on an 8-texel-per-block grid (voxel style).
    side: colour of non-top faces; lip: keep the top colour on the top texel row of sides.
    """
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    rgb = N.new("ShaderNodeRGB")
    rgb.outputs[0].default_value = rgba(hexcol)
    cur = rgb.outputs[0]

    geo = None
    if side or pixel > 0:
        geo = N.new("ShaderNodeNewGeometry")
    if side:
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Normal"], sep.inputs[0])
        gt = N.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.5
        L.new(sep.outputs["Z"], gt.inputs[0])
        fac = gt.outputs[0]
        if lip:
            at = N.new("ShaderNodeAttribute")
            at.attribute_name = "top"
            g2 = N.new("ShaderNodeMath")
            g2.operation = "GREATER_THAN"
            g2.inputs[1].default_value = 0.875
            L.new(at.outputs["Fac"], g2.inputs[0])
            mx = N.new("ShaderNodeMath")
            mx.operation = "MAXIMUM"
            L.new(gt.outputs[0], mx.inputs[0])
            L.new(g2.outputs[0], mx.inputs[1])
            fac = mx.outputs[0]
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value = rgba(side)
        L.new(cur, mix.inputs[7])
        L.new(fac, mix.inputs[0])
        cur = mix.outputs[2]

    val = None
    if jit > 0:
        at = N.new("ShaderNodeAttribute")
        at.attribute_name = "jit"
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 1 - jit
        mr.inputs["To Max"].default_value = 1 + jit
        L.new(at.outputs["Fac"], mr.inputs["Value"])
        val = mr.outputs["Result"]
    if pixel > 0:
        # Sample just inside the surface so faces on texel boundaries do not flicker.
        inset = N.new("ShaderNodeVectorMath")
        inset.operation = "MULTIPLY_ADD"
        inset.inputs[1].default_value = (-0.02, -0.02, -0.02)
        L.new(geo.outputs["Normal"], inset.inputs[0])
        L.new(geo.outputs["Position"], inset.inputs[2])
        sc = N.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs["Scale"].default_value = 8.0
        L.new(inset.outputs[0], sc.inputs[0])
        fl = N.new("ShaderNodeVectorMath")
        fl.operation = "FLOOR"
        L.new(sc.outputs[0], fl.inputs[0])
        wn = N.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "3D"
        L.new(fl.outputs[0], wn.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 1 - pixel
        mr.inputs["To Max"].default_value = 1 + pixel
        L.new(wn.outputs["Value"], mr.inputs["Value"])
        if val is None:
            val = mr.outputs["Result"]
        else:
            mul = N.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            L.new(val, mul.inputs[0])
            L.new(mr.outputs["Result"], mul.inputs[1])
            val = mul.outputs[0]
    if val is not None:
        hsv = N.new("ShaderNodeHueSaturation")
        L.new(cur, hsv.inputs["Color"])
        L.new(val, hsv.inputs["Value"])
        cur = hsv.outputs["Color"]

    L.new(cur, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit > 0:
        L.new(cur, bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emit
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        safe_set(m, "surface_render_method", "BLENDED")
    m.diffuse_color = rgba(hexcol)
    return m


# ---- geometry templates and batching ---------------------------------------------------
_tmpl = {}


def tmpl_box(size, bevel=0.0, segments=1):
    key = ("box", tuple(round(s, 4) for s in size), round(bevel, 4), segments)
    if key not in _tmpl:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
        if bevel > 0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=segments, profile=0.5, affect="EDGES")
        bm.verts.index_update()
        _tmpl[key] = ([tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces])
        bm.free()
    return _tmpl[key]


def tmpl_prism(pts, h):
    key = ("prism", tuple(pts), h)
    if key not in _tmpl:
        n = len(pts)
        verts = [(x, y, 0.0) for x, y in pts] + [(x, y, h) for x, y in pts]
        faces = [tuple(range(n, 2 * n)), tuple(reversed(range(n)))]
        faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        _tmpl[key] = (verts, faces)
    return _tmpl[key]


def tmpl_frame(size, t):
    """The 12 edges of a box as thin bars (hologram wire look)."""
    key = ("frame", tuple(size), t)
    if key not in _tmpl:
        sx, sy, sz = size
        verts, faces = [], []

        def bar(c, s):
            v, f = tmpl_box(s)
            o = len(verts)
            verts.extend((c[0] + x, c[1] + y, c[2] + z) for x, y, z in v)
            faces.extend(tuple(i + o for i in ff) for ff in f)

        for a in (-1, 1):
            for b in (-1, 1):
                bar((0, a * (sy - t) / 2, b * (sz - t) / 2), (sx, t, t))
                bar((a * (sx - t) / 2, 0, b * (sz - t) / 2), (t, sy, t))
                bar((a * (sx - t) / 2, b * (sy - t) / 2, 0), (t, t, sz))
        _tmpl[key] = (verts, faces)
    return _tmpl[key]


CHEVRON = [(0.34, 0.0), (-0.02, -0.36), (-0.30, -0.36), (0.06, 0.0), (-0.30, 0.36), (-0.02, 0.36)]


class Batches:
    """Collects block instances per material and turns each group into one mesh."""

    def __init__(self):
        self.b = {}

    def add(self, mat_name, tmpl, loc, rot=0.0, rand=0.5):
        V, F, J, Tp = self.b.setdefault(mat_name, ([], [], [], []))
        tv, tf = tmpl
        o = len(V)
        x0, y0, z0 = loc
        if rot:
            c, s = math.cos(rot), math.sin(rot)
            V.extend((x0 + c * x - s * y, y0 + s * x + c * y, z0 + z) for x, y, z in tv)
        else:
            V.extend((x0 + x, y0 + y, z0 + z) for x, y, z in tv)
        zs = [z for _, _, z in tv]
        lo, hi = min(zs), max(zs)
        span = (hi - lo) or 1.0
        Tp.extend((z - lo) / span for z in zs)
        J.extend([rand] * len(tv))
        F.extend(tuple(i + o for i in f) for f in tf)

    def raw(self, mat_name, verts, faces):
        V, F, J, Tp = self.b.setdefault(mat_name, ([], [], [], []))
        o = len(V)
        V.extend(verts)
        F.extend(tuple(i + o for i in f) for f in faces)
        J.extend([0.5] * len(verts))
        Tp.extend([1.0] * len(verts))

    def finish(self, coll, mats, prefix):
        for name, (V, F, J, Tp) in self.b.items():
            me = bpy.data.meshes.new(f"{prefix}_{name}")
            me.from_pydata(V, [], F)
            me.update()
            for an, data in (("jit", J), ("top", Tp)):
                a = me.attributes.new(an, "FLOAT", "POINT")
                a.data.foreach_set("value", data)
            me.materials.append(mats[name])
            ob = bpy.data.objects.new(f"{prefix}_{name}", me)
            coll.objects.link(ob)


# ---- track data --------------------------------------------------------------------
class TrackData:
    def __init__(self, path):
        with open(path) as f:
            d = json.load(f)
        self.G = d["grid"]
        self.tiles = d["tiles"]
        self.h = [v / d["height_units"] for v in d["height"]]
        self.seg = d["seg"]
        self.kappa = d["kappa"]
        self.cl = [Vector((p[0], p[1])) for p in d["centerline"]]
        self.M = len(self.cl)
        self.hw = d["half_width"]
        self.gates = d["gates"]
        self.meta = d["meta"]
        self.ds = self.meta["length"] / self.M
        # Chebyshev distance (capped) from each grass tile to the nearest non-grass tile.
        G = self.G
        self.clear = [0 if t != GRASS else 9 for t in self.tiles]
        for _ in range(5):
            nxt = list(self.clear)
            for iy in range(G):
                for ix in range(G):
                    k = iy * G + ix
                    if self.clear[k] == 0:
                        continue
                    m = 9
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            jx, jy = ix + dx, iy + dy
                            if 0 <= jx < G and 0 <= jy < G:
                                m = min(m, self.clear[jy * G + jx])
                    nxt[k] = min(self.clear[k], m + 1)
            self.clear = nxt

        road_like = (ASPHALT, CURB, BOOST, GATE, START, SHORTCUT, COIN)
        self.inner = [False] * (G * G)
        for iy in range(G):
            for ix in range(G):
                if self.tiles[iy * G + ix] != WALL:
                    continue
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        jx, jy = ix + dx, iy + dy
                        if 0 <= jx < G and 0 <= jy < G and self.tiles[jy * G + jx] in road_like:
                            self.inner[iy * G + ix] = True

    def height_at(self, x, y):
        ix = min(self.G - 1, max(0, int(x)))
        iy = min(self.G - 1, max(0, int(y)))
        return self.h[iy * self.G + ix]

    def point(self, s):
        i = int(math.floor(s)) % self.M
        t = s - math.floor(s)
        a, b = self.cl[i], self.cl[(i + 1) % self.M]
        tan = (self.cl[(i + 1) % self.M] - self.cl[(i - 1) % self.M]).normalized()
        return a.lerp(b, t), tan

    def smooth_loop(self, sub=4):
        pts = []
        for i in range(self.M):
            p0, p1, p2, p3 = (self.cl[(i + j) % self.M] for j in (-1, 0, 1, 2))
            for k in range(sub):
                t = k / sub
                pts.append(
                    0.5
                    * (
                        (2 * p1)
                        + (-p0 + p2) * t
                        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                        + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t
                    )
                )
        return pts


def edge_ribbon(B, T, mat_name, lateral, width=0.14, thick=0.09, lift=0.03):
    """A smooth glowing line along the road edge: the one un-blocky element."""
    pts = T.smooth_loop()
    n = len(pts)
    verts, faces = [], []
    for i in range(n):
        tan = (pts[(i + 1) % n] - pts[i - 1]).normalized()
        nrm = Vector((-tan.y, tan.x))
        c = pts[i] + nrm * lateral
        z = T.height_at(pts[i].x, pts[i].y) + lift
        for dl, dz in ((-width / 2, 0), (width / 2, 0), (width / 2, thick), (-width / 2, thick)):
            q = c + nrm * dl
            verts.append((q.x, q.y, z + dz))
    for i in range(n):
        a, b = 4 * i, 4 * ((i + 1) % n)
        for k in range(4):
            faces.append((a + k, b + k, b + (k + 1) % 4, a + (k + 1) % 4))
    B.raw(mat_name, verts, faces)


def _frame(T, s):
    p, tan = T.point(s)
    return p, tan, Vector((-tan.y, tan.x)), math.atan2(tan.y, tan.x)


def curb_dashes(B, T, mat_a, mat_b, lift=0.02, thick=0.07):
    """Rumble strips on the inside of corners, laid along the smooth edge (not per tile)."""
    step = 0.5
    n = int(T.M / step)
    for j in range(n):
        s = j * step
        k = T.kappa[int(s) % T.M]
        if abs(k) < 0.085:
            continue
        p, tan, nrm, ang = _frame(T, s)
        side = 1.0 if k > 0 else -1.0
        q = p + nrm * side * (T.hw - 0.55)
        B.add(mat_a if j % 2 == 0 else mat_b, tmpl_box((T.ds * step * 0.98, 0.7, thick)), (q.x, q.y, T.height_at(q.x, q.y) + lift + thick / 2), rot=ang)


def gate_lines(B, T, mat, width=0.16, lift=0.012):
    for g in range(1, T.gates):
        p, tan, nrm, ang = _frame(T, g * T.M // T.gates)
        B.add(mat, tmpl_box((width, 2 * T.hw - 0.5, 0.02)), (p.x, p.y, T.height_at(p.x, p.y) + lift), rot=ang)


def start_band(B, T, chk_l, chk_d, cell=0.5, rows=3, lift=0.012):
    p, tan, nrm, ang = _frame(T, 0)
    cols = int((2 * T.hw - 0.4) / cell)
    for r in range(rows):
        for c in range(cols):
            q = p + tan * ((r - (rows - 1) / 2) * cell) + nrm * ((c - (cols - 1) / 2) * cell)
            B.add(chk_l if (r + c) % 2 == 0 else chk_d, tmpl_box((cell, cell, 0.02)), (q.x, q.y, T.height_at(p.x, p.y) + lift), rot=ang)


def center_dashes(B, T, mat, lift=0.012):
    for i in range(0, T.M, 2):
        p, tan, nrm, ang = _frame(T, i + 0.5)
        B.add(mat, tmpl_box((0.7, 0.09, 0.02)), (p.x, p.y, T.height_at(p.x, p.y) + lift), rot=ang)


def arches(B, T, post_mat, beam_mat, chk_l, chk_d, post_bevel=0.05, wire=False):
    reach = T.hw + 0.75
    for g in range(0, T.gates, T.gates // 4):
        i = g * T.M // T.gates
        p, tan = T.point(i)
        nrm = Vector((-tan.y, tan.x))
        ang = math.atan2(nrm.y, nrm.x)
        start = g == 0
        post_h = 3.2 if start else 2.4
        zs = []
        for side in (-1, 1):
            q = p + nrm * reach * side
            z = T.height_at(q.x, q.y)
            zs.append(z)
            post = tmpl_frame((0.4, 0.4, post_h), 0.05) if wire else tmpl_box((0.34, 0.34, post_h), post_bevel)
            B.add(post_mat, post, (q.x, q.y, z + post_h / 2))
        top = max(zs) + post_h
        if start:
            n = 12
            seg_len = 2 * reach / n
            for j in range(n):
                q = p + nrm * (-reach + (j + 0.5) * seg_len)
                B.add(chk_l if j % 2 == 0 else chk_d, tmpl_box((seg_len, 0.3, 0.55), 0.0), (q.x, q.y, top - 0.27), rot=ang)
        else:
            B.add(beam_mat, tmpl_box((2 * reach + 0.34, 0.2, 0.26), 0.0), (p.x, p.y, top - 0.13), rot=ang)


# ---- the three styles -----------------------------------------------------------------
def style_holo(T, B, S):
    mats = {
        "plate": make_mat("H_plate", S["ground"], rough=0.6),
        "seam": make_mat("H_seam", S["seam"], emit=0.55),
        "plate_road": make_mat("H_plate_road", S["road"], rough=0.5),
        "seam_road": make_mat("H_seam_road", S["road_seam"], emit=1.6),
        "curb_a": make_mat("H_curb_a", S["curb_a"], emit=2.6),
        "curb_b": make_mat("H_curb_b", S["curb_b"], emit=1.0),
        "frame": make_mat("H_frame", S["wall"], emit=2.2),
        "frame_hot": make_mat("H_frame_hot", S["trim_hot"], emit=2.6),
        "glass": make_mat("H_glass", S["wall"], emit=0.5, alpha=0.07),
        "edge": make_mat("H_edge", S["wall"], emit=7.0),
        "boost": make_mat("H_boost", S["boost"], emit=6.0),
        "line": make_mat("H_line", S["line"], emit=2.4),
        "chk_l": make_mat("H_chk_l", S["check_light"], emit=2.0),
        "chk_d": make_mat("H_chk_d", S["check_dark"]),
        "gate": make_mat("H_gate", S["gate"], emit=4.0),
        "table": make_mat("H_table", S["table"], rough=0.25),
        "seam_sc": make_mat("H_seam_sc", S["shortcut"], emit=2.2),
        "coin": make_mat("H_coin", S["coin"], emit=5.0),
    }
    G = T.G
    under, plate = tmpl_box((1, 1, 0.02)), tmpl_box((0.9, 0.9, 0.03))
    frame, glass = tmpl_frame((0.9, 0.9, 0.6), 0.035), tmpl_box((0.86, 0.86, 0.56))
    chev = tmpl_prism(CHEVRON, 0.03)
    for iy in range(G):
        for ix in range(G):
            k = iy * G + ix
            t, h, s = T.tiles[k], T.h[k], T.seg[k]
            x, y = ix + 0.5, iy + 0.5
            if t == GRASS:
                if T.clear[k] > 5:
                    continue  # the projection fades out away from the track
                B.add("seam", under, (x, y, h - 0.03))
                B.add("plate", plate, (x, y, h))
                continue
            if t == WALL and not T.inner[k]:
                B.add("seam", under, (x, y, h - 0.03))
                B.add("plate", plate, (x, y, h))
                continue
            B.add("seam_sc" if t == SHORTCUT else "seam_road", under, (x, y, h - 0.03))
            B.add("plate_road", plate, (x, y, h))
            if t == COIN:
                B.add("coin", tmpl_box((0.3, 0.3, 0.3)), (x, y, h + 0.45), rot=math.pi / 4)
            if t == WALL and T.inner[k]:
                hot = abs(T.kappa[s]) > 0.085
                B.add("frame_hot" if hot else "frame", frame, (x, y, h + 0.32))
                B.add("glass", glass, (x, y, h + 0.32))
            elif t == BOOST:
                tan = (T.cl[(s + 1) % T.M] - T.cl[s]).normalized()
                B.add("boost", chev, (x, y, h + 0.02), rot=math.atan2(tan.y, tan.x))
    edge_ribbon(B, T, "edge", T.hw - 0.1, width=0.1, thick=0.06)
    edge_ribbon(B, T, "edge", -(T.hw - 0.1), width=0.1, thick=0.06)
    curb_dashes(B, T, "curb_a", "curb_b", lift=0.03, thick=0.03)
    gate_lines(B, T, "line", width=0.1, lift=0.03)
    start_band(B, T, "chk_l", "chk_d", lift=0.03)
    arches(B, T, "gate", "gate", "chk_l", "chk_d", post_bevel=0.0, wire=True)
    c = G / 2
    B.add("table", tmpl_box((900, 900, 0.2)), (c, c, -0.6))
    return mats


def style_voxel(T, B, S):
    mats = {
        "grass": make_mat("V_grass", S["grass"], rough=0.9, pixel=0.10, side=S["dirt"], lip=True),
        "grass_alt": make_mat("V_grass_alt", S["grass_alt"], rough=0.9, pixel=0.10, side=S["dirt"], lip=True),
        "road": make_mat("V_road", S["road"], rough=0.85, pixel=0.07, side=S["road_side"]),
        "curb_a": make_mat("V_curb_a", S["curb_a"], rough=0.6, pixel=0.05),
        "curb_b": make_mat("V_curb_b", S["curb_b"], rough=0.6, pixel=0.05),
        "wall": make_mat("V_wall", S["wall"], rough=0.7, pixel=0.06),
        "wall_hot": make_mat("V_wall_hot", S["wall_hot"], rough=0.7, pixel=0.06),
        "wall_alt": make_mat("V_wall_alt", "#CFCBC0", rough=0.7, pixel=0.06),
        "hedge": make_mat("V_hedge", "#3F8A3C", rough=0.95, pixel=0.16, side="#2F6E30"),
        "hedge_alt": make_mat("V_hedge_alt", "#48963F", rough=0.95, pixel=0.16, side="#2F6E30"),
        "boost_pad": make_mat("V_boost_pad", S["boost_pad"], rough=0.6, pixel=0.05),
        "boost": make_mat("V_boost", S["boost"], emit=1.6),
        "line": make_mat("V_line", S["line"], rough=0.7, pixel=0.04),
        "chk_l": make_mat("V_chk_l", S["check_light"], rough=0.7, pixel=0.04),
        "chk_d": make_mat("V_chk_d", S["check_dark"], rough=0.7, pixel=0.04),
        "gate": make_mat("V_gate", S["gate"], rough=0.5, pixel=0.05),
        "trunk": make_mat("V_trunk", S["trunk"], rough=0.9, pixel=0.10),
        "leaf": make_mat("V_leaf", S["leaf"], rough=0.9, pixel=0.14),
        "leaf_alt": make_mat("V_leaf_alt", S["leaf_alt"], rough=0.9, pixel=0.14),
        "dirt": make_mat("V_dirt", S["dirt"], rough=0.95, pixel=0.10),
        "path": make_mat("V_path", S["shortcut"], rough=0.95, pixel=0.14, side=S["dirt"]),
        "path_alt": make_mat("V_path_alt", S["shortcut_alt"], rough=0.95, pixel=0.14, side=S["dirt"]),
        "coin": make_mat("V_coin", S["coin"], rough=0.3, metal=0.6, emit=0.5, pixel=0.05),
    }
    G = T.G
    tall, blk = tmpl_box((1, 1, 2)), tmpl_box((1, 1, 1))
    wall = tmpl_box((1, 1, 0.625))
    chev = tmpl_prism(CHEVRON, 0.0625)
    for iy in range(G):
        for ix in range(G):
            k = iy * G + ix
            t, h, s = T.tiles[k], T.h[k], T.seg[k]
            x, y = ix + 0.5, iy + 0.5
            if t == GRASS:
                cl = T.clear[k]
                bump = 0.0
                if cl >= 2:
                    bump = 0.5 * math.floor(min(cl - 1, 3) * 1.25 * vnoise(ix / 6.0, iy / 6.0, 7))
                top = h + bump
                B.add("grass" if (ix + iy) % 2 == 0 else "grass_alt", tall, (x, y, top - 1.0))
                if cl >= 3 and hash01(ix, iy, 3) < 0.06:
                    lm = "leaf" if hash01(ix, iy, 4) < 0.5 else "leaf_alt"
                    th = 0.75 + 0.5 * round(hash01(ix, iy, 5) * 2) / 2
                    B.add("trunk", tmpl_box((0.375, 0.375, th)), (x, y, top + th / 2))
                    B.add(lm, tmpl_box((1.375, 1.375, 0.875)), (x, y, top + th + 0.4375))
                    B.add(lm, tmpl_box((0.875, 0.875, 0.5)), (x, y, top + th + 1.125))
            elif t == ASPHALT:
                B.add("road", blk, (x, y, h - 0.5))
            elif t == CURB:
                B.add("curb_a" if s % 2 == 0 else "curb_b", blk, (x, y, h - 0.5 + 0.0625))
            elif t == WALL:
                if T.inner[k]:
                    B.add("road", blk, (x, y, h - 0.5))
                    if abs(T.kappa[s]) > 0.085:
                        wm = "wall_hot" if (ix + iy) % 2 == 0 else "wall"
                    else:
                        wm = "wall" if (ix + iy) % 2 == 0 else "wall_alt"
                    B.add(wm, wall, (x, y, h + 0.3125))
                else:
                    top = h + 0.5 + 0.25 * round(hash01(ix, iy, 9))
                    B.add("hedge" if (ix + iy) % 2 == 0 else "hedge_alt", tall, (x, y, top - 1.0))
            elif t == BOOST:
                B.add("boost_pad", blk, (x, y, h - 0.5))
                tan = (T.cl[(s + 1) % T.M] - T.cl[s]).normalized()
                B.add("boost", chev, (x, y, h), rot=math.atan2(tan.y, tan.x))
            elif t in (GATE, START):
                B.add("road", blk, (x, y, h - 0.5))
            elif t == SHORTCUT:
                B.add("path" if hash01(ix, iy, 11) < 0.6 else "path_alt", blk, (x, y, h - 0.5 - 0.0625))
            elif t == COIN:
                B.add("road", blk, (x, y, h - 0.5))
                tan = (T.cl[(s + 1) % T.M] - T.cl[s]).normalized()
                B.add("coin", tmpl_box((0.125, 0.5, 0.5)), (x, y, h + 0.5), rot=math.atan2(tan.y, tan.x))
    gate_lines(B, T, "line", width=0.25, lift=0.0)
    start_band(B, T, "chk_l", "chk_d", cell=0.5, rows=4, lift=0.0)
    arches(B, T, "gate", "chk_l", "chk_l", "chk_d", post_bevel=0.0)
    c = G / 2
    B.add("dirt", tmpl_box((G, G, 5.0)), (c, c, -3.25))
    return mats


STYLE_FN = {"holo": style_holo, "voxel": style_voxel}


# ---- kart ----------------------------------------------------------------------------
def build_kart(coll, style, prefix, name, body_hex, stripe_hex, unit_scale=KART_SCALE):
    """Chunky kart, length 1.0 before scaling, nose toward local -Y, wheels on z=0."""
    K = P.KART
    glow = style == "holo"
    px = 0.05 if style == "voxel" else 0.0  # "plain" = voxel geometry, flat colours (for export)
    bev = 0.0 if style in ("voxel", "plain") else 1.0
    mats = {
        "body": make_mat(f"{prefix}_{name}_body", body_hex, rough=0.3, emit=2.0 if glow else 0, pixel=px),
        "stripe": make_mat(f"{prefix}_{name}_stripe", "#DADFEA" if glow else stripe_hex, rough=0.35, emit=0.25 if glow else 0, pixel=px),
        "tire": make_mat(f"{prefix}_{name}_tire", K["tire"] if style != "holo" else "#0A121C", rough=0.9),
        "hub": make_mat(f"{prefix}_{name}_hub", body_hex if glow else K["hub"], rough=0.4, emit=1.2 if glow else 0),
        "dark": make_mat(f"{prefix}_{name}_dark", K["dark"] if style != "holo" else "#10131B", rough=0.5),
        "suit": make_mat(f"{prefix}_{name}_suit", K["suit"] if style != "holo" else "#1B2030", rough=0.7, pixel=px),
        "visor": make_mat(f"{prefix}_{name}_visor", K["visor"], rough=0.12),
        "glow": make_mat(f"{prefix}_{name}_glow", body_hex, emit=3.0),
    }
    B = Batches()

    def box(mat, size, loc, bevel=0.0, seg=1, edit=None):
        tv, tf = tmpl_box(size, bevel * bev, seg)
        if edit:
            tv = [edit(*v) for v in tv]
        B.add(mat, (tv, tf), loc)

    def nose(x, y, z):
        return (x * 0.5, y, z - 0.05) if (y < 0 and z > 0) else ((x * 0.5, y, z) if y < 0 else (x, y, z))

    def cover(x, y, z):
        if y > 0:
            return (x * 0.8, y, z - 0.09) if z > 0 else (x * 0.8, y, z)
        return (x, y, z)

    box("dark", (0.46, 0.92, 0.07), (0, 0.0, 0.125), 0.02)
    box("body", (0.30, 0.40, 0.13), (0, -0.31, 0.215), 0.025, edit=nose)
    box("stripe", (0.60, 0.085, 0.045), (0, -0.505, 0.115), 0.015)
    box("body", (0.44, 0.36, 0.15), (0, 0.0, 0.225), 0.03)
    box("stripe", (0.09, 0.30, 0.07), (-0.235, 0.02, 0.215), 0.02)
    box("stripe", (0.09, 0.30, 0.07), (0.235, 0.02, 0.215), 0.02)
    box("body", (0.32, 0.26, 0.24), (0, 0.27, 0.27), 0.03, edit=cover)
    box("suit", (0.20, 0.15, 0.16), (0, 0.06, 0.36), 0.03)
    box("stripe", (0.23, 0.24, 0.21), (0, 0.03, 0.525), 0.065, seg=2)
    box("visor", (0.19, 0.05, 0.075), (0, -0.085, 0.53), 0.015)
    box("dark", (0.03, 0.17, 0.15), (-0.25, 0.42, 0.37), 0.01)
    box("dark", (0.03, 0.17, 0.15), (0.25, 0.42, 0.37), 0.01)
    box("stripe", (0.56, 0.15, 0.04), (0, 0.42, 0.455), 0.012)
    box("glow", (0.10, 0.06, 0.08), (0, 0.475, 0.20))
    for sx in (-1, 1):
        for front in (True, False):
            r, w, y = (0.118, 0.12, -0.27) if front else (0.148, 0.16, 0.27)
            x = sx * (0.23 + w / 2)
            n = 8 if style in ("voxel", "plain") else 12
            ring = [(r * math.cos(2 * math.pi * i / n + math.pi / n), r * math.sin(2 * math.pi * i / n + math.pi / n)) for i in range(n)]
            verts = [(x - w / 2, y + a, r + b) for a, b in ring] + [(x + w / 2, y + a, r + b) for a, b in ring]
            faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
            B.raw("tire", verts, faces)
            hx = x + sx * (w / 2 + 0.006)
            hr = r * 0.5
            hv = [(hx - 0.008, y + a * hr / r, r + b * hr / r) for a, b in ring] + [(hx + 0.008, y + a * hr / r, r + b * hr / r) for a, b in ring]
            B.raw("hub", hv, faces)
    if style == "holo":
        n, r0, r1 = 28, 0.66, 0.74
        verts = [(r0 * math.cos(2 * math.pi * i / n), r0 * math.sin(2 * math.pi * i / n), 0.03) for i in range(n)]
        verts += [(r1 * math.cos(2 * math.pi * i / n), r1 * math.sin(2 * math.pi * i / n), 0.03) for i in range(n)]
        B.raw("glow", verts, [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)])

    root = bpy.data.objects.new(f"{prefix}_{name}", None)
    root.empty_display_size = 0.3
    coll.objects.link(root)
    root.scale = (unit_scale,) * 3
    before = set(coll.objects)
    B.finish(coll, mats, f"{prefix}_{name}")
    for ob in set(coll.objects) - before:
        ob.parent = root
    return root


def place_kart(root, T, s, lateral):
    p, tan = T.point(s)
    nrm = Vector((-tan.y, tan.x))
    q = p + nrm * lateral
    root.location = (q.x, q.y, T.height_at(q.x, q.y))
    root.rotation_euler = (0, 0, math.atan2(tan.y, tan.x) + math.pi / 2)


# ---- scene assembly ------------------------------------------------------------------
def _purge(prefix):
    for coll_name in ("objects", "meshes", "materials", "lights", "cameras", "worlds", "collections", "node_groups"):
        store = getattr(bpy.data, coll_name)
        for item in [i for i in store if i.name.startswith(prefix)]:
            try:
                store.remove(item)
            except Exception as e:
                print("[warn] purge", item.name, e)


def make_camera(sc, name, target, ortho_scale, pitch_deg=30.0, yaw_deg=45.0):
    cd = bpy.data.cameras.new(name)
    cd.type = "ORTHO"
    cd.ortho_scale = ortho_scale
    cd.clip_start, cd.clip_end = 1.0, 2000.0
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    back = Vector((-math.cos(p) * math.cos(y), -math.cos(p) * math.sin(y), math.sin(p)))
    cam.location = Vector(target) + back * 400.0
    cam.rotation_euler = (-back).to_track_quat("-Z", "Y").to_euler()
    return cam


def setup_bloom(sc, prefix, threshold, strength, size):
    """Compositor glare. Returns False if this Blender's compositor API differs."""
    try:
        tree = bpy.data.node_groups.new(f"{prefix}_Comp", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = tree.nodes.new("CompositorNodeRLayers")
        rl.scene = sc
        gl = tree.nodes.new("CompositorNodeGlare")
        for v in ("Bloom", "BLOOM"):
            try:
                gl.inputs["Type"].default_value = v
                break
            except Exception:
                pass
        gl.inputs["Threshold"].default_value = threshold
        gl.inputs["Strength"].default_value = strength
        gl.inputs["Size"].default_value = size
        out = tree.nodes.new("NodeGroupOutput")
        tree.links.new(rl.outputs["Image"], gl.inputs["Image"])
        tree.links.new(gl.outputs[0], out.inputs[0])
        sc.compositing_node_group = tree
        sc.render.use_compositing = True
        return True
    except Exception as e:
        print("[warn] bloom setup failed:", e)
        return False


def build(style, track_json, out_dir=None, shots=("grid", "mid"), res=(1920, 1080), samples=32, show=True):
    S = P.STYLES[style]
    title = style.capitalize()
    prefix = title[:1] + "x"  # Nx / Hx / Vx
    if title in bpy.data.scenes:
        old = bpy.data.scenes[title]
        for ob in list(old.collection.all_objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.scenes.remove(old)
    _purge(prefix + "_")
    for m in [m for m in bpy.data.materials if m.name[:2] in ("N_", "H_", "V_") and m.name[0] == title[0]]:
        bpy.data.materials.remove(m)

    sc = bpy.data.scenes.new(title)
    T = TrackData(track_json)

    track = bpy.data.collections.new(f"{prefix}_Track")
    sc.collection.children.link(track)
    B = Batches()
    mats = STYLE_FN[style](T, B, S)
    B.finish(track, mats, f"{prefix}_T")

    karts = bpy.data.collections.new(f"{prefix}_Karts")
    sc.collection.children.link(karts)
    liveries = P.LIVERIES if style == "voxel" else P.LIVERIES_GLOW
    for k, (lname, body, stripe) in enumerate(liveries):
        root = build_kart(karts, style, prefix, lname, body, stripe)
        back_tiles = 1.8 + 2.0 * (k // 2) + (0.6 if k % 2 else 0.0)
        place_kart(root, T, T.M - back_tiles / T.ds, 1.1 if k % 2 == 0 else -1.1)

    # Light.
    col, strength, elev, azim, angle = S["sun"]
    if strength > 0:
        sd = bpy.data.lights.new(f"{prefix}_Sun", "SUN")
        sd.energy, sd.color, sd.angle = strength, rgba(col)[:3], math.radians(angle)
        sun = bpy.data.objects.new(f"{prefix}_Sun", sd)
        sc.collection.objects.link(sun)
        el, az = math.radians(elev), math.radians(azim)
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), -math.sin(el)))
        sun.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new(f"{prefix}_World")
    try:
        world.use_nodes = True
    except Exception:
        pass
    wn = world.node_tree
    wn.nodes.clear()
    wout = wn.nodes.new("ShaderNodeOutputWorld")
    bg = wn.nodes.new("ShaderNodeBackground")
    fill_col, fill_strength = S["fill"]
    bg.inputs["Color"].default_value = rgba(S.get("sky", fill_col))
    bg.inputs["Strength"].default_value = fill_strength
    wn.links.new(bg.outputs["Background"], wout.inputs["Surface"])
    sc.world = world

    # Render settings.
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    safe_set(sc.render.image_settings, "media_type", "IMAGE")
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    if not safe_set(sc.view_settings, "view_transform", "Khronos PBR Neutral"):
        safe_set(sc.view_settings, "view_transform", "Standard")
    ee = sc.eevee
    safe_set(ee, "taa_render_samples", samples)
    safe_set(ee, "use_shadows", True)
    safe_set(ee, "use_raytracing", False)
    safe_set(ee, "use_fast_gi", True)
    safe_set(ee, "fast_gi_method", "AMBIENT_OCCLUSION_ONLY" if style == "voxel" else "GLOBAL_ILLUMINATION")
    safe_set(ee, "fast_gi_distance", 3.0)
    thr, bstr, bsize = S["bloom"]
    bloom_ok = setup_bloom(sc, prefix, thr * 2.2, bstr * 0.7, 0.5)

    # Cameras.
    G = T.G
    start, _ = T.point(T.M - 5.0 / T.ds)
    twisty = max(range(T.M), key=lambda i: sum(abs(T.kappa[(i + j) % T.M]) for j in range(-6, 7)))
    tw = T.cl[twisty]
    cams = {
        "overview": make_camera(sc, f"{prefix}_CamOverview", (G / 2, G / 2, 0), 1.5 * G),
        "mid": make_camera(sc, f"{prefix}_CamMid", (tw.x, tw.y, 0), 36.0),
        "grid": make_camera(sc, f"{prefix}_CamGrid", (start.x, start.y, 0.3), 15.0),
    }
    sc.camera = cams["grid"]

    if show:
        try:
            win = bpy.context.window_manager.windows[0]
            win.scene = sc
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.spaces[0].shading.type = "RENDERED"
                    area.spaces[0].region_3d.view_perspective = "CAMERA"
        except Exception as e:
            print("[warn] viewport:", e)

    done = []
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for shot in shots:
            sc.camera = cams[shot]
            sc.render.filepath = os.path.join(out_dir, f"{style}_{shot}.png")
            bpy.ops.render.render(write_still=True, scene=sc.name)
            done.append(sc.render.filepath)
        sc.camera = cams["grid"]
    n_obj = len(sc.collection.all_objects)
    print(f"[built] {title}: {n_obj} objects, bloom={'compositor' if bloom_ok else 'none'}, view={sc.view_settings.view_transform}")
    for d in done:
        print("[render]", d)
    return sc


def export_kart(path):
    """Export one neutral kart as .glb for the web view.

    glTF is +Y up; the nose points +Z, wheels sit on y=0, length is 1 unit. Materials are
    named body / stripe / tire / hub / dark / suit / visor / glow so the web view can
    recolour body and stripe per livery (and swap to emissive materials for hologram).
    """
    _purge("Ex_")
    if "KartExport" in bpy.data.scenes:
        bpy.data.scenes.remove(bpy.data.scenes["KartExport"])
    sc = bpy.data.scenes.new("KartExport")
    coll = bpy.data.collections.new("Ex_Kart")
    sc.collection.children.link(coll)
    root = build_kart(coll, "plain", "Ex", "Kart", "#FFFFFF", "#DDDDDD", unit_scale=1.0)
    root.name = "Kart"
    for ob in root.children:
        short = ob.name.rsplit("_", 1)[-1]
        ob.name = ob.data.name = short
        ob.data.materials[0].name = short
    win = bpy.context.window_manager.windows[0]
    prev = win.scene
    win.scene = sc
    try:
        with bpy.context.temp_override(window=win, scene=sc, view_layer=sc.view_layers[0]):
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_active_scene=True, export_yup=True, export_apply=True)
    finally:
        win.scene = prev
    tris = sum(len(p.vertices) - 2 for ob in root.children for p in ob.data.polygons)
    print(f"[glb] {path} {os.path.getsize(path)} bytes, {tris} triangles, parts={sorted(o.name for o in root.children)}")
    for ob in [root] + list(root.children):
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.scenes.remove(sc)
