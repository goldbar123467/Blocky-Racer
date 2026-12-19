"""Art-direction tokens for the two chosen looks (2026-12-19).

"voxel" is the race world (broadcast view). "holo" is the tactical/data view of the same
track. The toy-block tabletop look and a neon-night look were tried and dropped.
The web view mirrors these values.
"""

STYLES = {
    # Tactical hologram: the race as a projection, all light and line work.
    "holo": {
        "ground": "#050A11",
        "seam": "#0F6577",
        "road": "#0A1B30",
        "road_seam": "#22B8DC",
        "curb_a": "#FF7A1A",
        "curb_b": "#7A3408",
        "wall": "#2FE6FF",
        "trim_hot": "#FF7A1A",
        "boost": "#C6FF3D",
        "line": "#DDF6FF",
        "gate": "#FFB020",
        "check_light": "#EAF8FF",
        "check_dark": "#06101A",
        "table": "#020409",
        "shortcut": "#FFB020",
        "coin": "#FFE14A",
        "sun": ("#FFFFFF", 0.0, 60.0, 205.0, 5.0),
        "fill": ("#000000", 0.0),
        "bloom": (0.5, 0.9, 12),
        "vignette": 0.35,
    },
    # Textured voxel island at golden hour: pixel-grain blocks, long warm shadows.
    "voxel": {
        "grass": "#6DB64A",
        "grass_alt": "#63AB44",
        "dirt": "#7A5234",
        "road": "#4B4E59",
        "road_side": "#33353D",
        "curb_a": "#D8402C",
        "curb_b": "#F1ECE0",
        "wall": "#E9E4D6",
        "wall_hot": "#D8402C",
        "boost": "#FFD23F",
        "boost_pad": "#3A3320",
        "line": "#E8E8E8",
        "gate": "#F2B632",
        "check_light": "#F4F1E8",
        "check_dark": "#25272E",
        "trunk": "#6B4A2E",
        "leaf": "#3E8F3F",
        "leaf_alt": "#4FA247",
        "shortcut": "#B98A56",
        "shortcut_alt": "#A97B4B",
        "coin": "#FFCB2E",
        "sun": ("#FFD3A1", 4.6, 31.0, 198.0, 2.5),
        "fill": ("#9DBEF0", 0.85),
        "sky": "#BCD9F2",
        "bloom": (0.9, 0.25, 10),
        "vignette": 0.18,
    },
}

KART = {
    "tire": "#1C1D22",
    "hub": "#D8D4C8",
    "metal": "#7C8494",
    "dark": "#262A33",
    "suit": "#EFEADF",
    "visor": "#15181F",
}

# (name, body, stripe/helmet) for lit daytime styles.
LIVERIES = [
    ("Marigold", "#E69F00", "#F4F1E8"),
    ("Sky", "#56B4E9", "#1D2B4F"),
    ("Clover", "#009E73", "#F4F1E8"),
    ("Lemon", "#F0E442", "#23262E"),
    ("Cobalt", "#0072B2", "#F0E442"),
    ("Vermilion", "#D55E00", "#F4F1E8"),
    ("Orchid", "#CC79A7", "#23262E"),
    ("Chalk", "#F2F2F2", "#23262E"),
]

# The same eight identities pushed brighter for the self-lit dark styles.
LIVERIES_GLOW = [
    ("Marigold", "#FFA51F", "#FFE7B8"),
    ("Sky", "#4FC3FF", "#D4F1FF"),
    ("Clover", "#1FE0A0", "#C9FFE9"),
    ("Lemon", "#FFF04A", "#FFFBD0"),
    ("Cobalt", "#3D7BFF", "#C9DAFF"),
    ("Vermilion", "#FF5A1F", "#FFD3C2"),
    ("Orchid", "#FF7AC8", "#FFD9EE"),
    ("Chalk", "#F2F2F2", "#FFFFFF"),
]
