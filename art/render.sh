#!/usr/bin/env bash
# Build and render look-dev scenes in the live Blender (via the Blender MCP server).
#   art/render.sh [seed] [style ...]        styles: voxel holo (default: both)
# Blender must be open with the "MCP for Blender" add-on running. Renders land in
# art/renders/<style>_<shot>.png.
set -euo pipefail
cd "$(dirname "$0")/.."

SEED="${1:-1000007}"
shift || true
STYLES=("$@")
[ ${#STYLES[@]} -gt 0 ] || STYLES=(voxel holo)

uv run python -m engine.trackgen out/tracks "$SEED" > /dev/null
ROOT_WIN="$(wslpath -w "$PWD")"
mkdir -p out/bmcp art/renders
for STYLE in "${STYLES[@]}"; do
    cat > "out/bmcp/run_${STYLE}.py" <<PY
import sys, importlib
root = r"${ROOT_WIN}"
sys.path.insert(0, root + r"\\art\\blender")
import bloxy_scene
importlib.reload(bloxy_scene)
bloxy_scene.build("${STYLE}", root + r"\\out\\tracks\\track_${SEED}.json", out_dir=root + r"\\art\\renders", shots=("grid", "mid", "overview"))
PY
    python3 tools/bmcp.py code "out/bmcp/run_${STYLE}.py"
done

# Small JPEG copies are the ones kept in git (the PNGs are ignored).
uv run python - <<'PY'
from pathlib import Path
from PIL import Image
for p in sorted(Path("art/renders").glob("*.png")):
    Image.open(p).convert("RGB").save(p.with_suffix(".jpg"), quality=88, optimize=True)
PY
