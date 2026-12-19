#!/usr/bin/env bash
# Screenshot the running web view with the Windows Chrome in headless mode (WSL2).
#   tools/webshot.sh NAME [QUERY] [WIDTH] [HEIGHT]
#   tools/webshot.sh tactical "look=holo&camera=circuit" 1600 900
# Writes out/web/NAME.png. The race server must be running on localhost:8000.
# CHROME_FLAGS adds browser switches, e.g. CHROME_FLAGS=--force_low_power_gpu to render on
# the integrated GPU. HOLD is how many seconds the page runs before the screenshot.
set -euo pipefail
name="${1:?name}"; query="${2:-}"; w="${3:-1600}"; h="${4:-900}"; hold="${HOLD:-9}"
root="$(cd "$(dirname "$0")/.." && pwd)"
chrome="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
[ -x "$chrome" ] || chrome="/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
wintemp="$(cd /mnt/c && /mnt/c/Windows/System32/cmd.exe /c 'echo %TEMP%' 2>/dev/null | tr -d '\r')"
shot="$wintemp\\blocky-webshot.png"
mkdir -p "$root/out/web"
cd /mnt/c
"$chrome" --headless=new --disable-extensions --no-first-run --hide-scrollbars --enable-unsafe-swiftshader ${CHROME_FLAGS:-} \
  --user-data-dir="$wintemp\\blocky-webshot-profile" --window-size="$w,$h" --screenshot="$shot" \
  "http://localhost:8000/?hold=$hold${query:+&$query}" >/dev/null 2>&1
cp "$(wslpath "$shot")" "$root/out/web/$name.png"
echo "$root/out/web/$name.png"
