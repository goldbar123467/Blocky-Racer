"""Minimal MCP stdio client for the "MCP for Blender" server.

Lets scripts (and this repo's art pipeline) talk to a running Blender through the MCP
server without waiting for an editor/agent session to load the server's tools.

  python tools/bmcp.py list
  python tools/bmcp.py call <tool> '{"arg": 1}'
  python tools/bmcp.py code path/to/script.py      # execute_blender_code with a file

The server command comes from $BLENDER_MCP_CMD (default: blender-mcp on PATH).
Images in a result are written to out/bmcp/ and their paths printed.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out" / "bmcp"


class Client:
    def __init__(self) -> None:
        cmd = shlex.split(os.environ.get("BLENDER_MCP_CMD", "blender-mcp"))
        # The server runs on the Windows side: input sent before it is up can be lost,
        # so wait for its startup log line before the handshake.
        self.log = tempfile.NamedTemporaryFile(prefix="bmcp_", suffix=".log")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        deadline = time.time() + 30
        while time.time() < deadline:
            text = Path(self.log.name).read_text(errors="replace")
            if "on startup" in text or "Could not connect" in text:
                break
            if self.p.poll() is not None:
                raise RuntimeError("MCP server exited: " + text[-500:])
            time.sleep(0.1)
        time.sleep(0.3)
        self.next_id = 0
        self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "bmcp", "version": "0.1"}},
        )
        self.notify("notifications/initialized")

    def _send(self, msg: dict) -> None:
        self.p.stdin.write((json.dumps(msg) + "\r\n").encode())
        self.p.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        rid = self.next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("MCP server closed the connection")
            line = line.strip()
            if not line.startswith(b"{"):
                continue
            msg = json.loads(line)
            if msg.get("id") == rid and ("result" in msg or "error" in msg):
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]

    def call(self, tool: str, args: dict) -> dict:
        return self.request("tools/call", {"name": tool, "arguments": args})

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def show(result: dict) -> int:
    for item in result.get("content", []):
        if item.get("type") == "text":
            print(item["text"])
        elif item.get("type") == "image":
            OUT.mkdir(parents=True, exist_ok=True)
            ext = item.get("mimeType", "image/png").split("/")[-1]
            path = OUT / f"image_{int(time.time() * 1000)}.{ext}"
            path.write_bytes(base64.b64decode(item["data"]))
            print(f"[image] {path}")
        else:
            print(json.dumps(item)[:2000])
    return 1 if result.get("isError") else 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    c = Client()
    try:
        mode = sys.argv[1]
        if mode == "list":
            for t in c.request("tools/list")["tools"]:
                props = t.get("inputSchema", {}).get("properties", {})
                print(f"{t['name']}({', '.join(props)})\n    {(t.get('description') or '').strip().splitlines()[0][:150]}")
            return 0
        if mode == "call":
            return show(c.call(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
        if mode == "code":
            arg_name = os.environ.get("BMCP_CODE_ARG", "code")
            return show(c.call(os.environ.get("BMCP_CODE_TOOL", "execute_blender_code"), {arg_name: Path(sys.argv[2]).read_text()}))
        print(__doc__)
        return 2
    finally:
        c.close()


if __name__ == "__main__":
    sys.exit(main())
