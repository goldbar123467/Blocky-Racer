"""Asynchronous telemetry: ZSTD Parquet on disk, DuckDB (1 GB cap) for queries.

Writing (trainer process): rows are queued and a background thread writes them to
`data/parquet/{updates,episodes}/<run>-<part>.parquet` every few seconds, so the training
loop never waits on disk.

    tel = Telemetry()
    tel.log_update({...})                      # one row per PPO update
    tel.log_episodes(run, update, names, rows, seeds)
    tel.close()

Reading (any process, including while training runs): Parquet is the source of truth.

    con = connect()                            # in-memory DuckDB, views `updates`, `episodes`
    con.sql("select update, lap_time_s from updates where run = ? order by update", params=[run])
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "parquet"
FLUSH_SECONDS = 5.0


class Telemetry:
    def __init__(self, root: Path = PARQUET, flush_seconds: float = FLUSH_SECONDS):
        self.root, self.flush_seconds = Path(root), flush_seconds
        self._q: queue.Queue = queue.Queue()
        self._part = 0
        self._stamp = time.strftime("%Y%m%d-%H%M%S")
        self._thread = threading.Thread(target=self._run, name="telemetry", daemon=True)
        self._thread.start()

    def log_update(self, row: dict) -> None:
        self._q.put(("updates", dict(row, ts=time.time())))

    def log_episodes(self, run: str, update: int, names: list[str], rows: np.ndarray, seeds: list[int]) -> None:
        """rows: (k, len(names)) float array of episode summaries from RacerEnv.info."""
        self._q.put(("episodes", (run, update, names, np.asarray(rows), seeds, time.time())))

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=30)

    # ---- writer thread ---------------------------------------------------------------------
    def _run(self) -> None:
        updates: list[dict] = []
        episodes: list[pa.Table] = []
        last = time.time()
        while True:
            try:
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                item = ()
            if item is None or (time.time() - last >= self.flush_seconds and (updates or episodes)):
                self._flush(updates, episodes)
                updates, episodes, last = [], [], time.time()
            if item is None:
                return
            if not item:
                continue
            kind, payload = item
            if kind == "updates":
                updates.append(payload)
            else:
                run, update, names, rows, seeds, ts = payload
                cols = {"run": pa.array([run] * len(rows)), "update": pa.array([update] * len(rows), pa.int32()),
                        "ts": pa.array([ts] * len(rows), pa.float64())}
                for j, name in enumerate(names):
                    if name == "track_slot":
                        cols["seed"] = pa.array([seeds[int(s)] for s in rows[:, j]], pa.int64())
                    elif name in ("ep_return", "best_lap_s"):
                        cols[name] = pa.array(rows[:, j], pa.float32())
                    else:
                        cols[name] = pa.array(rows[:, j].astype(np.int32), pa.int32())
                episodes.append(pa.table(cols))

    def _flush(self, updates: list[dict], episodes: list[pa.Table]) -> None:
        self._part += 1
        name = f"{self._stamp}-{self._part:05d}.parquet"
        if updates:
            keys = list(updates[0])
            table = pa.table({k: pa.array([u.get(k) for u in updates]) for k in keys})
            self._write(table, self.root / "updates" / name)
        if episodes:
            self._write(pa.concat_tables(episodes), self.root / "episodes" / name)

    @staticmethod
    def _write(table: pa.Table, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.rename(path)  # readers only ever see complete files


def connect(root: Path = PARQUET):
    """In-memory DuckDB capped at 1 GB with views over the Parquet files."""
    import duckdb

    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=2")
    for name in ("updates", "episodes"):
        files = sorted((Path(root) / name).glob("*.parquet"))
        if files:
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{Path(root) / name}/*.parquet', union_by_name=true)")
        else:
            con.execute(f"CREATE VIEW {name} AS SELECT NULL::VARCHAR AS run, NULL::INTEGER AS update WHERE false")
    return con


def compact(root: Path = PARQUET) -> None:
    """Merge each table's many small part files into one (run when no trainer is writing)."""
    for name in ("updates", "episodes"):
        files = sorted((Path(root) / name).glob("*.parquet"))
        if len(files) < 2:
            continue
        table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
        Telemetry._write(table, Path(root) / name / f"compact-{time.strftime('%Y%m%d-%H%M%S')}.parquet")
        for f in files:
            f.unlink()
