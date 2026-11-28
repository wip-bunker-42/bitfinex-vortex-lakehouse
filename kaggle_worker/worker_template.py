"""Self-contained Kaggle CPU batch worker using only Python stdlib and pyarrow."""

from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bfx_lakehouse.liquidation_pages import LiquidationPages

CHUNKS_JSON = "__CHUNKS_JSON__"
ATTEMPT_ID = "__ATTEMPT_ID__"
BASE_URL = "https://api-pub.bitfinex.com"
MAX_RUNTIME_SECONDS = 25 * 60
RATES_PER_MIN = {
    "candles": 26.0,
    "stats1": 12.0,
    "funding_stats": 12.0,
    "liquidations": 2.6,
}


class BucketBlocked(Exception):
    """Raised on first 429 for an endpoint bucket."""


class RotateIP(Exception):
    """Raised when a second bucket also gets 429 on this container IP."""


class TimeLimitReached(Exception):
    """Raised mid-pagination when MAX_RUNTIME_SECONDS is reached so partial pages save."""


def _group(bucket: str) -> str:
    return "stats_group" if bucket in {"stats1", "funding_stats"} else bucket


def _is_rate_limit(status_code: int, body_text: str) -> bool:
    if status_code == 429:
        return True
    try:
        parsed = json.loads(body_text)
    except json.JSONDecodeError:
        return status_code >= 400 and body_text.strip().lower() in {
            "err_rate_limit", "ratelimit: error",
        }
    if isinstance(parsed, list) and parsed and parsed[0] == "error":
        code = str(parsed[1]) if len(parsed) > 1 else ""
        msg = str(parsed[2]).lower() if len(parsed) > 2 else ""
        return code == "11010" or "err_rate_limit" in msg or "ratelimit" in msg
    return isinstance(parsed, dict) and parsed.get("error") == "ERR_RATE_LIMIT"


class PacedSession:
    """Minimal Bitfinex REST client with per-group pacing and fast IP-rotation exit."""

    def __init__(self) -> None:
        self.last_at: dict[str, float] = {}
        self.blocked_groups: set[str] = set()

    def _http_get(self, url: str) -> tuple[int, str]:
        req = urllib.request.Request(url, headers={"User-Agent": "bfx-kaggle-worker/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return int(resp.status), resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return int(err.code), err.read().decode("utf-8", errors="replace")

    def get_json(self, bucket: str, path: str, params: dict | None = None) -> list:
        grp = _group(bucket)
        if grp in self.blocked_groups:
            raise BucketBlocked(bucket)

        rpm = RATES_PER_MIN[bucket]
        min_dt = 60.0 / rpm
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{BASE_URL}{path}{qs}"

        for attempt in range(4):
            now = time.monotonic()
            prev = self.last_at.get(grp)
            if prev is not None:
                wait = (prev + min_dt) - now
                if wait > 0:
                    time.sleep(wait + wait * 0.08 * random.random())
            self.last_at[grp] = time.monotonic()

            try:
                status_code, body = self._http_get(url)
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt >= 3:
                    raise
                time.sleep(min(8.0, 2**attempt))
                continue

            if _is_rate_limit(status_code, body):
                had_other = bool(self.blocked_groups - {grp})
                self.blocked_groups.add(grp)
                if had_other:
                    raise RotateIP(f"multi-bucket 429 on {bucket}")
                raise BucketBlocked(bucket)

            if status_code >= 500:
                if attempt >= 3:
                    raise RuntimeError(f"Bitfinex server HTTP {status_code}: {body[:200]}")
                time.sleep(min(8.0, 2**attempt))
                continue

            if status_code >= 400:
                raise RuntimeError(f"Bitfinex client HTTP {status_code}: {body[:200]}")

            parsed = json.loads(body)
            if isinstance(parsed, list) and parsed and parsed[0] == "error":
                raise RuntimeError(f"Bitfinex API error on {path}: {parsed}")
            return parsed
        return []


def _endpoint_path(family: str, symbol: str, extra: str) -> str:
    if family == "candles":
        if extra:
            return f"/v2/candles/trade:1m:{symbol}:{extra}/hist"
        return f"/v2/candles/trade:1m:{symbol}/hist"
    if family == "stats1":
        if extra in {"long", "short"}:
            return f"/v2/stats1/pos.size:1m:{symbol}:{extra}/hist"
        if extra in {"funding.size", "credits.size"}:
            return f"/v2/stats1/{extra}:1m:{symbol}/hist"
        if extra.startswith("credits.sym:"):
            return f"/v2/stats1/credits.size.sym:1m:{symbol}:{extra.split(':', 1)[1]}/hist"
    if family == "funding_stats":
        return f"/v2/funding/stats/{symbol}/hist"
    if family == "liquidations":
        return "/v2/liquidations/hist"
    raise ValueError(f"Unsupported chunk: {family} {symbol} {extra}")


def _require_list_page(page: object, path: str) -> list:
    if not isinstance(page, list):
        raise ValueError(f"Expected list response from {path}, got {type(page).__name__}")
    return page


def _fetch_chunk(
    sess: PacedSession,
    chunk: dict,
    state: dict | None = None,
    deadline_monotonic: float | None = None,
    on_progress=None,
) -> tuple[list[list], list[int]]:
    fam = chunk["endpoint_family"]
    start_ms = int(chunk["start_ms"])
    end_ms = int(chunk["end_ms"])
    if start_ms >= end_ms:
        return [], []

    st = state if state is not None else {}
    rows: list[list] = st.setdefault("rows", [])
    overflow_ts: list[int] = st.setdefault("overflow_ts", [])
    default_cur = (end_ms - 1) if fam == "funding_stats" else start_ms
    if "cursor_ms" not in st:
        st["cursor_ms"] = default_cur

    path = _endpoint_path(fam, chunk["symbol"], chunk["extra"])
    if fam in {"candles", "stats1"}:
        cur = int(st["cursor_ms"])
        while cur < end_ms:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise TimeLimitReached(cur)
            page = _require_list_page(
                sess.get_json(
                    chunk["bucket"], path, {"sort": 1, "start": cur, "end": end_ms, "limit": 10000}
                ),
                path,
            )
            if not page:
                break
            rows.extend(r for r in page if cur <= int(r[0]) < end_ms)
            cur = max(cur + 1, max(int(r[0]) for r in page) + 1)
            st["cursor_ms"] = cur
            if on_progress:
                on_progress()
        return rows, []

    if fam == "funding_stats":
        cur_end = int(st["cursor_ms"])
        while cur_end >= start_ms:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise TimeLimitReached(cur_end)
            page = _require_list_page(
                sess.get_json("funding_stats", path, {"end": cur_end, "limit": 250}),
                path,
            )
            if not page:
                break
            rows.extend(r for r in page if start_ms <= int(r[0]) < end_ms)
            nxt = min(cur_end - 1, min(int(r[0]) for r in page) - 1)
            st["cursor_ms"] = nxt
            if on_progress:
                on_progress()
            if nxt < start_ms:
                break
            cur_end = nxt
        return rows, []

    # liquidations
    pages = LiquidationPages(int(st["cursor_ms"]), end_ms, 500, rows)
    while pages.cursor < end_ms:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeLimitReached(pages.cursor)
        raw = _require_list_page(
            sess.get_json(
                "liquidations",
                path,
                {"sort": 1, "start": pages.cursor, "end": end_ms, "limit": 500},
            ),
            path,
        )
        progress = pages.accept(raw)
        if progress is not None:
            batch, cur, overflow = progress
            rows.extend(batch)
            overflow_ts.extend(overflow)
            st["cursor_ms"] = cur
            if on_progress and (raw or batch):
                on_progress()
    return rows, sorted(set(overflow_ts))


def _write_partial_chunk(chunk: dict, state: dict, out_dir: Path) -> None:
    cid = chunk["chunk_id"]
    fam = chunk["endpoint_family"]
    rows = state.get("rows", [])
    ts_list = [int(r[2]) if fam == "liquidations" else int(r[0]) for r in rows]
    payloads = [json.dumps(r, separators=(",", ":")) for r in rows]
    tbl = pa.table(
        {
            "ts_ms": pa.array(ts_list, type=pa.int64()),
            "payload_json": pa.array(payloads, type=pa.string()),
        }
    )
    pq_path = out_dir / f"{cid}.part.parquet"
    pq.write_table(tbl, pq_path, compression="zstd")
    h = hashlib.sha256()
    with pq_path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    overflow_ts = sorted({int(x) for x in state.get("overflow_ts", [])})
    meta = {
        **chunk,
        "status": "PARTIAL",
        "cursor_ms": int(state["cursor_ms"]),
        "row_count": len(rows),
        "overflow_timestamps_ms": overflow_ts,
        "coverage_complete": False,
        "sha256": h.hexdigest(),
    }
    (out_dir / f"{cid}.part.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _write_chunk(
    chunk: dict,
    rows: list[list],
    overflow: list[int] | int,
    out_dir: Path,
) -> None:
    cid = chunk["chunk_id"]
    fam = chunk["endpoint_family"]
    ts_list = [int(r[2]) if fam == "liquidations" else int(r[0]) for r in rows]
    payloads = [json.dumps(r, separators=(",", ":")) for r in rows]
    tbl = pa.table(
        {
            "ts_ms": pa.array(ts_list, type=pa.int64()),
            "payload_json": pa.array(payloads, type=pa.string()),
        }
    )
    pq_path = out_dir / f"{cid}.parquet"
    pq.write_table(tbl, pq_path, compression="zstd")
    h = hashlib.sha256()
    with pq_path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    overflow_ts = sorted({int(x) for x in overflow}) if isinstance(overflow, list) else []
    overflow_cnt = len(overflow_ts) if isinstance(overflow, list) else int(overflow)
    meta = {
        **chunk,
        "status": "COMPLETE",
        "row_count": len(rows),
        "min_ts_ms": min(ts_list) if ts_list else None,
        "max_ts_ms": max(ts_list) if ts_list else None,
        "ms_overflow_warnings": overflow_cnt,
        "overflow_timestamps_ms": overflow_ts,
        "coverage_complete": overflow_cnt == 0,
        "sha256": h.hexdigest(),
    }
    (out_dir / f"{cid}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for sfx in (".part.parquet", ".part.meta.json"):
        p = out_dir / f"{cid}{sfx}"
        if p.exists():
            p.unlink()


def main() -> None:
    chunks = [] if CHUNKS_JSON.startswith("__CHUNKS") else json.loads(CHUNKS_JSON)
    out_dir = Path(".")
    sess = PacedSession()
    completed: list[str] = []
    outcome = "done"
    started = time.monotonic()
    deadline = started + MAX_RUNTIME_SECONDS
    chunk_states: dict[str, dict] = {}

    pending = list(chunks)
    try:
        while pending:
            if time.monotonic() >= deadline:
                outcome = "time_limit"
                break
            # Pick first chunk whose pacing group is not blocked
            picked_idx = next(
                (
                    i
                    for i, c in enumerate(pending)
                    if _group(c["bucket"]) not in sess.blocked_groups
                ),
                None,
            )
            if picked_idx is None:
                outcome = "rotate_ip"
                break
            chunk = pending.pop(picked_idx)
            cid = chunk["chunk_id"]
            st = chunk_states.setdefault(cid, {"rows": [], "overflow_ts": []})
            try:
                rows, overflow_ts = _fetch_chunk(
                    sess,
                    chunk,
                    state=st,
                    deadline_monotonic=deadline,
                    on_progress=lambda c=chunk, progress=st: _write_partial_chunk(
                        c, progress, out_dir
                    ),
                )
                _write_chunk(chunk, rows, overflow_ts, out_dir)
                completed.append(cid)
            except BucketBlocked:
                if st.get("rows") or (
                    chunk["endpoint_family"] != "funding_stats"
                    and int(st.get("cursor_ms", chunk["start_ms"])) > int(chunk["start_ms"])
                ):
                    _write_partial_chunk(chunk, st, out_dir)
                pending.insert(0, chunk)
                continue
            except TimeLimitReached:
                if st.get("rows") or (
                    chunk["endpoint_family"] != "funding_stats"
                    and int(st.get("cursor_ms", chunk["start_ms"])) > int(chunk["start_ms"])
                ):
                    _write_partial_chunk(chunk, st, out_dir)
                pending.insert(0, chunk)
                outcome = "time_limit"
                break
            except RotateIP:
                if st.get("rows") or (
                    chunk["endpoint_family"] != "funding_stats"
                    and int(st.get("cursor_ms", chunk["start_ms"])) > int(chunk["start_ms"])
                ):
                    _write_partial_chunk(chunk, st, out_dir)
                pending.insert(0, chunk)
                outcome = "rotate_ip"
                break
    except Exception:
        outcome = "error"
        raise
    finally:
        summary = {"outcome": outcome, "completed": completed, "remaining": len(pending)}
        if not ATTEMPT_ID.startswith("__"):
            summary["attempt_id"] = ATTEMPT_ID
        (out_dir / "worker_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
