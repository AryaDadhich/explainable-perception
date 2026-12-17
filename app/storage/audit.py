"""Append-only, hash-chained audit log in SQLite.

Guarantees:
  * No code path updates or deletes a decision, and SQLite triggers reject
    UPDATE/DELETE on the table, so even a direct SQL edit fails loudly.
  * Each row stores sha256(prev_hash + canonical JSON of the row). Editing or
    removing any row (e.g. by rewriting the DB file) breaks the chain, which
    verify_chain() detects.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid

GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    id             TEXT UNIQUE NOT NULL,
    created_at     REAL NOT NULL,
    api_key_id     TEXT NOT NULL,
    source         TEXT NOT NULL,          -- 'image' or 'video:<job_id>#<frame>'
    input_sha256   TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    detections     TEXT NOT NULL,          -- JSON
    overlay_key    TEXT,
    flagged        INTEGER NOT NULL,       -- any detection flagged
    prev_hash      TEXT NOT NULL,
    row_hash       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_dec_model ON decisions(model_version);
CREATE INDEX IF NOT EXISTS ix_dec_time ON decisions(created_at);
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON decisions
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON decisions
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;

CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    created_at  REAL NOT NULL,
    api_key_id  TEXT NOT NULL,
    status      TEXT NOT NULL,             -- queued|running|done|failed
    input_key   TEXT NOT NULL,
    progress    REAL NOT NULL DEFAULT 0,
    result      TEXT,                      -- JSON summary
    error       TEXT
);
"""

HASHED_FIELDS = ("id", "created_at", "api_key_id", "source", "input_sha256",
                 "model_version", "detections", "overlay_key", "flagged")


def _row_hash(prev_hash: str, row: dict) -> str:
    body = json.dumps({k: row[k] for k in HASHED_FIELDS}, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256((prev_hash + body).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()   # serialises appends so the chain is linear
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c

    # ---- decisions -----------------------------------------------------
    def append(self, *, api_key_id: str, source: str, input_sha256: str,
               model_version: str, detections: list[dict],
               overlay_key: str | None) -> dict:
        row = {
            "id": "dec_" + uuid.uuid4().hex[:16],
            "created_at": round(time.time(), 3),
            "api_key_id": api_key_id,
            "source": source,
            "input_sha256": input_sha256,
            "model_version": model_version,
            "detections": json.dumps(detections, separators=(",", ":")),
            "overlay_key": overlay_key,
            "flagged": int(any(d.get("flags") for d in detections)),
        }
        with self._lock, self._conn() as c:
            last = c.execute("SELECT row_hash FROM decisions ORDER BY seq DESC LIMIT 1").fetchone()
            row["prev_hash"] = last["row_hash"] if last else GENESIS
            row["row_hash"] = _row_hash(row["prev_hash"], row)
            cols = ",".join(row)
            c.execute(f"INSERT INTO decisions ({cols}) VALUES ({','.join('?' * len(row))})",
                      tuple(row.values()))
        return self._public(row)

    def get(self, decision_id: str, api_key_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM decisions WHERE id=? AND api_key_id=?",
                          (decision_id, api_key_id)).fetchone()
        return self._public(dict(r)) if r else None

    def search(self, api_key_id: str, *, model_version: str | None = None,
               flagged: bool | None = None, since: float | None = None,
               limit: int = 50) -> list[dict]:
        q, args = "SELECT * FROM decisions WHERE api_key_id=?", [api_key_id]
        if model_version:
            q += " AND model_version=?"; args.append(model_version)
        if flagged is not None:
            q += " AND flagged=?"; args.append(int(flagged))
        if since is not None:
            q += " AND created_at>=?"; args.append(since)
        q += " ORDER BY seq DESC LIMIT ?"; args.append(max(1, min(limit, 500)))
        with self._conn() as c:
            return [self._public(dict(r)) for r in c.execute(q, args)]

    def verify_chain(self) -> dict:
        prev, n = GENESIS, 0
        with self._conn() as c:
            for r in c.execute("SELECT * FROM decisions ORDER BY seq"):
                r = dict(r)
                if r["prev_hash"] != prev or _row_hash(prev, r) != r["row_hash"]:
                    return {"ok": False, "broken_at": r["id"], "checked": n}
                prev, n = r["row_hash"], n + 1
        return {"ok": True, "checked": n, "head": prev}

    @staticmethod
    def _public(r: dict) -> dict:
        r = dict(r)
        r.pop("seq", None)
        r["detections"] = json.loads(r["detections"])
        r["flagged"] = bool(r["flagged"])
        return r

    # ---- jobs (mutable by design: they are work items, not evidence) ----
    def create_job(self, api_key_id: str, input_key: str) -> str:
        jid = "job_" + uuid.uuid4().hex[:16]
        with self._conn() as c:
            c.execute("INSERT INTO jobs (id, created_at, api_key_id, status, input_key)"
                      " VALUES (?,?,?,?,?)", (jid, time.time(), api_key_id, "queued", input_key))
        return jid

    def update_job(self, jid: str, **fields) -> None:
        if "result" in fields and not isinstance(fields["result"], str):
            fields["result"] = json.dumps(fields["result"])
        sets = ",".join(f"{k}=?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), jid))

    def get_job(self, jid: str, api_key_id: str | None = None) -> dict | None:
        q, args = "SELECT * FROM jobs WHERE id=?", [jid]
        if api_key_id is not None:
            q += " AND api_key_id=?"; args.append(api_key_id)
        with self._conn() as c:
            r = c.execute(q, args).fetchone()
        if not r:
            return None
        r = dict(r)
        r["result"] = json.loads(r["result"]) if r["result"] else None
        return r

    def queued_jobs(self) -> list[str]:
        with self._conn() as c:
            return [r["id"] for r in c.execute(
                "SELECT id FROM jobs WHERE status IN ('queued','running') ORDER BY created_at")]
