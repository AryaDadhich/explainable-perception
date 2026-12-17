import sqlite3

import pytest

from app.storage.audit import AuditLog


def _log(tmp_path):
    return AuditLog(str(tmp_path / "a.db"))


def _add(log, n=3):
    return [log.append(api_key_id="k", source="image", input_sha256=f"{i:064x}",
                       model_version="m@1", detections=[{"label": "car", "flags": []}],
                       overlay_key=None) for i in range(n)]


def test_chain_verifies(tmp_path):
    log = _log(tmp_path); _add(log)
    assert log.verify_chain() == {"ok": True, "checked": 3, "head": log.search("k", limit=1)[0]["row_hash"]}


def test_update_and_delete_rejected(tmp_path):
    log = _log(tmp_path); _add(log)
    c = sqlite3.connect(log.path)
    for sql in ("UPDATE decisions SET flagged=1", "DELETE FROM decisions"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            c.execute(sql)


def test_tampering_detected(tmp_path):
    log = _log(tmp_path); rows = _add(log)
    c = sqlite3.connect(log.path)
    c.execute("DROP TRIGGER no_update")
    c.execute("UPDATE decisions SET detections='[]' WHERE id=?", (rows[1]["id"],)); c.commit()
    assert log.verify_chain()["broken_at"] == rows[1]["id"]


def test_decisions_scoped_to_key(tmp_path):
    log = _log(tmp_path); rows = _add(log, 1)
    assert log.get(rows[0]["id"], "k") and log.get(rows[0]["id"], "other") is None
