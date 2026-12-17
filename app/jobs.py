"""Background worker for video jobs.

One worker thread pulls job ids from an in-process queue. Job state lives in
SQLite, not in the queue, so on restart any job still 'queued' or 'running'
is re-enqueued and processed again (decisions it already wrote stay in the
log; reruns add new, separately-traceable decisions).

Why not Redis/Celery: a single free CPU container can only run one inference
at a time anyway, so an external broker adds moving parts without adding
throughput. The queue sits behind enqueue()/worker so it can be swapped.
"""
from __future__ import annotations

import collections
import logging
import os
import queue
import threading
import traceback

import cv2

log = logging.getLogger("jobs")

SAMPLE_FPS = float(os.getenv("VIDEO_SAMPLE_FPS", "2"))
MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "120"))


class VideoWorker:
    def __init__(self, service):
        self.svc = service              # gives access to explain_and_log + stores
        self.q: queue.Queue[str] = queue.Queue()
        self.t = threading.Thread(target=self._loop, daemon=True, name="video-worker")

    def start(self):
        for jid in self.svc.audit.queued_jobs():   # crash recovery
            self.q.put(jid)
        self.t.start()

    def enqueue(self, jid: str):
        self.q.put(jid)

    def depth(self) -> int:
        return self.q.qsize()

    def _loop(self):
        while True:
            jid = self.q.get()
            try:
                self._run(jid)
            except Exception as e:      # a bad job must not kill the worker
                log.error("job %s failed: %s", jid, traceback.format_exc())
                self.svc.audit.update_job(jid, status="failed", error=str(e)[:500])
            finally:
                self.q.task_done()

    def _run(self, jid: str):
        job = self.svc.audit.get_job(jid)
        if not job or job["status"] == "done":
            return
        self.svc.audit.update_job(jid, status="running", progress=0.0)
        cap = cv2.VideoCapture(self.svc.blobs.path(job["input_key"]))
        if not cap.isOpened():
            raise ValueError("could not decode video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / SAMPLE_FPS)))
        planned = min(MAX_FRAMES, (total // step) + 1) if total else MAX_FRAMES

        frames, labels, flagged = [], collections.Counter(), 0
        idx = 0
        while len(frames) < MAX_FRAMES:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                dec = self.svc.explain_and_log(
                    frame, api_key_id=job["api_key_id"],
                    source=f"video:{jid}#{idx}")
                frames.append({"frame": idx, "t": round(idx / fps, 2),
                               "decision_id": dec["id"], "flagged": dec["flagged"],
                               "n": len(dec["detections"])})
                labels.update(d["label"] for d in dec["detections"])
                flagged += dec["flagged"]
                self.svc.audit.update_job(jid, progress=round(len(frames) / planned, 3))
            idx += 1
        cap.release()
        self.svc.audit.update_job(jid, status="done", progress=1.0, result={
            "frames_analyzed": len(frames), "frames_flagged": flagged,
            "sample_fps": SAMPLE_FPS, "label_counts": dict(labels),
            "frames": frames})
