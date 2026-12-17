"""HTTP API.

  POST /v1/detect                 image -> detections + explanation + decision id (sync)
  GET  /v1/decisions/{id}         one past decision
  GET  /v1/decisions/{id}/overlay heatmap + boxes PNG for that decision
  GET  /v1/decisions              search: ?flagged=&model_version=&since=&limit=
  POST /v1/jobs/video             video -> 202 + job id (async)
  GET  /v1/jobs/{id}              job status / progress / per-frame decision ids
  GET  /v1/audit/verify           re-check the hash chain
  GET  /v1/model, /healthz        model version, liveness
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from app.core.detector import Explainer, detections_to_dict, render_overlay
from app.jobs import VideoWorker
from app.security import BUCKET, require_key
from app.storage.audit import AuditLog
from app.storage.blobs import LocalBlobStore

logging.basicConfig(level=logging.INFO)

DATA_DIR = os.getenv("DATA_DIR", "/data" if os.path.isdir("/data") else "./data")
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_MB", "8")) << 20
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_MP", "25")) * 1_000_000
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_MB", "50")) << 20
MAX_VIDEO_SECONDS = float(os.getenv("MAX_VIDEO_SECONDS", "60"))
MAX_QUEUE = int(os.getenv("MAX_QUEUE", "5"))
VIDEO_COST = 10   # a video job spends 10 rate-limit tokens


class Service:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.audit = AuditLog(os.path.join(DATA_DIR, "audit.db"))
        self.blobs = LocalBlobStore(os.path.join(DATA_DIR, "blobs"))
        self.explainer = Explainer()
        self._infer_lock = threading.Lock()   # one inference at a time on CPU
        self.worker = VideoWorker(self)

    def explain_and_log(self, image_bgr: np.ndarray, *, api_key_id: str,
                        source: str, raw: bytes | None = None) -> dict:
        if raw is None:
            ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            raw = buf.tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        in_key = f"inputs/{sha}.img"
        if not self.blobs.exists(in_key):          # content-addressed, deduped
            self.blobs.put(in_key, raw)
        with self._infer_lock:
            dets, cam = self.explainer.run(image_bgr)
        overlay = render_overlay(image_bgr, cam, dets)
        ok, png = cv2.imencode(".png", overlay)
        ov_key = self.blobs.put(f"overlays/{sha}_{int(time.time()*1000)}.png", png.tobytes())
        return self.audit.append(
            api_key_id=api_key_id, source=source, input_sha256=sha,
            model_version=self.explainer.model_version,
            detections=detections_to_dict(dets), overlay_key=ov_key)


svc: Service | None = None


@asynccontextmanager
async def lifespan(_app):
    global svc
    svc = Service()          # load model once, before taking traffic
    svc.worker.start()
    yield


app = FastAPI(title="Explainable Perception API", version="0.1.0", lifespan=lifespan)


async def _read_capped(f: UploadFile, cap: int) -> bytes:
    data = await f.read(cap + 1)
    if len(data) > cap:
        raise HTTPException(413, f"file larger than {cap >> 20} MB")
    if not data:
        raise HTTPException(400, "empty file")
    return data


@app.get("/healthz")
def healthz():
    return {"ok": svc is not None, "queue_depth": svc.worker.depth() if svc else None}


@app.get("/v1/model")
def model_info(_: str = Depends(require_key)):
    return {"model_version": svc.explainer.model_version,
            "explanation": "multi-scale EigenCAM over YOLO neck (P3,P4,P5)"}


@app.post("/v1/detect")
async def detect(file: UploadFile = File(...), key: str = Depends(require_key)):
    raw = await _read_capped(file, MAX_IMAGE_BYTES)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:                                # trust bytes, not the filename
        raise HTTPException(415, "not a decodable image (jpeg/png/webp/bmp)")
    if img.shape[0] * img.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "image has too many pixels")
    dec = await run_in_threadpool(svc.explain_and_log, img, api_key_id=key,
                                  source="image", raw=raw)
    return JSONResponse(dec)


@app.get("/v1/decisions/{decision_id}")
def get_decision(decision_id: str, key: str = Depends(require_key)):
    d = svc.audit.get(decision_id, key)
    if not d:
        raise HTTPException(404, "decision not found")
    return d


@app.get("/v1/decisions/{decision_id}/overlay")
def get_overlay(decision_id: str, key: str = Depends(require_key)):
    d = svc.audit.get(decision_id, key)
    if not d or not d["overlay_key"] or not svc.blobs.exists(d["overlay_key"]):
        raise HTTPException(404, "overlay not found")
    return FileResponse(svc.blobs.path(d["overlay_key"]), media_type="image/png")


@app.get("/v1/decisions")
def search(key: str = Depends(require_key), flagged: bool | None = None,
           model_version: str | None = None, since: float | None = None,
           limit: int = Query(50, ge=1, le=500)):
    return {"items": svc.audit.search(key, flagged=flagged,
                                      model_version=model_version,
                                      since=since, limit=limit)}


@app.post("/v1/jobs/video", status_code=202)
async def submit_video(file: UploadFile = File(...), key: str = Depends(require_key)):
    if svc.worker.depth() >= MAX_QUEUE:
        raise HTTPException(503, "video queue full, try again shortly",
                            headers={"Retry-After": "30"})
    if not BUCKET.take(key, VIDEO_COST - 1):       # dependency already took 1
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "30"})
    raw = await _read_capped(file, MAX_VIDEO_BYTES)
    sha = hashlib.sha256(raw).hexdigest()
    in_key = svc.blobs.put(f"videos/{sha}.vid", raw)
    cap = cv2.VideoCapture(svc.blobs.path(in_key))
    ok = cap.isOpened() and cap.read()[0]
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if not ok:
        raise HTTPException(415, "not a decodable video (mp4/avi/mov)")
    if fps and frames / fps > MAX_VIDEO_SECONDS:
        raise HTTPException(413, f"video longer than {MAX_VIDEO_SECONDS:.0f}s")
    jid = svc.audit.create_job(key, in_key)
    svc.worker.enqueue(jid)
    return {"job_id": jid, "status": "queued", "poll": f"/v1/jobs/{jid}"}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, key: str = Depends(require_key)):
    j = svc.audit.get_job(job_id, key)
    if not j:
        raise HTTPException(404, "job not found")
    j.pop("input_key", None)
    return j


@app.get("/v1/audit/verify")
def verify(_: str = Depends(require_key)):
    return svc.audit.verify_chain()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html")) as f:
        html = f.read()
    return html.replace("__DEMO_KEY__", os.getenv("DEMO_KEY", ""))
