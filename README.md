# Explainable Perception API

Object detection that shows **why**. Every detection comes back with a saliency
heatmap, an uncertainty flag, and a tamper-evident audit record that ties the
decision to the exact input and model weights that produced it.

Built as a small, deployable take on one question: *if a perception system has
to justify its decisions to a regulator, what does the serving system around
the model need to look like?*

**Live demo:** `<cloud-run-url>` (first request after idle takes ~15 s while the container starts)

---

## What it does

| Request | Returns |
|---|---|
| `POST /v1/detect` (image) | boxes, labels, confidence, per-object *focus* score, flags, decision id: synchronous, ~150 ms on CPU |
| `POST /v1/jobs/video` (video) | `202` + job id: the video is sampled at 2 fps and processed in the background |
| `GET /v1/jobs/{id}` | status, progress, and a decision id for every analysed frame |
| `GET /v1/decisions/{id}` | any past decision, exactly as it was made |
| `GET /v1/decisions/{id}/overlay` | heatmap + boxes image for that decision |
| `GET /v1/decisions?flagged=true&model_version=…` | search the audit log |
| `GET /v1/audit/verify` | re-walks the hash chain and reports the first broken record, if any |

**Flags:** `low_confidence` (score < 0.5) and `low_focus` (the model's
attention barely overlaps the box it drew: the detection may be driven by
context rather than the object).

---

## Architecture

```mermaid
flowchart LR
    U[Client / Web UI] -->|X-API-Key| GW[FastAPI<br/>auth · rate limit · validation]
    GW -->|image: sync| INF
    GW -->|video: enqueue| Q[(Job queue<br/>in-process)]
    Q --> W[Video worker<br/>sample 2 fps] --> INF
    subgraph INF[Inference · one model, one lock]
        Y[YOLO11n] -->|hooks on P3/P4/P5| C[Multi-scale EigenCAM]
        C --> F[Per-box focus + flags]
    end
    INF --> B[(Blob store<br/>inputs · overlays · videos)]
    INF --> A[(Audit log · SQLite<br/>append-only, hash-chained)]
    GW -->|reads| A
    GW -->|reads| B
```

**Life of an image request**

1. Key checked (constant-time compare), token bucket charged, bytes size-capped while reading.
2. Bytes decoded with OpenCV: the file's contents decide if it's an image, not its name or MIME type.
3. Original bytes stored once, keyed by SHA-256 (content-addressed, so re-uploads dedupe).
4. One forward pass. Forward hooks capture the P3/P4/P5 neck activations during the *same* pass, so explanation adds no second inference.
5. EigenCAM per scale → averaged → mapped back through the letterbox to original pixels.
6. Per box: share of saliency inside it, normalised by box area → `focus`; flags applied.
7. Decision appended to the audit log with `prev_hash` and `row_hash`; response returned.

---

## Design decisions

**Explanation: EigenCAM, not Grad-CAM.** EigenCAM needs no gradients and no
class target: it takes the first principal component of a layer's
activations. That means it runs inside the normal inference pass (no
backward pass, no extra latency) and works with YOLO's fused detection head,
where gradients for a single box are awkward to define. The cost is that it
explains *what the network attends to in the image*, not *why this specific
box got this specific class*: see Limitations.

**Multi-scale.** A single neck layer missed objects: the coarse P5 map only
lit up large ones. YOLO detects small/medium/large objects at P3/P4/P5, so
averaging all three gives every detection some coverage.

**Audit log: append-only and hash-chained.** Two layers. SQLite triggers
reject `UPDATE`/`DELETE`, so no code path (or careless query) can rewrite
history. And because someone with file access could drop the triggers, each
row stores `sha256(prev_hash + row)`; `/v1/audit/verify` recomputes the chain
and names the first record that doesn't match. Each record carries the input's
hash and the model version (weights filename + weights hash), so a decision
can be traced back to exactly what produced it, even after the model changes.

**Model version from the weights hash.** A filename can be reused; a hash
can't. The weights are baked into the Docker image, so one image = one model
version.

**Images sync, videos async.** An image takes ~150 ms: a background job
would only add polling. A 60 s video takes several seconds to minutes, longer
than an HTTP request should stay open, so it returns `202` and a job id.

**In-process queue, not Redis/Celery.** On one CPU container only one inference
can run at a time anyway, so an external broker adds a service to run without
adding throughput. Job state lives in SQLite, not in the queue: on restart,
unfinished jobs are re-enqueued. The queue sits behind `enqueue()` so it can
be swapped for SQS/Redis when there's more than one worker.

**Backpressure.** Max 5 queued videos (`503` + `Retry-After` beyond that),
video jobs cost 10 rate-limit tokens, caps on file size (8 MB image, 50 MB
video), pixel count (25 MP) and duration (60 s). The cheapest request to
reject is the one that never reaches the model.

**Auth.** API keys from a deployment secret. Only the key's *name* is
written to the audit log. Decisions are scoped per key: one key can't read
another's. The public demo key has its own, tighter limit (20 req/min).

**Hosting: Google Cloud Run, configured around the design's constraints.**
The same Docker image runs anywhere; the Cloud Run flags are what make it correct:

- `--max-instances 1`: the audit log is SQLite and the job queue lives in
  process, so a second instance would have its own log and its own queue.
  One instance is the honest limit of this design (see Limitations).
- `--no-cpu-throttling`: by default Cloud Run throttles CPU between requests.
  Video jobs keep working *after* the `202` is returned, so the worker needs
  CPU when no request is in flight.
- `--min-instances 0`: scales to zero when idle, so a demo costs nothing.
  The trade-off is a ~15 s cold start.
- `--cpu 1 --memory 2Gi`: YOLO11n runs ~150-300 ms per image on one vCPU, and
  Cloud Run's disk is in-memory, so stored uploads count against RAM.

YOLO11n is small enough that a GPU isn't needed.

---

## Limitations (and what I'd do next)

- **EigenCAM is image-level, not class-specific.** `focus` is a heuristic for
  "does the model's attention overlap this box". Next step: D-RISE
  (perturbation-based, explains each box individually) for offline audits,
  where latency doesn't matter.
- **Storage is ephemeral.** Cloud Run's filesystem lives in memory and is
  lost when the instance scales to zero, so the audit DB resets after idle. Production: Postgres
  or DynamoDB for the log, S3 with object lock for blobs, and periodically
  anchoring the chain head somewhere external so even a full rewrite is
  detectable.
- **One worker, in-memory rate limits.** Scaling out means a shared queue and
  a shared rate-limit store (Redis).
- **Pretrained COCO model.** Not trained on driving data. Fine-tuning on
  BDD100K would be the obvious next step for real road scenes.

---

## Run locally

```bash
pip install -r requirements.txt
API_KEYS="me:sk_local" DEMO_KEY="demo" uvicorn app.main:app --port 7860
# open http://localhost:7860

curl -H "X-API-Key: sk_local" -F file=@street.jpg localhost:7860/v1/detect
pytest -q
```

## Deploy to Google Cloud Run

From [Cloud Shell](https://shell.cloud.google.com) (nothing to install):

```bash
git clone https://github.com/AryaDadhich/explainable-perception && cd explainable-perception
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy explainable-perception --source . --region europe-west1 \
  --allow-unauthenticated --max-instances 1 --min-instances 0 \
  --no-cpu-throttling --cpu 1 --memory 2Gi --concurrency 8 --timeout 300 \
  --set-env-vars "API_KEYS=me:$(openssl rand -hex 16),DEMO_KEY=demo-$(openssl rand -hex 4)"
```

`--allow-unauthenticated` only opens the URL; the API itself still requires
an `X-API-Key`. In production the keys would live in Secret Manager
(`--set-secrets`) instead of environment variables.

## Layout

```
app/
  core/detector.py   YOLO + multi-scale EigenCAM + focus/flags
  storage/audit.py   append-only hash-chained log + job table
  storage/blobs.py   content-addressed blob store (swap for S3)
  jobs.py            background video worker with crash recovery
  security.py        API keys + token-bucket rate limiting
  main.py            HTTP API
  static/index.html  demo UI
tests/               audit-log integrity tests
```
