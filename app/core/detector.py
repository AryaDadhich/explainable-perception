"""Detection + explanation core.

Pipeline for one image:
  1. YOLO forward pass -> boxes, labels, confidences.
  2. EigenCAM on a neck feature map (captured with a forward hook during the
     same pass, so explanation costs no extra inference): project activations
     onto their first principal component -> one saliency map per image.
  3. Per-object explanation: how much of the saliency mass falls inside each
     box ("focus") and whether the model is uncertain about it.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, asdict

import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODEL_NAME = os.getenv("MODEL_NAME", "yolo11n.pt")
CONF_MIN = float(os.getenv("CONF_MIN", "0.25"))      # below this: not reported
UNCERTAIN_BELOW = float(os.getenv("UNCERTAIN_BELOW", "0.5"))
LOW_FOCUS_BELOW = float(os.getenv("LOW_FOCUS_BELOW", "0.15"))
CAM_LAYERS = [int(x) for x in os.getenv("CAM_LAYERS", "16,19,22").split(",")]  # YOLO11 neck outputs P3,P4,P5


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Detection:
    label: str
    confidence: float
    box: list[float]            # x1, y1, x2, y2 in pixels
    focus: float                # share of saliency mass inside the box (0..1)
    flags: list[str]            # e.g. ["low_confidence", "low_focus"]


class Explainer:
    def __init__(self, model_name: str = MODEL_NAME):
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.yolo = YOLO(model_name)
        self.model_name = os.path.basename(model_name)
        # Model version = name + hash of weights, so audit records stay
        # traceable to the exact weights even if the file is swapped.
        weights = getattr(self.yolo, "ckpt_path", None) or model_name
        digest = _file_sha256(weights)[:12] if os.path.exists(weights) else "unknown"
        self.model_version = f"{self.model_name}@{digest}"
        self._acts: list = []
        self._in_hw = None
        # The predictor builds its own (fused) copy of the network on first
        # call, so warm up once, then attach hooks to that copy.
        self.yolo(np.zeros((64, 64, 3), np.uint8), verbose=False)
        net = self.yolo.predictor.model.model.model
        for i in CAM_LAYERS:
            net[i].register_forward_hook(self._hook)
        # Record the real (letterboxed) input size the network saw.
        net[0].register_forward_pre_hook(
            lambda _m, inp: setattr(self, "_in_hw", tuple(inp[0].shape[-2:])))

    def _hook(self, _m, _i, out):
        t = out[0] if isinstance(out, (list, tuple)) else out
        self._acts.append(t.detach())

    @staticmethod
    def _eigencam(acts: torch.Tensor) -> np.ndarray:
        """acts: (1, C, H, W) -> (H, W) saliency in [0, 1]."""
        a = acts[0].float()
        c, h, w = a.shape
        flat = a.reshape(c, -1).T                      # (HW, C)
        flat = flat - flat.mean(dim=0, keepdim=True)
        _, _, v = torch.linalg.svd(flat, full_matrices=False)
        cam = (flat @ v[0]).reshape(h, w)
        # SVD sign is arbitrary: pick the sign where activation is positive.
        if cam.max() < -cam.min():
            cam = -cam
        cam = cam.clamp(min=0)
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()

    def run(self, image_bgr: np.ndarray) -> tuple[list[Detection], np.ndarray]:
        """Returns detections and a full-resolution saliency map (H, W) in [0,1]."""
        self._acts = []
        res = self.yolo(image_bgr, conf=CONF_MIN, verbose=False)[0]
        h, w = image_bgr.shape[:2]
        if len(self._acts) != len(CAM_LAYERS):
            raise RuntimeError("feature hooks did not fire")
        # Multi-scale EigenCAM: one map per neck scale (small/medium/large
        # objects), upsampled to the finest grid and averaged.
        maps = [self._eigencam(a) for a in self._acts]
        gh, gw = max(m.shape for m in maps)
        cam_small = np.mean([cv2.resize(m, (gw, gh)) for m in maps], axis=0)
        cam_small = cam_small / (cam_small.max() + 1e-8)
        # The network sees a letterboxed square; map the CAM back to the
        # original image by undoing the letterbox padding.
        cam = self._unletterbox(cam_small, res.orig_shape, imgsz=self._in_hw)
        total = float(cam.sum()) + 1e-8

        dets: list[Detection] = []
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(),
                                    res.boxes.conf.tolist(),
                                    res.boxes.cls.tolist()):
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            inside = float(cam[y1:y2, x1:x2].sum())
            area_share = max(1, (x2 - x1) * (y2 - y1)) / (w * h)
            # Normalise by box area so small objects aren't always "low focus":
            # focus = 1 means the box holds as much saliency as an equally
            # sized hottest region could; we use a simple density ratio.
            density = (inside / total) / area_share
            focus = float(min(1.0, density / 4.0))
            flags = []
            if conf < UNCERTAIN_BELOW:
                flags.append("low_confidence")
            if focus < LOW_FOCUS_BELOW:
                flags.append("low_focus")
            dets.append(Detection(res.names[int(cls)], round(conf, 4),
                                  [round(v, 1) for v in xyxy], round(focus, 3), flags))
        return dets, cam

    @staticmethod
    def _unletterbox(cam_small: np.ndarray, orig_shape, imgsz) -> np.ndarray:
        H, W = imgsz
        h, w = orig_shape
        cam_in = cv2.resize(cam_small, (W, H), interpolation=cv2.INTER_LINEAR)
        r = min(H / h, W / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (H - nh) // 2, (W - nw) // 2
        crop = cam_in[top:top + nh, left:left + nw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def render_overlay(image_bgr: np.ndarray, cam: np.ndarray,
                   dets: list[Detection]) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(image_bgr, 0.55, heat, 0.45, 0)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = (0, 0, 255) if d.flags else (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        tag = f"{d.label} {d.confidence:.2f} f={d.focus:.2f}"
        cv2.putText(out, tag, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return out


def detections_to_dict(dets: list[Detection]) -> list[dict]:
    return [asdict(d) for d in dets]
