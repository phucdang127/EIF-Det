#!/usr/bin/env python3
"""
End-to-End Experimental Flow:
  Best .pt Model Inference on TEST (704 images) -> Specimen-Level Smart Defect Archiver

Supports:
  - n30_singlescale_ema_fp16.pt / n24_fastconv_stripped.pt (FastConvFusionFP16)
  - n15b_wsoup.pt (LocalXAttnBFDFv3)
  - Modes: 2p_wbf | cascade_ultra_safe | 1p_softnms
  - Measures real inference latency, archiver queue overhead, and storage compression
    (Naive saving all views of defective specimens vs Smart Keyframe + Active-ROI + SQLite).

Example usage (Local RTX 3060 or Kaggle Tesla T4):
  python run_test_archiver_experiment.py \
      --weights /path/to/n24_fastconv_stripped.pt \
      --test-dir /path/to/drill_yolo_score/images/test \
      --out-dir ./archiver_exp_out \
      --mode cascade_ultra_safe \
      --save-conf 0.25 \
      --img-ext jpg \
      --make-strip
"""

import argparse
import json
import math
import os
import queue
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ==============================================================================
# 1. LOCKED PROJECT CONSTANTS & CLASS DEFINITIONS
# ==============================================================================
CLASS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]
ORIG_W, ORIG_H = 448, 448
ROI_X1, ROI_X2, ROI_Y1, ROI_Y2 = 128, 320, 0, 448
ROI_W, ROI_H = ROI_X2 - ROI_X1, ROI_Y2 - ROI_Y1  # 192 x 448
PAD_TOP, PAD_BOT = 16, 16
CANVAS_H, CANVAS_W = ROI_H + PAD_TOP + PAD_BOT, ROI_W  # 480 x 192

SCALES_HW = {
    "896": (896, 352),
    "1056": (1056, 416),
    "1152": (1152, 448),
}
CALIB_SIGMA = 0.30
SOFTNMS_SIGMA_1P = 0.20
CALIB_IOU_MAP = {1: 0.60, 2: 0.55, 3: 0.55, 4: 0.55, 5: 0.35}
WBF_WEIGHTS_2P = (1.15, 1.0)
CASCADE_ULTRA_SAFE = (0.04, 0.92)


# ==============================================================================
# 2. FILENAME PARSING, PARTNER PAIRING & ACTIVE-ROI PREPROCESSING
# ==============================================================================
def parse_ids(fname: str) -> Tuple[str, str, str, str]:
    """Parse (specimen_id, domain, capture_id, crop_id) from drill-bit filename."""
    stem = Path(fname).stem
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1), m.group(2).lower(), m.group(3), m.group(4)
    dom = "dark" if "_dark_" in stem.lower() or stem.lower().endswith("_dark") else "bright"
    parts = stem.split("_")
    sid = parts[0] if parts else stem
    return sid, dom, "0", "0"


def list_images(input_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def build_partner_map(file_list: Sequence[Path]) -> Dict[str, str]:
    by_key: Dict[Tuple[str, str, str], Dict[str, str]] = defaultdict(dict)
    for fp in file_list:
        sid, dom, cap, crop = parse_ids(fp.name)
        by_key[(sid, cap, crop)][dom] = str(fp)
    pmap: Dict[str, str] = {}
    for fp in file_list:
        sid, dom, cap, crop = parse_ids(fp.name)
        other = "dark" if dom == "bright" else "bright"
        pmap[str(fp)] = by_key[(sid, cap, crop)].get(other, str(fp))
    return pmap


def group_by_specimen(file_list: Sequence[Path]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    for fp in file_list:
        sid, _, _, _ = parse_ids(fp.name)
        groups[sid].append(fp)
    return dict(sorted(groups.items()))


def crop_and_pad_image(img_bgr: np.ndarray) -> np.ndarray:
    roi = img_bgr[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    return cv2.copyMakeBorder(roi, PAD_TOP, PAD_BOT, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_dark_clahe(bgr_img: np.ndarray, fname: str, clip_limit: float = 2.0) -> np.ndarray:
    if "_dark_" not in fname.lower() and not Path(fname).stem.lower().endswith("_dark"):
        return bgr_img
    g = bgr_img[:, :, 0] if bgr_img.ndim == 3 else bgr_img
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(g)
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)


def build_7ch_roi_uint8(img_path: Path, partner_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Return (im7_roi_480x192_uint8, raw_bgr_448, is_dark)."""
    im_t_raw = cv2.imread(str(img_path))
    if im_t_raw is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    is_dark = "_dark_" in img_path.name.lower() or img_path.stem.lower().endswith("_dark")
    im_t = crop_and_pad_image(im_t_raw)

    p_path = partner_path if partner_path is not None else img_path
    im_p_raw = cv2.imread(str(p_path)) if p_path != img_path else None
    im_p = im_t.copy() if im_p_raw is None else crop_and_pad_image(im_p_raw)
    if im_p.shape[:2] != im_t.shape[:2]:
        im_p = cv2.resize(im_p, (im_t.shape[1], im_t.shape[0]), interpolation=cv2.INTER_LINEAR)

    im_t = apply_dark_clahe(im_t, img_path.name, 2.0)
    im_p = apply_dark_clahe(im_p, p_path.name, 2.0)
    dom_ch = np.full((im_t.shape[0], im_t.shape[1], 1), 255 if is_dark else 0, dtype=np.uint8)
    return np.concatenate([im_t, im_p, dom_ch], axis=2), im_t_raw, is_dark


# ==============================================================================
# 3. CALIBRATED POST-PROCESSING (WBF, SOFT-NMS, CHIPPED-INSIDE-BROKEN)
# ==============================================================================
def iou_xywh(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(w1 * h1 + w2 * h2 - inter, 1e-9)


def wbf_postproc_single_img(
    preds_per_pass: List[List[dict]],
    weights: Sequence[float],
    iou_map: Dict[int, float] = CALIB_IOU_MAP,
    sigma: float = CALIB_SIGMA,
    score_thr: float = 0.001,
) -> List[dict]:
    """Calibrated Weighted Boxes Fusion across 1 or 2 scale passes (448x448 xywh coords)."""
    by_cls: Dict[int, List[Tuple[float, float, List[float]]]] = defaultdict(list)
    for pi, plist in enumerate(preds_per_pass):
        w = float(weights[pi])
        for p in plist:
            by_cls[int(p["category_id"])].append((float(p["score"]), w, list(p["bbox"])))

    w_sum_total = float(sum(weights))
    out: List[dict] = []
    for cid, items in by_cls.items():
        items.sort(key=lambda x: x[0], reverse=True)
        iou_thr = float(iou_map.get(cid, 0.55))
        clusters: List[dict] = []
        for sc, w, box in items:
            best_i, best_iou = -1, -1.0
            for ci, cl in enumerate(clusters):
                iv = iou_xywh(box, cl["wbox"])
                if iv >= iou_thr and iv > best_iou:
                    best_iou, best_i = iv, ci
            if best_i >= 0:
                cl = clusters[best_i]
                cl["items"].append((sc, w, box))
                sw = sum(s * wt for s, wt, _ in cl["items"])
                cl["wbox"] = [
                    sum(s * wt * b[k] for s, wt, b in cl["items"]) / max(sw, 1e-9)
                    for k in range(4)
                ]
            else:
                clusters.append({"items": [(sc, w, box)], "wbox": list(box)})

        merged = []
        for cl in clusters:
            n_sup = len(cl["items"])
            ws = sum(s * wt for s, wt, _ in cl["items"]) / max(w_sum_total, 1e-9)
            if len(preds_per_pass) == 1:
                ws = max(s for s, _, _ in cl["items"])
            merged.append([ws, cl["wbox"], n_sup])

        # Gaussian Soft-NMS decay on remaining overlapping boxes of same class
        merged.sort(key=lambda x: x[0], reverse=True)
        kept = []
        while merged:
            best = merged.pop(0)
            if best[0] < score_thr:
                break
            kept.append(best)
            nxt = []
            for cand in merged:
                iv = iou_xywh(best[1], cand[1])
                if iv > 0.0 and sigma > 0.0:
                    cand[0] *= math.exp(-(iv * iv) / sigma)
                if cand[0] >= score_thr:
                    nxt.append(cand)
            nxt.sort(key=lambda x: x[0], reverse=True)
            merged = nxt

        for sc, box, _ in kept:
            out.append({
                "category_id": cid,
                "cls_idx": cid - 1,
                "name": CLASS_NAMES[cid - 1],
                "score": float(sc),
                "bbox": [float(v) for v in box],  # [x, y, w, h] in 448x448
            })
    return out


def filter_chipped_inside_broken(
    dets: List[dict],
    ioa_thr: float = 0.70,
    broken_conf: float = 0.80,
    chipped_max_conf: float = 0.25,
) -> List[dict]:
    brokens = [d for d in dets if d["category_id"] == 1 and d["score"] >= broken_conf]
    if not brokens:
        return dets
    kept = []
    for d in dets:
        if d["category_id"] == 2 and d["score"] <= chipped_max_conf:
            cx1, cy1, cw, ch = d["bbox"]
            c_area = max(cw * ch, 1e-9)
            drop = False
            for b in brokens:
                bx1, by1, bw, bh = b["bbox"]
                ix1, iy1 = max(cx1, bx1), max(cy1, by1)
                ix2, iy2 = min(cx1 + cw, bx1 + bw), min(cy1 + ch, by1 + bh)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / c_area >= ioa_thr:
                    drop = True
                    break
            if drop:
                continue
        kept.append(d)
    return kept


def cascade_needs_pass2(pass1_dets: List[dict], t_low: float, t_high: float) -> bool:
    for d in pass1_dets:
        if t_low <= d["score"] <= t_high:
            return True
    return False


# ==============================================================================
# 4. PYTORCH CUSTOM MODULES (N15b LocalXAttn & N24/N30 FastConvFusionFP16)
# ==============================================================================
def register_custom_modules():
    """Register all custom Dual-Stream modules so torch.load() works for N15b / N24 / N30 .pt."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ultralytics.nn.tasks import DetectionModel

    class DualDomainFiLM(nn.Module):
        def __init__(self, channels: int = 64):
            super().__init__()
            hidden = max(16, channels // 2)
            self.mlp = nn.Sequential(
                nn.Linear(channels * 2, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, channels * 2),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            x32 = x.float()
            mu = x32.mean(dim=(2, 3))
            sd = x32.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
            gb = self.mlp(torch.cat([mu, sd], dim=1).to(orig_dtype)).unsqueeze(-1).unsqueeze(-1)
            gamma, beta = gb.chunk(2, dim=1)
            return x * (1.0 + 0.5 * torch.tanh(gamma)) + beta

    class DualDomainFiLMv2(nn.Module):
        def __init__(self, channels: int = 64):
            super().__init__()
            hidden = max(16, channels // 2)
            self.mlp = nn.Sequential(
                nn.Linear(channels * 2 + 1, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, channels * 2),
            )

        def forward(self, x: torch.Tensor, is_dark: Optional[torch.Tensor] = None) -> torch.Tensor:
            orig_dtype = x.dtype
            x32 = x.float()
            mu = x32.mean(dim=(2, 3))
            sd = x32.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
            dom = (
                torch.full((x.shape[0], 1), 0.5, device=x.device, dtype=torch.float32)
                if is_dark is None
                else is_dark.to(device=x.device, dtype=torch.float32).view(x.shape[0], 1)
            )
            gb = self.mlp(torch.cat([mu, sd, dom], dim=1).to(orig_dtype)).unsqueeze(-1).unsqueeze(-1)
            gamma, beta = gb.chunk(2, dim=1)
            return x * (1.0 + 0.5 * torch.tanh(gamma)) + beta

    class LocalXAttnBFDFv3(nn.Module):
        def __init__(self, channels: int = 512, dim: int = 64, num_heads: int = 2,
                     window_hw: Tuple[int, int] = (5, 3), gamma_init: float = 0.08, partner_drop: float = 0.0):
            super().__init__()
            self.channels = channels
            self.dim = dim
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.win_h, self.win_w = window_hw
            self.partner_drop = partner_drop
            self.norm_t = nn.GroupNorm(32, channels)
            self.norm_p = nn.GroupNorm(32, channels)
            self.q_proj = nn.Conv2d(channels, dim, 1, bias=False)
            self.k_proj = nn.Conv2d(channels, dim, 1, bias=False)
            self.v_proj = nn.Conv2d(channels, dim, 1, bias=False)
            self.out_proj = nn.Sequential(nn.Conv2d(dim, channels, 1, bias=False), nn.BatchNorm2d(channels))
            gate_mid = max(32, channels // 4)
            self.chan_gate = nn.Sequential(nn.Linear(channels * 2 + 1, gate_mid), nn.SiLU(inplace=True), nn.Linear(gate_mid, channels), nn.Sigmoid())
            self.spatial_gate = nn.Sequential(nn.Conv2d(channels * 3, gate_mid, 1, bias=False), nn.SiLU(inplace=True), nn.Conv2d(gate_mid, channels, 1, bias=True), nn.Sigmoid())
            self.gamma = nn.Parameter(torch.full((channels,), gamma_init))

        def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor, is_dark: Optional[torch.Tensor] = None) -> torch.Tensor:
            orig_dtype = f_target.dtype
            ft = f_target.float()
            fp = f_partner.float()
            B, C, H, W = ft.shape
            nt, np_ = self.norm_t(ft), self.norm_p(fp)
            q = self.q_proj(nt).view(B, self.num_heads, self.head_dim, H * W)
            k = self.k_proj(np_)
            v = self.v_proj(np_)
            ph, pw = self.win_h // 2, self.win_w // 2
            k_unf = F.unfold(k, kernel_size=(self.win_h, self.win_w), padding=(ph, pw)).view(B, self.num_heads, self.head_dim, self.win_h * self.win_w, H * W)
            v_unf = F.unfold(v, kernel_size=(self.win_h, self.win_w), padding=(ph, pw)).view(B, self.num_heads, self.head_dim, self.win_h * self.win_w, H * W)
            attn = (q.unsqueeze(3) * k_unf).sum(dim=2) / math.sqrt(self.head_dim)
            attn = attn.softmax(dim=2)
            out = (attn.unsqueeze(2) * v_unf).sum(dim=3).view(B, self.dim, H, W)
            out = self.out_proj(out)
            if is_dark is None:
                dom = torch.zeros((B, 1), device=ft.device, dtype=torch.float32)
            else:
                dom = is_dark.float().view(B, 1)
            cg = self.chan_gate(torch.cat([ft.mean((2, 3)), fp.mean((2, 3)), dom], dim=1)).view(B, C, 1, 1)
            sg = self.spatial_gate(torch.cat([ft, fp, (ft - fp).abs()], dim=1))
            g = self.gamma.float().view(1, C, 1, 1)
            return (ft + g * cg * sg * out).to(orig_dtype)

    class FastConvFusionFP16(nn.Module):
        def __init__(self, channels: int = 512, mid: int = 64, gamma_init: float = 0.10):
            super().__init__()
            self.channels = channels
            self.mid = mid
            self.dw_partner = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            )
            self.fuse_in = nn.Sequential(
                nn.Conv2d(channels * 2, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            )
            self.fuse_dw = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            )
            self.fuse_out = nn.Sequential(
                nn.Conv2d(mid, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

        def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor, is_dark=None) -> torch.Tensor:
            p_loc = self.dw_partner(f_partner)
            h = self.fuse_in(torch.cat([f_target, p_loc - f_target], dim=1))
            h = self.fuse_out(self.fuse_dw(h))
            return f_target + self.gamma * h

    def _dual_predict_once(self, x, profile=False, visualize=False, embed=None):
        is_dual = (x.shape[1] in (6, 7)) and hasattr(self, "xattn_p3")
        p3_i, p4_i, p5_i = getattr(self, "dual_tap_indices", (4, 6, 10))
        xattn_map = {p3_i: self.xattn_p3, p4_i: self.xattn_p4, p5_i: self.xattn_p5} if is_dual else {}
        use_v2_film = hasattr(self, "stem_film") and isinstance(self.stem_film, DualDomainFiLMv2)

        dom_t, dom_both = None, None
        if is_dual:
            B = x.shape[0]
            if x.shape[1] == 7:
                dom_t = x[:, 6:7, 0, 0].contiguous()
                dom_both = torch.cat([dom_t, 1.0 - dom_t], dim=0)
            x = torch.cat([x[:, :3], x[:, 3:6]], dim=0)

        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if is_dual and m.i == 0 and hasattr(self, "stem_film"):
                x = self.stem_film(x, dom_both) if use_v2_film else self.stem_film(x)
            if is_dual and m.i in xattn_map:
                f_t, f_p = x[:B], x[B:]
                f_fused = xattn_map[m.i](f_t, f_p, dom_t)
                y.append(f_fused if m.i in self.save else None)
                if m.i == p5_i:
                    x = f_fused
            else:
                y.append(x if m.i in self.save else None)
        return x

    DetectionModel._predict_once = _dual_predict_once
    main_mod = sys.modules["__main__"]
    import types
    prod_mod = sys.modules.get("drill_trt11_production")
    if prod_mod is None:
        prod_mod = types.ModuleType("drill_trt11_production")
        sys.modules["drill_trt11_production"] = prod_mod
    for cls in (DualDomainFiLM, DualDomainFiLMv2, LocalXAttnBFDFv3, FastConvFusionFP16):
        setattr(main_mod, cls.__name__, cls)
        setattr(prod_mod, cls.__name__, cls)


# ==============================================================================
# 5. PYTORCH .PT DETECTOR WRAPPER (FP16 GPU / FP32 CPU)
# ==============================================================================
class BestPTDetector:
    def __init__(self, weights_path: Path, device: str = "auto", conf_thr: float = 0.001):
        import torch
        register_custom_modules()

        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        self.use_fp16 = (self.device.type == "cuda")
        self.conf_thr = conf_thr

        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            model = ckpt.get("ema") or ckpt.get("model")
        else:
            model = ckpt
        if model is None:
            raise ValueError(f"Unsupported checkpoint structure in {weights_path}")

        self.model = model.to(self.device).eval()
        if self.use_fp16:
            self.model = self.model.half()
        else:
            self.model = self.model.float()

        # Ensure dynamic anchor grid generation for multi-scale 896 / 1152
        head = self.model.model[-1]
        if hasattr(head, "dynamic"):
            head.dynamic = True
        if hasattr(head, "end2end"):
            head.end2end = False  # Always use primary one2many branch

    def _letterbox_7ch(self, im7_uint8: np.ndarray, hw: Tuple[int, int]):
        import torch
        import torch.nn.functional as F

        th, tw = hw
        h0, w0 = im7_uint8.shape[:2]
        r = min(th / h0, tw / w0)
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        pad_y = (th - nh) // 2
        pad_x = (tw - nw) // 2

        t = torch.from_numpy(im7_uint8).to(self.device, non_blocking=True)
        t = t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if (nh, nw) != (h0, w0):
            t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        t = F.pad(t, (pad_x, tw - nw - pad_x, pad_y, th - nh - pad_y), value=114.0 / 255.0)
        # Keep domain channel clean binary
        t[:, 6:7] = (t[:, 6:7] > 0.5).float()
        if self.use_fp16:
            t = t.half()
        return t, r, pad_x, pad_y

    def _infer_single_scale(self, im7_uint8: np.ndarray, scale_key: str, nms_iou: float = 0.65) -> List[dict]:
        import torch
        import torchvision

        hw = SCALES_HW[scale_key]
        x, r, pad_x, pad_y = self._letterbox_7ch(im7_uint8, hw)
        with torch.no_grad():
            raw = self.model(x)
        if isinstance(raw, (tuple, list)):
            raw = raw[0]
        if isinstance(raw, dict):
            raw = raw.get("one2many", next(iter(raw.values())))
        # raw shape: [1, 4+nc, N]
        pred = raw[0].float().transpose(0, 1)  # [N, 9]
        boxes_cxcywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        max_sc, cls_ids = cls_scores.max(dim=1)
        keep = max_sc >= self.conf_thr
        if not keep.any():
            return []

        boxes_cxcywh = boxes_cxcywh[keep]
        scores = max_sc[keep]
        cls_ids = cls_ids[keep]

        # cxcywh -> xyxy
        xyxy = torch.empty_like(boxes_cxcywh)
        xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5
        xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5

        keep_idx = torchvision.ops.batched_nms(xyxy, scores, cls_ids, nms_iou)[:300]
        xyxy = xyxy[keep_idx].cpu().numpy()
        scores = scores[keep_idx].cpu().numpy()
        cls_ids = cls_ids[keep_idx].cpu().numpy()

        out = []
        for b, sc, ci in zip(xyxy, scores, cls_ids):
            rx1 = max(0.0, min(float(ROI_W), (b[0] - pad_x) / r))
            rx2 = max(0.0, min(float(ROI_W), (b[2] - pad_x) / r))
            ry1 = max(0.0, min(float(ROI_H), (b[1] - pad_y) / r - PAD_TOP))
            ry2 = max(0.0, min(float(ROI_H), (b[3] - pad_y) / r - PAD_TOP))
            ox1 = float(np.clip(rx1 + ROI_X1, 0, ORIG_W))
            ox2 = float(np.clip(rx2 + ROI_X1, 0, ORIG_W))
            oy1 = float(np.clip(ry1 + ROI_Y1, 0, ORIG_H))
            oy2 = float(np.clip(ry2 + ROI_Y1, 0, ORIG_H))
            if ox2 > ox1 + 1.0 and oy2 > oy1 + 1.0:
                out.append({
                    "category_id": int(ci) + 1,
                    "score": float(sc),
                    "bbox": [ox1, oy1, ox2 - ox1, oy2 - oy1],
                })
        return out

    def predict(self, im7_uint8: np.ndarray, mode: str = "cascade_ultra_safe") -> Tuple[List[dict], bool]:
        """Return (detections_448_xywh, is_uncertain_flag)."""
        p1 = self._infer_single_scale(im7_uint8, "896")
        if mode == "1p_softnms":
            merged = wbf_postproc_single_img([p1], weights=(1.0,), sigma=SOFTNMS_SIGMA_1P)
            merged = filter_chipped_inside_broken(merged)
            is_unc = any(0.15 <= d["score"] <= 0.55 for d in merged)
            return merged, is_unc

        if mode == "cascade_ultra_safe":
            t_low, t_high = CASCADE_ULTRA_SAFE
            need_p2 = cascade_needs_pass2(p1, t_low, t_high)
            if not need_p2:
                merged = wbf_postproc_single_img([p1], weights=(1.0,), sigma=SOFTNMS_SIGMA_1P)
                return filter_chipped_inside_broken(merged), False
            p2 = self._infer_single_scale(im7_uint8, "1152")
            merged = wbf_postproc_single_img([p1, p2], weights=WBF_WEIGHTS_2P, sigma=CALIB_SIGMA)
            merged = filter_chipped_inside_broken(merged)
            is_unc = any(0.15 <= d["score"] <= 0.55 for d in merged)
            return merged, is_unc

        # Default: 2p_wbf (always 896 + 1152)
        p2 = self._infer_single_scale(im7_uint8, "1152")
        merged = wbf_postproc_single_img([p1, p2], weights=WBF_WEIGHTS_2P, sigma=CALIB_SIGMA)
        merged = filter_chipped_inside_broken(merged)
        is_unc = any(0.15 <= d["score"] <= 0.55 for d in merged)
        return merged, is_unc


# ==============================================================================
# 6. ASYNC SPECIMEN-LEVEL SMART DEFECT ARCHIVER
# ==============================================================================
@dataclass
class FrameResult:
    fname: str
    capture_id: str
    crop_id: str
    domain: str
    img_448: np.ndarray
    raw_file_bytes: int
    detections: List[dict]
    is_uncertain: bool = False


class SpecimenDefectArchiver:
    def __init__(
        self,
        out_dir: Path,
        img_ext: str = "jpg",
        quality: int = 88,
        make_strip: bool = True,
        save_qc_previews: int = 8,
    ):
        self.out_dir = Path(out_dir)
        self.img_dir = self.out_dir / "images"
        self.preview_dir = self.out_dir / "qc_previews"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.img_ext = img_ext.lower().lstrip(".")
        self.quality = quality
        self.make_strip = make_strip
        self.save_qc_previews = save_qc_previews
        self.previews_written = 0

        self.db_path = self.out_dir / "defects.db"
        self._init_db()

        self.stats = {
            "total_specimens": 0,
            "clean_specimens_skipped": 0,
            "defective_specimens_archived": 0,
            "uncertain_specimens": 0,
            "total_frames_processed": 0,
            "raw_frames_of_defective_specimens": 0,
            "archived_roi_images": 0,
            "archived_strip_images": 0,
            "naive_raw_bytes": 0,
            "naive_png_est_bytes": 0,
            "archived_roi_bytes": 0,
            "archived_strip_bytes": 0,
        }
        self._q: queue.Queue = queue.Queue(maxsize=512)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS defect_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sid TEXT NOT NULL,
                    ts REAL NOT NULL,
                    total_views INTEGER NOT NULL,
                    saved_views INTEGER NOT NULL,
                    defect_classes TEXT NOT NULL,
                    max_conf REAL NOT NULL,
                    is_uncertain INTEGER NOT NULL,
                    saved_files TEXT NOT NULL,
                    detections_json TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts_unc ON defect_records(ts, is_uncertain)")

    def _select_keyframes(self, frames: List[FrameResult]):
        best_per_cls: Dict[int, Tuple[float, FrameResult]] = {}
        lookup = {(f.capture_id, f.crop_id, f.domain): f for f in frames}
        has_uncertain = any(f.is_uncertain for f in frames)
        all_dets = []

        for f in frames:
            for d in f.detections:
                all_dets.append({
                    **d,
                    "fname": f.fname,
                    "capture_id": f.capture_id,
                    "crop_id": f.crop_id,
                    "domain": f.domain,
                })
                cid, sc = int(d["category_id"]), float(d["score"])
                if cid not in best_per_cls or sc > best_per_cls[cid][0]:
                    best_per_cls[cid] = (sc, f)

        if not best_per_cls:
            return [], [], False

        picked_keys = set()
        selected: List[FrameResult] = []
        for _, f in best_per_cls.values():
            key = (f.capture_id, f.crop_id, f.domain)
            if key not in picked_keys:
                picked_keys.add(key)
                selected.append(f)
            if f.is_uncertain:
                other = "dark" if f.domain == "bright" else "bright"
                okey = (f.capture_id, f.crop_id, other)
                if okey in lookup and okey not in picked_keys:
                    picked_keys.add(okey)
                    selected.append(lookup[okey])
        return selected, all_dets, has_uncertain

    def submit_specimen(self, sid: str, frames: List[FrameResult]) -> float:
        """Non-blocking submit. Returns submit overhead in milliseconds."""
        t0 = time.perf_counter()
        self.stats["total_specimens"] += 1
        self.stats["total_frames_processed"] += len(frames)

        selected, all_dets, has_uncertain = self._select_keyframes(frames)
        if not selected:
            self.stats["clean_specimens_skipped"] += 1
            return (time.perf_counter() - t0) * 1000.0

        self.stats["defective_specimens_archived"] += 1
        self.stats["raw_frames_of_defective_specimens"] += len(frames)
        self.stats["naive_raw_bytes"] += sum(f.raw_file_bytes for f in frames)
        if has_uncertain:
            self.stats["uncertain_specimens"] += 1

        payload_views = []
        for f in selected:
            gray = cv2.cvtColor(f.img_448, cv2.COLOR_BGR2GRAY) if f.img_448.ndim == 3 else f.img_448
            roi = gray[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2].copy()  # 448x192 clean grayscale ROI
            payload_views.append((f.capture_id, f.crop_id, f.domain, roi, f.detections))

        self._q.put((sid, time.time(), len(frames), payload_views, all_dets, has_uncertain))
        return (time.perf_counter() - t0) * 1000.0

    def _encode_params(self):
        if self.img_ext == "webp":
            return [cv2.IMWRITE_WEBP_QUALITY, self.quality]
        return [cv2.IMWRITE_JPEG_QUALITY, self.quality]

    def _draw_qc_preview(self, sid: str, views: list):
        panels = []
        colors = {1: (0, 0, 255), 2: (0, 165, 255), 3: (255, 200, 0), 4: (255, 0, 180), 5: (0, 220, 0)}
        for cap, crop, dom, roi, dets in views:
            vis = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
            cv2.putText(vis, f"{sid} {dom[:3].upper()} c{cap}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            for d in dets:
                x, y, w, h = d["bbox"]
                rx1 = int(max(0, round(x - ROI_X1)))
                ry1 = int(max(0, round(y - ROI_Y1)))
                rx2 = int(min(ROI_W - 1, round(x + w - ROI_X1)))
                ry2 = int(min(ROI_H - 1, round(y + h - ROI_Y1)))
                col = colors.get(d["category_id"], (0, 255, 0))
                cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), col, 2)
                cv2.putText(vis, f"{d['name'][:4]} {d['score']:.2f}", (rx1, max(12, ry1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            panels.append(vis)
        strip_vis = np.hstack(panels)
        cv2.imwrite(str(self.preview_dir / f"{sid}_qc_overlay.jpg"), strip_vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def _run_worker(self):
        conn = sqlite3.connect(self.db_path)
        while not self._stop.is_set() or not self._q.empty():
            try:
                sid, ts, total_views, views, all_dets, has_uncertain = self._q.get(timeout=0.25)
            except queue.Empty:
                continue

            day_dir = self.img_dir / time.strftime("%Y%m%d", time.localtime(ts))
            day_dir.mkdir(parents=True, exist_ok=True)
            saved_paths = []
            rois_for_strip = []

            for cap, crop, dom, roi, _ in views:
                fname = f"{sid}_c{cap}_p{crop}_{dom}.{self.img_ext}"
                fpath = day_dir / fname
                cv2.imwrite(str(fpath), roi, self._encode_params())
                self.stats["archived_roi_images"] += 1
                self.stats["archived_roi_bytes"] += fpath.stat().st_size
                saved_paths.append(str(fpath.relative_to(self.out_dir)))
                rois_for_strip.append(roi)

            if self.make_strip and len(rois_for_strip) > 1:
                strip = np.hstack(rois_for_strip)
                strip_path = day_dir / f"{sid}_summary_strip.{self.img_ext}"
                cv2.imwrite(str(strip_path), strip, self._encode_params())
                self.stats["archived_strip_images"] += 1
                self.stats["archived_strip_bytes"] += strip_path.stat().st_size
                saved_paths.append(str(strip_path.relative_to(self.out_dir)))

            if self.previews_written < self.save_qc_previews:
                self._draw_qc_preview(sid, views)
                self.previews_written += 1

            classes = sorted({d["name"] for d in all_dets})
            max_conf = max(d["score"] for d in all_dets)
            conn.execute(
                "INSERT INTO defect_records "
                "(sid, ts, total_views, saved_views, defect_classes, max_conf, is_uncertain, saved_files, detections_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, ts, total_views, len(views), json.dumps(classes), float(max_conf),
                 int(has_uncertain), json.dumps(saved_paths), json.dumps(all_dets)),
            )
            conn.commit()
            self._q.task_done()
        conn.close()

    def close_and_report(self) -> dict:
        self._stop.set()
        self._worker.join(timeout=30.0)
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        total_arch_bytes = self.stats["archived_roi_bytes"] + db_bytes
        naive_bytes = max(self.stats["naive_raw_bytes"], 1)
        def_spec = max(self.stats["defective_specimens_archived"], 1)

        return {
            **self.stats,
            "sqlite_db_bytes": db_bytes,
            "archived_roi_plus_db_bytes": total_arch_bytes,
            "avg_raw_views_per_defective_specimen": round(self.stats["raw_frames_of_defective_specimens"] / def_spec, 2),
            "avg_saved_roi_per_defective_specimen": round(self.stats["archived_roi_images"] / def_spec, 2),
            "image_count_reduction_pct": round(
                100.0 * (1.0 - self.stats["archived_roi_images"] / max(self.stats["raw_frames_of_defective_specimens"], 1)), 2
            ),
            "storage_reduction_vs_naive_raw_pct": round(100.0 * (1.0 - total_arch_bytes / naive_bytes), 2),
            "naive_raw_mb": round(self.stats["naive_raw_bytes"] / (1024 * 1024), 3),
            "archived_roi_plus_db_mb": round(total_arch_bytes / (1024 * 1024), 3),
            "archived_strip_mb": round(self.stats["archived_strip_bytes"] / (1024 * 1024), 3),
        }


# ==============================================================================
# 7. MAIN EXPERIMENT RUNNER
# ==============================================================================
def run_experiment(args):
    test_dir = Path(args.test_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = list_images(test_dir)
    if not all_imgs:
        raise FileNotFoundError(f"No images found in {test_dir}")
    pmap = build_partner_map(all_imgs)
    specimens = group_by_specimen(all_imgs)
    print(f"[INFO] Found {len(all_imgs)} TEST images across {len(specimens)} unique specimens (avg {len(all_imgs)/len(specimens):.1f} imgs/specimen)")

    detector = None
    if not args.dry_run_synthetic:
        detector = BestPTDetector(Path(args.weights), device=args.device, conf_thr=0.001)
        print(f"[INFO] Loaded .pt model: {args.weights} | device={detector.device} | mode={args.mode}")

    archiver = SpecimenDefectArchiver(
        out_dir=out_dir,
        img_ext=args.img_ext,
        quality=args.quality,
        make_strip=args.make_strip,
        save_qc_previews=args.qc_previews,
    )

    infer_times_ms = []
    submit_times_ms = []

    for idx, (sid, img_paths) in enumerate(specimens.items(), start=1):
        frames: List[FrameResult] = []
        for fp in img_paths:
            _, dom, cap, crop = parse_ids(fp.name)
            partner_p = Path(pmap[str(fp)])
            im7, raw_bgr, _ = build_7ch_roi_uint8(fp, partner_p)

            t0 = time.perf_counter()
            if args.dry_run_synthetic:
                # Synthetic detections for offline unit-test verification
                dets = []
                if idx % 3 != 0 and cap == "0" and dom == "dark":
                    dets = [{"category_id": 3, "cls_idx": 2, "name": "Scratched", "score": 0.78, "bbox": [180.0, 110.0, 38.0, 95.0]}]
                is_unc = (idx % 5 == 0)
            else:
                dets, is_unc = detector.predict(im7, mode=args.mode)
            infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

            kept_dets = [d for d in dets if d["score"] >= args.save_conf]
            frames.append(FrameResult(
                fname=fp.name,
                capture_id=cap,
                crop_id=crop,
                domain=dom,
                img_448=raw_bgr,
                raw_file_bytes=fp.stat().st_size,
                detections=kept_dets,
                is_uncertain=is_unc and bool(kept_dets),
            ))

        sub_ms = archiver.submit_specimen(sid, frames)
        submit_times_ms.append(sub_ms)
        if idx % 10 == 0 or idx == len(specimens):
            print(f"  [{idx}/{len(specimens)}] Specimen {sid} ({len(frames)} imgs) -> submit={sub_ms:.3f} ms")

    archive_summary = archiver.close_and_report()
    report = {
        "weights": str(args.weights),
        "test_dir": str(test_dir),
        "mode": args.mode,
        "save_conf": args.save_conf,
        "img_ext": args.img_ext,
        "quality": args.quality,
        "avg_infer_ms_per_image": round(float(np.mean(infer_times_ms)), 2),
        "avg_archiver_submit_ms_per_specimen": round(float(np.mean(submit_times_ms)), 3),
        "archive_summary": archive_summary,
    }
    report_path = out_dir / "archiver_experiment_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ EXPERIMENT SUMMARY ================")
    print(f"Specimens total / defective / clean : {archive_summary['total_specimens']} / {archive_summary['defective_specimens_archived']} / {archive_summary['clean_specimens_skipped']}")
    print(f"Avg views/defective (Raw -> Saved)  : {archive_summary['avg_raw_views_per_defective_specimen']} -> {archive_summary['avg_saved_roi_per_defective_specimen']} (-{archive_summary['image_count_reduction_pct']}%)")
    print(f"Storage (Naive Raw -> ROI + SQLite) : {archive_summary['naive_raw_mb']} MB -> {archive_summary['archived_roi_plus_db_mb']} MB (-{archive_summary['storage_reduction_vs_naive_raw_pct']}%)")
    print(f"Avg Archiver Overhead / Specimen    : {report['avg_archiver_submit_ms_per_specimen']} ms (async non-blocking)")
    print(f"Saved DB & JSON Report              : {out_dir / 'defects.db'} | {report_path}")


def main():
    ap = argparse.ArgumentParser(description="Run Best .pt Inference on TEST + SpecimenDefectArchiver Experiment")
    ap.add_argument(
        "--weights",
        type=str,
        default=r"D:\NEW_EXPER\new_exper\prune\n24_fastconv_stripped.pt",
        help="Path to best .pt checkpoint (N30/N24/N15b)",
    )
    ap.add_argument(
        "--test-dir",
        type=str,
        default=r"D:\NEW_EXPER\drill_yolo_score_side\images\test",
        help="Directory containing TEST 448x448 images",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=r"D:\NEW_EXPER\new_exper\eval_outputs\archiver_exp_out",
        help="Output directory for archived ROI images, SQLite DB, and JSON report",
    )
    ap.add_argument("--mode", type=str, default="cascade_ultra_safe", choices=["2p_wbf", "cascade_ultra_safe", "1p_softnms"])
    ap.add_argument("--save-conf", type=float, default=0.25, help="Confidence threshold to flag and archive a defect")
    ap.add_argument("--img-ext", type=str, default="jpg", choices=["jpg", "webp"], help="Archived ROI image format")
    ap.add_argument("--quality", type=int, default=88, help="JPEG/WebP compression quality (85-92 recommended)")
    ap.add_argument("--make-strip", action="store_true", help="Also write 1 combined horizontal summary strip per multi-view defective specimen")
    ap.add_argument("--qc-previews", type=int, default=8, help="Number of QC dynamic-overlay preview strips to generate")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    ap.add_argument("--dry-run-synthetic", action="store_true", help="Offline pipeline self-test without loading .pt weights")
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()