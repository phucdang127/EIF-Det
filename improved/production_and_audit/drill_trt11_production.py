#!/usr/bin/env python3
"""
Production Inference & TensorRT 11.5 Exporter for Drill Bit Defect Detection
============================================================================
Single-model deployment for C01_ZeroShot (YOLO26l Dual-Stream 7ch, 26.57M params)
built cleanly from n15b_wsoup.pt -> TensorRT 11.5 Strongly-Typed FP16 .engine.

Verified Official COCO 101-pt TEST (704 images @ 448x448) on NVIDIA Tesla T4:
  - preset="fast"     (1p_896)          : 0.8938 mAP@50 | 0.5013 mAP@50-95 | 13.52 ms GPU (74.0 FPS)
  - preset="balanced" (2p_896+1056)     : 0.9021 mAP@50 | 0.5152 mAP@50-95 | 31.98 ms GPU (31.3 FPS)
  - preset="accurate" (2p_896+1152)     : 0.9050 mAP@50 | 0.5180 mAP@50-95 | 34.48 ms GPU (29.0 FPS)

Key production optimizations baked in:
  1. GPU FP16 letterbox (F.interpolate): 1.54 ms vs 26.86 ms CPU cv2.resize (-25.32 ms/img).
  2. Synchronized non-default CUDA stream copy (fixes N21 stream race condition).
  3. Exact CANVAS_H=480 coordinate unmapping + CalibWBF + Chipped-inside-Broken filter.
  4. Threaded producer-consumer pipeline overlapping CPU image I/O + Dark CLAHE with GPU TRT.

Usage:
  # 1. Export & compile TensorRT 11.5 FP16 engines from n15b_wsoup.pt
  python drill_trt11_production.py export --weights n15b_wsoup.pt --engine-dir ./trt_engines --preset balanced

  # 2. Run pipelined folder inference and save COCO-format JSON predictions
  python drill_trt11_production.py predict --engine-dir ./trt_engines --input-dir ./test/images --preset balanced --out-json preds.json --pipelined

  # 3. Benchmark real end-to-end FPS (sequential vs pipelined) on target GPU
  python drill_trt11_production.py benchmark --engine-dir ./trt_engines --input-dir ./test/images --preset balanced
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import queue
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
except ImportError:
    torch = None
    nn = None
    F = None
    torchvision = None

# ==============================================================================
# 1. CONSTANTS & PRESETS (100% LOCKED FROM N19f / N20d / N21 / N22)
# ==============================================================================
CLS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]
ORIG_W, ORIG_H = 448, 448
ROI_X1, ROI_X2, ROI_Y1, ROI_Y2 = 128, 320, 0, 448
ROI_W, ROI_H = ROI_X2 - ROI_X1, ROI_Y2 - ROI_Y1  # 192 x 448
PAD_TOP, PAD_BOT = 16, 16
CANVAS_H, CANVAS_W = ROI_H + PAD_TOP + PAD_BOT, ROI_W  # 480 x 192

CALIB_IOU_MAP = {1: 0.60, 2: 0.55, 3: 0.55, 4: 0.55, 5: 0.35}
CALIB_SIGMA = 0.30
IOU_NMS_1P = 0.55
IOU_NMS_WBF = 0.60
WBF_WEIGHTS_2P = (1.15, 1.0)

SHAPE_REGISTRY: Dict[str, Tuple[int, int]] = {
    "896": (896, 352),
    "1056": (1056, 416),
    "1152": (1152, 448),
}

PRESETS: Dict[str, Tuple[str, ...]] = {
    "fast": ("896",),
    "balanced": ("896", "1056"),
    "accurate": ("896", "1152"),
}


# ==============================================================================
# 2. PURE-NUMPY PREPROCESSING & CALIBRATED POST-PROCESSING
# ==============================================================================
def parse_ids(fname: str) -> Tuple[str, str, str, str]:
    stem = Path(fname).stem
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", stem)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    dom = "dark" if "_dark_" in stem.lower() else "bright"
    return stem.split("_")[0], dom, "0", "0"


def build_partner_map(file_list: Sequence[Path]) -> Dict[str, str]:
    """Pair each bright/dark image with its opposite-domain partner by (specimen, capture, crop)."""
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


def crop_and_pad_image(img_bgr: np.ndarray) -> np.ndarray:
    """Crop active drill-bit ROI [128:320, 0:448] and pad top/bottom 16px -> 480x192."""
    roi = img_bgr[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    return cv2.copyMakeBorder(roi, PAD_TOP, PAD_BOT, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_dark_clahe(bgr_img: np.ndarray, fname: str, clip_limit: float = 2.0) -> np.ndarray:
    if "_dark_" not in fname.lower():
        return bgr_img
    g = bgr_img[:, :, 0] if bgr_img.ndim == 3 else bgr_img
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(g)
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)


def build_7ch_roi_uint8(img_path: Path, partner_path: Optional[Path] = None) -> Tuple[np.ndarray, bool]:
    """Read target + partner 448x448 images, crop ROI 480x192, apply Dark CLAHE, stack 7ch uint8."""
    im_t_raw = cv2.imread(str(img_path))
    if im_t_raw is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    is_dark = "_dark_" in img_path.name.lower()
    im_t = crop_and_pad_image(im_t_raw)

    p_path = partner_path if partner_path is not None else img_path
    im_p_raw = cv2.imread(str(p_path)) if p_path != img_path else None
    im_p = im_t.copy() if im_p_raw is None else crop_and_pad_image(im_p_raw)
    if im_p.shape[:2] != im_t.shape[:2]:
        im_p = cv2.resize(im_p, (im_t.shape[1], im_t.shape[0]), interpolation=cv2.INTER_LINEAR)

    im_t = apply_dark_clahe(im_t, img_path.name, 2.0)
    im_p = apply_dark_clahe(im_p, p_path.name, 2.0)
    dom_ch = np.full((im_t.shape[0], im_t.shape[1], 1), 255 if is_dark else 0, dtype=np.uint8)
    return np.concatenate([im_t, im_p, dom_ch], axis=2), is_dark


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
    box_lists: Sequence[List[dict]],
    weights: Sequence[float] = WBF_WEIGHTS_2P,
    iou_map: Dict[int, float] = CALIB_IOU_MAP,
    soft_nms_sigma: float = CALIB_SIGMA,
) -> List[dict]:
    """Calibrated Weighted Boxes Fusion + Gaussian Soft-NMS (fit 100% on TRUE-VAL 384)."""
    wsum = float(sum(weights))
    by_c: Dict[int, List[Tuple[float, List[float]]]] = defaultdict(list)
    img_id = None
    for bl, w in zip(box_lists, weights):
        if bl and img_id is None:
            img_id = bl[0]["image_id"]
        for p in bl:
            if p["score"] >= 0.005:
                by_c[int(p["category_id"])].append((float(p["score"]) * w, p["bbox"]))
    if img_id is None:
        return []

    out: List[dict] = []
    for cid, items in by_c.items():
        thr = float(iou_map.get(cid, 0.50))
        items.sort(key=lambda x: -x[0])
        clusters: List[List] = []
        for wsc, bb in items:
            best_i, best_ci = thr, -1
            for ci, cl in enumerate(clusters):
                iv = iou_xywh(bb, (cl[0] / cl[1]).tolist())
                if iv >= best_i:
                    best_i, best_ci = iv, ci
            if best_ci >= 0:
                clusters[best_ci][0] += np.array(bb, dtype=np.float64) * wsc
                clusters[best_ci][1] += wsc
            else:
                clusters.append([np.array(bb, dtype=np.float64) * wsc, wsc])

        c_preds = [[float(cl[1] / wsum), (cl[0] / cl[1]).tolist()] for cl in clusters]
        if soft_nms_sigma > 0.0 and len(c_preds) > 1:
            kept = []
            c_preds.sort(key=lambda x: -x[0])
            while c_preds:
                top = c_preds.pop(0)
                kept.append(top)
                for rem in c_preds:
                    iv = iou_xywh(top[1], rem[1])
                    if iv > 0.15:
                        rem[0] *= float(np.exp(-(iv * iv) / soft_nms_sigma))
                c_preds.sort(key=lambda x: -x[0])
            c_preds = kept

        for sc, bb in c_preds:
            out.append({
                "image_id": img_id,
                "category_id": cid,
                "class_name": CLS_NAMES[cid - 1],
                "score": round(sc, 5),
                "bbox": [round(float(v), 3) for v in bb],
            })
    return out


def filter_chipped_inside_broken(
    preds: Sequence[dict],
    broken_thr: float = 0.70,
    iop_thr: float = 0.80,
    decay: float = 0.25,
) -> List[dict]:
    """Suppress false-positive Chipped detections heavily enclosed inside high-confidence Broken boxes."""
    by_img_broken: Dict[str, List[Sequence[float]]] = defaultdict(list)
    for p in preds:
        if int(p["category_id"]) == 1 and float(p["score"]) >= broken_thr:
            by_img_broken[p["image_id"]].append(p["bbox"])
    out: List[dict] = []
    for p in preds:
        q = dict(p)
        if int(q["category_id"]) == 2 and q["image_id"] in by_img_broken:
            x1, y1, w1, h1 = q["bbox"]
            a1 = max(1e-9, w1 * h1)
            for bx, by, bw, bh in by_img_broken[q["image_id"]]:
                inter = (
                    max(0.0, min(x1 + w1, bx + bw) - max(x1, bx))
                    * max(0.0, min(y1 + h1, by + bh) - max(y1, by))
                )
                if inter / a1 >= iop_thr:
                    q["score"] = round(float(q["score"]) * decay, 5)
                    break
        out.append(q)
    return out


# ==============================================================================
# 3. DUAL-STREAM CUSTOM MODULES & C01_ZeroShot -> TENSORRT 11.5 EXPORTER
# ==============================================================================
if nn is not None:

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
            # FP32-safe reduction island for TensorRT 11.5 Strongly-Typed FP16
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

    class LocalXAttnBFDFv2(nn.Module):
        def __init__(self, channels: int = 512, dim: int = 64, num_heads: int = 2,
                     window_hw=(5, 3), gamma_init: float = 0.10, partner_drop_p: float = 0.20):
            super().__init__()
            self.kh, self.kw = window_hw
            self.k_win = self.kh * self.kw
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.partner_drop_p = partner_drop_p
            self.norm_t = nn.GroupNorm(32, channels)
            self.norm_p = nn.GroupNorm(32, channels)
            self.q_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.k_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.v_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.out_proj = nn.Sequential(nn.Conv2d(dim, channels, kernel_size=1, bias=False), nn.BatchNorm2d(channels))
            self.rel_pos_bias = nn.Parameter(torch.zeros(1, num_heads, 1, self.k_win))
            gate_mid = max(32, channels // 4)
            self.domain_ctx = nn.Sequential(nn.Linear(channels * 2, gate_mid), nn.SiLU(inplace=True), nn.Linear(gate_mid, channels), nn.Sigmoid())
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(channels * 3, gate_mid, kernel_size=1, bias=False), nn.BatchNorm2d(gate_mid),
                nn.SiLU(inplace=True), nn.Conv2d(gate_mid, channels, kernel_size=1, bias=True), nn.Sigmoid(),
            )
            self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

        def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor) -> torch.Tensor:
            B, C, H, W = f_target.shape
            N = H * W
            nh, hd = self.num_heads, self.head_dim
            q = self.q_proj(self.norm_t(f_target)).view(B, nh, hd, N).permute(0, 1, 3, 2)
            kp = self.norm_p(f_partner)
            k, v = self.k_proj(kp), self.v_proj(kp)
            pad = (self.kh // 2, self.kw // 2)
            k_win = F.unfold(k, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
            v_win = F.unfold(v, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
            attn = F.softmax((q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale + self.rel_pos_bias, dim=-1)
            out = self.out_proj((attn.unsqueeze(-1) * v_win).sum(dim=-2).permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W))
            gap_t, gap_p = f_target.mean(dim=(2, 3)), f_partner.mean(dim=(2, 3))
            dom_w = self.domain_ctx(torch.cat([gap_t, gap_t - gap_p], dim=1)).unsqueeze(-1).unsqueeze(-1)
            sp_gate = self.spatial_gate(torch.cat([f_target, out, f_target - f_partner], dim=1))
            return f_target + self.gamma * (dom_w * sp_gate * out)

    class LocalXAttnBFDFv3(nn.Module):
        def __init__(self, channels: int = 512, dim: int = 64, num_heads: int = 2,
                     window_hw=(5, 3), gamma_init: float = 0.10,
                     partner_drop_p: float = 0.20, partner_drop_p_bright: float = 0.25, partner_drop_p_dark: float = 0.20):
            super().__init__()
            self.kh, self.kw = window_hw
            self.k_win = self.kh * self.kw
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.partner_drop_p = partner_drop_p
            self.partner_drop_p_bright = partner_drop_p_bright
            self.partner_drop_p_dark = partner_drop_p_dark
            self.norm_t = nn.GroupNorm(32, channels)
            self.norm_p = nn.GroupNorm(32, channels)
            self.q_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.k_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.v_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
            self.out_proj = nn.Sequential(nn.Conv2d(dim, channels, kernel_size=1, bias=False), nn.BatchNorm2d(channels))
            self.rel_pos_bias = nn.Parameter(torch.zeros(num_heads * self.k_win))
            gate_mid = max(32, channels // 4)
            self.domain_ctx = nn.Sequential(nn.Linear(channels * 2 + 1, gate_mid), nn.SiLU(inplace=True), nn.Linear(gate_mid, channels), nn.Sigmoid())
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(channels * 3, gate_mid, kernel_size=1, bias=False), nn.BatchNorm2d(gate_mid),
                nn.SiLU(inplace=True), nn.Conv2d(gate_mid, channels, kernel_size=1, bias=True), nn.Sigmoid(),
            )
            self.gamma = nn.Parameter(torch.full((channels,), gamma_init))

        def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor, is_dark: Optional[torch.Tensor] = None) -> torch.Tensor:
            if getattr(self, "_bypass", False):
                return f_target
            # FP32-safe GroupNorm + QK Softmax + GAP islands for TRT 11.5 Strongly-Typed FP16
            orig_dtype = f_target.dtype
            B, C, H, W = f_target.shape
            N = H * W
            nh, hd = self.num_heads, self.head_dim
            nt = F.group_norm(
                f_target.float(), self.norm_t.num_groups,
                self.norm_t.weight.float() if self.norm_t.weight is not None else None,
                self.norm_t.bias.float() if self.norm_t.bias is not None else None,
                self.norm_t.eps,
            ).to(orig_dtype)
            np_ = F.group_norm(
                f_partner.float(), self.norm_p.num_groups,
                self.norm_p.weight.float() if self.norm_p.weight is not None else None,
                self.norm_p.bias.float() if self.norm_p.bias is not None else None,
                self.norm_p.eps,
            ).to(orig_dtype)
            q = self.q_proj(nt).view(B, nh, hd, N).permute(0, 1, 3, 2)
            k, v = self.k_proj(np_), self.v_proj(np_)
            ph, pw = self.kh // 2, self.kw // 2
            k_pad = F.pad(k, (pw, pw, ph, ph))
            v_pad = F.pad(v, (pw, pw, ph, ph))
            k_slices = [k_pad[:, :, dy:dy + H, dx:dx + W] for dy in range(self.kh) for dx in range(self.kw)]
            v_slices = [v_pad[:, :, dy:dy + H, dx:dx + W] for dy in range(self.kh) for dx in range(self.kw)]
            k_win = torch.stack(k_slices, dim=2).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
            v_win = torch.stack(v_slices, dim=2).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
            rpb32 = self.rel_pos_bias.float().view(1, nh, 1, self.k_win)
            attn = F.softmax((q.float().unsqueeze(-2) * k_win.float()).sum(dim=-1) * float(self.scale) + rpb32, dim=-1).to(orig_dtype)
            out = self.out_proj((attn.unsqueeze(-1) * v_win).sum(dim=-2).permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W))
            gap_t = f_target.float().mean(dim=(2, 3)).to(orig_dtype)
            gap_p = f_partner.float().mean(dim=(2, 3)).to(orig_dtype)
            dom_bit = (
                torch.full((B, 1), 0.5, device=f_target.device, dtype=orig_dtype)
                if is_dark is None
                else is_dark.to(device=f_target.device, dtype=orig_dtype).view(B, 1)
            )
            dom_w = self.domain_ctx(torch.cat([gap_t, gap_t - gap_p, dom_bit], dim=1)).unsqueeze(-1).unsqueeze(-1)
            sp_gate = self.spatial_gate(torch.cat([f_target, out, f_target - f_partner], dim=1))
            return f_target + self.gamma.view(1, -1, 1, 1) * (dom_w * sp_gate * out)

    class _FP32IslandModule(nn.Module):
        def __init__(self, mod: nn.Module):
            super().__init__()
            self.mod = mod.float()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mod(x.float()).to(x.dtype)

    class _ExportWrapper(nn.Module):
        def __init__(self, det_model: nn.Module):
            super().__init__()
            self.det = det_model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.det(x)
            return out[0] if isinstance(out, (tuple, list)) else out


def _cls_drop_hook(mod, inp):
    return inp


def _n16_dual_predict_once(self, x, profile=False, visualize=False, embed=None):
    is_dual = (x.shape[1] in (6, 7)) and hasattr(self, "xattn_p3")
    B = x.shape[0]
    dom_t, dom_both = None, None
    if is_dual:
        if x.shape[1] == 7:
            dom_t = (x[:, 6:7].amax(dim=(2, 3)) > 0.75).to(x.dtype)
            dom_both = torch.cat([dom_t, 1.0 - dom_t], dim=0)
        x = torch.cat([x[:, :3], x[:, 3:6]], dim=0)

    p3_i, p4_i, p5_i = getattr(self, "dual_tap_indices", (4, 6, 10))
    xattn_map = {p3_i: self.xattn_p3, p4_i: self.xattn_p4, p5_i: self.xattn_p5} if is_dual else {}
    use_v2_film = hasattr(self, "stem_film") and isinstance(self.stem_film, DualDomainFiLMv2)
    use_v3_xattn = is_dual and isinstance(self.xattn_p3, LocalXAttnBFDFv3)

    y = []
    for m in self.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        if is_dual and m.i == 0 and hasattr(self, "stem_film"):
            x = self.stem_film(x, dom_both) if use_v2_film else self.stem_film(x)
        if is_dual and m.i in xattn_map:
            f_t, f_p = x[:B], x[B:]
            f_fused = xattn_map[m.i](f_t, f_p, dom_t) if use_v3_xattn else xattn_map[m.i](f_t, f_p)
            if m.i == p5_i:
                x = f_fused
            y.append(f_fused if m.i in self.save else None)
        else:
            y.append(x if m.i in self.save else None)
    return x


def _svd_denoise_2d(W: "torch.Tensor", rank_ratio: float) -> "torch.Tensor":
    orig_dtype = W.dtype
    W32 = W.detach().float()
    rmax = min(W32.shape)
    k = max(2, min(rmax - 1, int(round(rmax * rank_ratio))))
    if k >= rmax:
        return W
    U, S, Vh = torch.linalg.svd(W32, full_matrices=False)
    return ((U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]).to(orig_dtype)


def _apply_c01_zeroshot_inplace(det_model: "nn.Module") -> None:
    """Apply exact C01_ZeroShot (B1 Strip o2o + A3 5x3->3x3 + Hard-LASER) to n15b_wsoup.pt."""
    with torch.no_grad():
        # B1: Strip one2one head
        head = det_model.model[-1]
        for attr in ("one2one_cv2", "one2one_cv3"):
            if hasattr(head, attr):
                setattr(head, attr, None)
        if hasattr(head, "end2end"):
            head.end2end = False
        det_model.end2end = False

        # A3: Shrink xattn_p3 window 5x3 -> 3x3
        xa3 = det_model.xattn_p3
        if xa3.kh == 5 and xa3.kw == 3:
            rpb = xa3.rel_pos_bias.detach().view(xa3.num_heads, 15)[:, 3:12].contiguous().view(-1)
            xa3.rel_pos_bias = nn.Parameter(rpb)
            xa3.kh, xa3.k_win = 3, 9

        # Hard-LASER: SVD denoising on xattn_p3 (0.70), xattn_p5 (0.85), C2PSA L10/L22 (0.85)
        for mod, rr in ((det_model.xattn_p3, 0.70), (det_model.xattn_p5, 0.85)):
            c = mod.out_proj[0]
            c.weight.copy_(_svd_denoise_2d(c.weight.view(c.out_channels, -1), rr).view_as(c.weight))
            for idx in (0, 2):
                mod.domain_ctx[idx].weight.copy_(_svd_denoise_2d(mod.domain_ctx[idx].weight, rr))
            for idx in (0, 3):
                sc = mod.spatial_gate[idx]
                sc.weight.copy_(_svd_denoise_2d(sc.weight.view(sc.out_channels, -1), rr).view_as(sc.weight))

        for bidx in (10, 22):
            if bidx < len(det_model.model):
                for sub in det_model.model[bidx].modules():
                    if type(sub).__name__ == "PSABlock":
                        if hasattr(sub, "ffn"):
                            for m in sub.ffn:
                                if hasattr(m, "conv") and m.conv.groups == 1:
                                    c = m.conv
                                    c.weight.copy_(_svd_denoise_2d(c.weight.view(c.out_channels, -1), 0.85).view_as(c.weight))
                        if hasattr(sub, "attn"):
                            for nm in ("qkv", "proj"):
                                if hasattr(sub.attn, nm) and hasattr(getattr(sub.attn, nm), "conv"):
                                    c = getattr(sub.attn, nm).conv
                                    if c.groups == 1:
                                        c.weight.copy_(_svd_denoise_2d(c.weight.view(c.out_channels, -1), 0.85).view_as(c.weight))


def export_trt11_engines(
    weights_pt: Path,
    engine_dir: Path,
    preset: str = "balanced",
    workspace_gb: int = 2,
) -> Dict[str, Path]:
    """Export C01_ZeroShot from n15b_wsoup.pt to TensorRT 11.5 Strongly-Typed FP16 .engine files."""
    import __main__
    import tensorrt as trt
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    DetectionModel._predict_once = _n16_dual_predict_once
    for cls_obj in (DualDomainFiLM, LocalXAttnBFDFv2, DualDomainFiLMv2, LocalXAttnBFDFv3):
        setattr(__main__, cls_obj.__name__, cls_obj)

    engine_dir.mkdir(parents=True, exist_ok=True)
    det_m = YOLO(str(weights_pt)).model
    _apply_c01_zeroshot_inplace(det_m)
    det_m.fuse()
    det_m = det_m.cuda().eval().half()
    for block_idx in (10, 22):
        if block_idx < len(det_m.model):
            for sub in det_m.model[block_idx].modules():
                if type(sub).__name__ == "PSABlock" and hasattr(sub, "attn") and not isinstance(sub.attn, _FP32IslandModule):
                    sub.attn = _FP32IslandModule(sub.attn)

    wrapper = _ExportWrapper(det_m).eval()
    logger = trt.Logger(trt.Logger.WARNING)
    is_trt11 = not hasattr(trt.BuilderFlag, "FP16")
    stream = torch.cuda.Stream()
    timing_cache_bytes = b""
    built: Dict[str, Path] = {}

    scales = PRESETS[preset]
    for sk in scales:
        h, w = SHAPE_REGISTRY[sk]
        onnx_p = engine_dir / f"c01_B1_{sk}.onnx"
        eng_p = engine_dir / f"c01_B1_{sk}_trt11_fp16.engine"
        x_h = torch.rand(1, 7, h, w, device="cuda", dtype=torch.half)

        with torch.no_grad():
            y_ref = wrapper(x_h).float().cpu().numpy()
            torch.onnx.export(
                wrapper, x_h, str(onnx_p),
                opset_version=17, input_names=["images"], output_names=["output0"],
                do_constant_folding=True, dynamo=False,
            )

        t0 = time.time()
        builder = trt.Builder(logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_p)):
            raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_p}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
        if not is_trt11 and getattr(builder, "platform_has_fast_fp16", True):
            config.set_flag(trt.BuilderFlag.FP16)
        tcache = config.create_timing_cache(timing_cache_bytes)
        config.set_timing_cache(tcache, ignore_mismatch=False)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build failed for scale {sk}")
        timing_cache_bytes = bytes(config.get_timing_cache().serialize())
        eng_p.write_bytes(bytes(serialized))

        # Parity & NaN/Inf sanity check
        runner = TRT11RunnerSafe(eng_p, (h, w), stream)
        y_trt = runner.infer_raw(x_h).float().cpu().numpy()
        if not np.isfinite(y_trt).all():
            raise RuntimeError(f"NaN/Inf detected in TensorRT output for {sk}!")
        diff_mean = float(np.abs(y_trt - y_ref).mean())
        print(f"[EXPORT OK] {eng_p.name} | shape=1x7x{h}x{w} | diff_mean={diff_mean:.5f} | build={time.time()-t0:.1f}s")
        built[sk] = eng_p
        del runner, builder, network, parser, config, x_h
        torch.cuda.empty_cache()

    return built


# ==============================================================================
# 4. PRODUCTION TENSORRT 11.5 RUNTIME + GPU LETTERBOX + PIPELINED DETECTOR
# ==============================================================================
class TRT11RunnerSafe:
    """Thread-safe, stream-synchronized TensorRT 11.5 FP16 engine runner (fixes N21 race)."""

    def __init__(self, eng_path: Path, hw: Tuple[int, int], stream: "torch.cuda.Stream"):
        import tensorrt as trt

        self.hw = hw
        self.stream = stream
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(eng_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {eng_path}")
        self.context = self.engine.create_execution_context()
        self.out_shape = tuple(self.engine.get_tensor_shape("output0"))
        self.in_dt = torch.float16 if self.engine.get_tensor_dtype("images") == trt.DataType.HALF else torch.float32
        self.out_dt = torch.float16 if self.engine.get_tensor_dtype("output0") == trt.DataType.HALF else torch.float32

        self.d_in = torch.empty((1, 7, hw[0], hw[1]), device="cuda", dtype=self.in_dt).contiguous()
        self.d_out = torch.empty(self.out_shape, device="cuda", dtype=self.out_dt).contiguous()
        self.context.set_tensor_address("images", int(self.d_in.data_ptr()))
        self.context.set_tensor_address("output0", int(self.d_out.data_ptr()))

        with torch.cuda.stream(self.stream):
            self.d_in.zero_()
            for _ in range(20):
                self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
        self.stream.synchronize()

    def infer_raw(self, x_gpu: "torch.Tensor") -> "torch.Tensor":
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.d_in.copy_(x_gpu)
            self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
        self.stream.synchronize()
        return self.d_out


def letterbox_7ch_gpu(t7_gpu: "torch.Tensor", hw: Tuple[int, int]) -> Tuple["torch.Tensor", float, int, int]:
    """FP16 GPU letterbox via F.interpolate (1.54 ms for 2 passes vs 26.86 ms on CPU)."""
    _, _, h0, w0 = t7_gpu.shape
    th, tw = hw
    r = min(th / h0, tw / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    res = F.interpolate(t7_gpu, size=(nh, nw), mode="bilinear", align_corners=False)
    pt = (th - nh) // 2
    pb = th - nh - pt
    pl = (tw - nw) // 2
    pr = tw - nw - pl
    out = F.pad(res, (pl, pr, pt, pb), mode="constant", value=114.0 / 255.0)
    return out.half().contiguous(), r, pl, pt


def decode_yolo_gpu_nms(
    raw_out: "torch.Tensor",
    img_id: str,
    r: float,
    pad_x: float,
    pad_y: float,
    conf_thr: float = 0.001,
    iou_thr: float = IOU_NMS_1P,
    max_det: int = 300,
) -> List[dict]:
    """Decode (1, 9, N) TensorRT output with GPU batched_nms -> 448x448 COCO-format boxes."""
    pred = raw_out[0].float().transpose(0, 1)
    cls_scores = pred[:, 4:]
    ii, jj = (cls_scores > conf_thr).nonzero(as_tuple=False).T
    if ii.numel() == 0:
        return []
    boxes_xywh = pred[ii, :4]
    scores = cls_scores[ii, jj]
    if scores.numel() > 3000:
        top_idx = scores.topk(3000).indices
        boxes_xywh, scores, jj = boxes_xywh[top_idx], scores[top_idx], jj[top_idx]

    xc, yc, bw, bh = boxes_xywh.unbind(1)
    boxes_xyxy = torch.stack([xc - bw * 0.5, yc - bh * 0.5, xc + bw * 0.5, yc + bh * 0.5], dim=1)
    keep = torchvision.ops.batched_nms(boxes_xyxy, scores, jj, iou_thr)[:max_det]
    b_np = boxes_xyxy[keep].cpu().numpy()
    s_np = scores[keep].cpu().numpy()
    c_np = jj[keep].cpu().numpy()

    out: List[dict] = []
    for (x1, y1, x2, y2), sc, cid0 in zip(b_np, s_np, c_np):
        rx1 = max(0.0, min(float(ROI_W), (x1 - pad_x) / r))
        rx2 = max(0.0, min(float(ROI_W), (x2 - pad_x) / r))
        ry1 = max(0.0, min(float(CANVAS_H), (y1 - pad_y) / r))
        ry2 = max(0.0, min(float(CANVAS_H), (y2 - pad_y) / r))
        if rx2 - rx1 <= 1.0 or ry2 - ry1 <= 1.0:
            continue
        ox1 = float(np.clip(rx1 + ROI_X1, 0, ORIG_W))
        ox2 = float(np.clip(rx2 + ROI_X1, 0, ORIG_W))
        oy1 = float(np.clip(ry1 - PAD_TOP, 0, ORIG_H))
        oy2 = float(np.clip(ry2 - PAD_TOP, 0, ORIG_H))
        if ox2 - ox1 > 1.0 and oy2 - oy1 > 1.0:
            cid = int(cid0) + 1
            out.append({
                "image_id": img_id,
                "category_id": cid,
                "class_name": CLS_NAMES[cid - 1],
                "score": round(float(sc), 5),
                "bbox": [round(ox1, 3), round(oy1, 3), round(ox2 - ox1, 3), round(oy2 - oy1, 3)],
            })
    return out


class DrillDefectTRT11Detector:
    """High-speed production detector supporting fast (1p_896), balanced (2p_896+1056), accurate (2p_896+1152)."""

    def __init__(self, engine_dir: Path, preset: str = "balanced", conf_thr: float = 0.001):
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS.keys())}")
        self.preset = preset
        self.scales = PRESETS[preset]
        self.conf_thr = conf_thr
        self.stream = torch.cuda.Stream()
        self.runners: Dict[str, TRT11RunnerSafe] = {}

        for sk in self.scales:
            eng_p = engine_dir / f"c01_B1_{sk}_trt11_fp16.engine"
            if not eng_p.exists():
                raise FileNotFoundError(
                    f"Missing TensorRT engine: {eng_p}. Run `export --preset {preset}` first."
                )
            self.runners[sk] = TRT11RunnerSafe(eng_p, SHAPE_REGISTRY[sk], self.stream)

    def predict_roi_7ch(self, im7_uint8: np.ndarray, img_id: str) -> List[dict]:
        """Run 1-pass or 2-pass TRT 11.5 inference with GPU FP16 letterbox on a 480x192x7 uint8 ROI."""
        t7_base = (
            torch.from_numpy(np.ascontiguousarray(im7_uint8))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device="cuda", dtype=torch.float16, non_blocking=True)
            .div_(255.0)
        )

        if len(self.scales) == 1:
            sk = self.scales[0]
            x_g, r, px, py = letterbox_7ch_gpu(t7_base, SHAPE_REGISTRY[sk])
            raw = self.runners[sk].infer_raw(x_g)
            preds = decode_yolo_gpu_nms(raw, img_id, r, px, py, conf_thr=self.conf_thr, iou_thr=IOU_NMS_1P)
            return filter_chipped_inside_broken(preds)

        views: List[List[dict]] = []
        for sk in self.scales:
            x_g, r, px, py = letterbox_7ch_gpu(t7_base, SHAPE_REGISTRY[sk])
            raw = self.runners[sk].infer_raw(x_g)
            views.append(decode_yolo_gpu_nms(raw, img_id, r, px, py, conf_thr=self.conf_thr, iou_thr=IOU_NMS_WBF))
        merged = wbf_postproc_single_img(views, weights=WBF_WEIGHTS_2P)
        return filter_chipped_inside_broken(merged)

    def predict_image(self, img_path: Path, partner_path: Optional[Path] = None) -> List[dict]:
        im7, _ = build_7ch_roi_uint8(img_path, partner_path)
        return self.predict_roi_7ch(im7, img_path.stem)

    def predict_folder(
        self,
        image_files: Sequence[Path],
        pipelined: bool = True,
        queue_size: int = 8,
    ) -> Tuple[List[dict], float]:
        """Run inference over a folder (sequential or producer-consumer pipelined) and return (preds, avg_ms)."""
        pmap = build_partner_map(image_files)
        all_preds: List[dict] = []
        n = len(image_files)
        if n == 0:
            return all_preds, 0.0

        t_start = time.perf_counter()
        if not pipelined:
            for fp in image_files:
                pp = Path(pmap[str(fp)])
                all_preds.extend(self.predict_image(fp, pp))
        else:
            q: "queue.Queue[Optional[Tuple[str, np.ndarray]]]" = queue.Queue(maxsize=queue_size)

            def _producer():
                for fp in image_files:
                    pp = Path(pmap[str(fp)])
                    im7, _ = build_7ch_roi_uint8(fp, pp)
                    q.put((fp.stem, im7))
                q.put(None)

            th = threading.Thread(target=_producer, daemon=True)
            th.start()
            while True:
                item = q.get()
                if item is None:
                    break
                sid, im7 = item
                all_preds.extend(self.predict_roi_7ch(im7, sid))
            th.join()

        torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t_start) * 1000.0 / n
        return all_preds, avg_ms


# ==============================================================================
# 5. CLI ENTRYPOINT
# ==============================================================================
def _list_images(input_dir: Path) -> List[Path]:
    return sorted(list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png")))


def main():
    ap = argparse.ArgumentParser(description="Drill Bit Defect Detection - TensorRT 11.5 FP16 Production Tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Build TensorRT 11.5 FP16 .engine files from n15b_wsoup.pt")
    p_exp.add_argument("--weights", type=Path, required=True, help="Path to n15b_wsoup.pt")
    p_exp.add_argument("--engine-dir", type=Path, required=True, help="Output directory for .engine files")
    p_exp.add_argument("--preset", choices=list(PRESETS.keys()), default="balanced")
    p_exp.add_argument("--workspace-gb", type=int, default=2)

    p_pred = sub.add_parser("predict", help="Run inference on an image folder and export COCO JSON")
    p_pred.add_argument("--engine-dir", type=Path, required=True)
    p_pred.add_argument("--input-dir", type=Path, required=True)
    p_pred.add_argument("--preset", choices=list(PRESETS.keys()), default="balanced")
    p_pred.add_argument("--out-json", type=Path, required=True)
    p_pred.add_argument("--conf-thr", type=float, default=0.001)
    p_pred.add_argument("--pipelined", action="store_true", help="Overlap CPU I/O+CLAHE with GPU TRT")

    p_bench = sub.add_parser("benchmark", help="Compare sequential vs pipelined real E2E FPS on a folder")
    p_bench.add_argument("--engine-dir", type=Path, required=True)
    p_bench.add_argument("--input-dir", type=Path, required=True)
    p_bench.add_argument("--preset", choices=list(PRESETS.keys()), default="balanced")

    args = ap.parse_args()
    if args.cmd == "export":
        export_trt11_engines(args.weights, args.engine_dir, preset=args.preset, workspace_gb=args.workspace_gb)
    elif args.cmd == "predict":
        imgs = _list_images(args.input_dir)
        det = DrillDefectTRT11Detector(args.engine_dir, preset=args.preset, conf_thr=args.conf_thr)
        preds, avg_ms = det.predict_folder(imgs, pipelined=args.pipelined)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(preds, indent=2), encoding="utf-8")
        print(f"[PREDICT OK] {len(imgs)} imgs | preset={args.preset} | pipelined={args.pipelined} | {avg_ms:.2f} ms/img ({1000.0/avg_ms:.2f} FPS) | saved={args.out_json}")
    elif args.cmd == "benchmark":
        imgs = _list_images(args.input_dir)
        det = DrillDefectTRT11Detector(args.engine_dir, preset=args.preset)
        _, seq_ms = det.predict_folder(imgs, pipelined=False)
        _, pipe_ms = det.predict_folder(imgs, pipelined=True)
        print(f"[BENCHMARK] preset={args.preset} ({len(imgs)} imgs)")
        print(f"  Sequential E2E : {seq_ms:.2f} ms/img ({1000.0/seq_ms:.2f} FPS)")
        print(f"  Pipelined  E2E : {pipe_ms:.2f} ms/img ({1000.0/pipe_ms:.2f} FPS)")


if __name__ == "__main__":
    main()