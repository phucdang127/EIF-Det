#!/usr/bin/env python3
"""
Local Audit Script cho bài toán Drill Bit Defect Detection (Dual-Stream 7ch YOLO26l)
====================================================================================
Thực hiện 3 tác vụ chẩn đoán cốt lõi ở local:
  1. [eval_check]     Kiểm chứng bug one2one vs one2many trên n16a_clean_late_wsoup.pt
                      (so sánh trực tiếp forward one2many+NMS vs one2one, chấm Official COCO 101-pt).
  2. [label_audit]    Dùng N15b (model mạnh nhất) quét tập Train 4,400 ảnh để lọc:
                      - SPLIT_OR_MERGE (chẻ đôi / gộp box trên Severe_Rust & Scratched)
                      - MISSING_LABEL_FP (nghi sót nhãn: model tự tin >=0.70 nhưng không có GT)
                      - UNMATCHED_GT_FN (nghi nhãn sai/mờ: có GT nhưng N15b không bắt được)
                      - LOC_MISMATCH (0.10 <= IoU < 0.50 với score >= 0.40)
                      Xuất CSV + ảnh contact-sheet trực quan (GT xanh lá vs Pred đỏ).
  3. [specimen_stats] Thống kê số lượng mũi khoan vật lý (Sxxx) duy nhất, effective sample size,
                      và độ lệch nhãn giữa cặp ảnh Bright <-> Dark trong tập Train/Val/Test.

Ví dụ chạy trên Windows/Linux:
  # 1) Chạy đủ cả 3 audit (mặc định):
  python audit_local_n16_and_labels.py ^
      --data-root "D:/NEW_EXPER/drill-yolo-score" ^
      --n15b-pt "D:/NEW_EXPER/new_exper/n15b_wsoup.pt" ^
      --n16a-pt "D:/NEW_EXPER/new_exper/n16a_clean_late_wsoup.pt" ^
      --out-dir "D:/NEW_EXPER/new_exper/eval_outputs/local_audit_out"

  # 2) Chỉ kiểm tra bug one2one/one2many trên N16a:
  python audit_local_n16_and_labels.py --mode eval_check --data-root ... --n16a-pt ...

  # 3) Chỉ quét nhiễu nhãn tập train + thống kê mũi khoan:
  python audit_local_n16_and_labels.py --mode specimen_stats label_audit --data-root ... --n15b-pt ...
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

# ==============================================================================
# 1. HẰNG SỐ DỮ LIỆU & ACTIVE-ROI (KHỚP 100% N8a / N10 / N15 / N16)
# ==============================================================================
CLASS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]
NUM_CLASSES = len(CLASS_NAMES)
ORIG_H, ORIG_W = 448, 448
ROI_X1, ROI_X2 = 128, 320
ROI_W = ROI_X2 - ROI_X1  # 192
PAD_TOP, PAD_BOT = 16, 16
ROI_H = ORIG_H + PAD_TOP + PAD_BOT  # 480
DEFAULT_EVAL_HW = (960, 384)


# ==============================================================================
# 2. ĐỊNH NGHĨA CÁC MODULE TÙY CHỈNH (ĐỂ torch.load / YOLO LOAD ĐƯỢC N15b & N16a)
# ==============================================================================
class DualDomainFiLM(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        hidden = max(16, channels // 2)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=(2, 3))
        sd = x.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        stats = torch.cat([mu, sd], dim=1)
        gb = self.mlp(stats).unsqueeze(-1).unsqueeze(-1)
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
        self.out_proj = nn.Sequential(
            nn.Conv2d(dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.rel_pos_bias = nn.Parameter(torch.zeros(1, num_heads, 1, self.k_win))
        gate_mid = max(32, channels // 4)
        self.domain_ctx = nn.Sequential(
            nn.Linear(channels * 2, gate_mid),
            nn.SiLU(inplace=True),
            nn.Linear(gate_mid, channels),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 3, gate_mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(gate_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

    def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_target.shape
        N = H * W
        nh, hd = self.num_heads, self.head_dim
        qt = self.norm_t(f_target)
        kp = self.norm_p(f_partner)
        q = self.q_proj(qt).view(B, nh, hd, N).permute(0, 1, 3, 2)
        k = self.k_proj(kp)
        v = self.v_proj(kp)
        pad = (self.kh // 2, self.kw // 2)
        k_win = F.unfold(k, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
        v_win = F.unfold(v, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
        attn_logits = (q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale + self.rel_pos_bias
        attn = F.softmax(attn_logits, dim=-1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=-2).permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W)
        out = self.out_proj(out)
        gap_t = f_target.mean(dim=(2, 3))
        gap_p = f_partner.mean(dim=(2, 3))
        dom_w = self.domain_ctx(torch.cat([gap_t, gap_t - gap_p], dim=1)).unsqueeze(-1).unsqueeze(-1)
        sp_gate = self.spatial_gate(torch.cat([f_target, out, f_target - f_partner], dim=1))
        return f_target + self.gamma * (dom_w * sp_gate * out)


class DualDomainFiLMv2(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        hidden = max(16, channels // 2)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2 + 1, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, is_dark: Optional[torch.Tensor] = None) -> torch.Tensor:
        mu = x.mean(dim=(2, 3))
        sd = x.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        if is_dark is None:
            dom = torch.full((x.shape[0], 1), 0.5, device=x.device, dtype=x.dtype)
        else:
            dom = is_dark.to(device=x.device, dtype=x.dtype).view(x.shape[0], 1)
        stats = torch.cat([mu, sd, dom], dim=1)
        gb = self.mlp(stats).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class LocalXAttnBFDFv3(nn.Module):
    def __init__(self, channels: int = 512, dim: int = 64, num_heads: int = 2,
                 window_hw=(5, 3), gamma_init: float = 0.10,
                 partner_drop_p: float = 0.20,
                 partner_drop_p_bright: float = 0.25,
                 partner_drop_p_dark: float = 0.20):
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
        self.out_proj = nn.Sequential(
            nn.Conv2d(dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.rel_pos_bias = nn.Parameter(torch.zeros(num_heads * self.k_win))
        gate_mid = max(32, channels // 4)
        self.domain_ctx = nn.Sequential(
            nn.Linear(channels * 2 + 1, gate_mid),
            nn.SiLU(inplace=True),
            nn.Linear(gate_mid, channels),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 3, gate_mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(gate_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.full((channels,), gamma_init))

    def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor,
                is_dark: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = f_target.shape
        N = H * W
        nh, hd = self.num_heads, self.head_dim
        qt = self.norm_t(f_target)
        kp = self.norm_p(f_partner)
        q = self.q_proj(qt).view(B, nh, hd, N).permute(0, 1, 3, 2)
        k = self.k_proj(kp)
        v = self.v_proj(kp)
        pad = (self.kh // 2, self.kw // 2)
        k_win = F.unfold(k, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
        v_win = F.unfold(v, kernel_size=(self.kh, self.kw), padding=pad).view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
        rpb = self.rel_pos_bias.view(1, nh, 1, self.k_win)
        attn_logits = (q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale + rpb
        attn = F.softmax(attn_logits, dim=-1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=-2).permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W)
        out = self.out_proj(out)
        gap_t = f_target.mean(dim=(2, 3))
        gap_p = f_partner.mean(dim=(2, 3))
        if is_dark is None:
            dom_bit = torch.full((B, 1), 0.5, device=f_target.device, dtype=f_target.dtype)
        else:
            dom_bit = is_dark.to(device=f_target.device, dtype=f_target.dtype).view(B, 1)
        dom_w = self.domain_ctx(torch.cat([gap_t, gap_t - gap_p, dom_bit], dim=1)).unsqueeze(-1).unsqueeze(-1)
        sp_gate = self.spatial_gate(torch.cat([f_target, out, f_target - f_partner], dim=1))
        return f_target + self.gamma.view(1, -1, 1, 1) * (dom_w * sp_gate * out)


class AxialStripContext2d(nn.Module):
    def __init__(self, channels: int, k_vert: int = 15, k_horiz: int = 7):
        super().__init__()
        self.dw_v = nn.Conv2d(channels, channels, kernel_size=(k_vert, 1), padding=(k_vert // 2, 0), groups=channels, bias=False)
        self.dw_h = nn.Conv2d(channels, channels, kernel_size=(1, k_horiz), padding=(0, k_horiz // 2), groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = self.pw(self.act(self.bn(self.dw_v(x) + self.dw_h(x))))
        return x + self.gamma * ctx


def _cls_drop_hook(mod, inp):
    return inp


def _dual_predict_once(self, x, profile=False, visualize=False, embed=None):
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

    detect_idx = len(self.model) - 1
    y = []
    for m in self.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        if m.i == detect_idx and isinstance(x, (list, tuple)):
            if hasattr(self, "axial_p4") and hasattr(self, "axial_p5") and len(x) >= 3:
                x = [x[0], self.axial_p4(x[1]), self.axial_p5(x[2])] + list(x[3:])
            if getattr(self, "_return_neck_feats_only", False):
                return list(x)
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


def register_dual_patches():
    """Gắn patch _predict_once cho Ultralytics DetectionModel để chạy được checkpoint 7-ch."""
    from ultralytics.nn.tasks import DetectionModel
    for attr in (
        "_n7_dual_predict_once", "_n8a_dual_predict_once", "_n10_dual_predict_once",
        "_n14_dual_predict_once", "_n15_dual_predict_once", "_n16_dual_predict_once",
        "_predict_once",
    ):
        setattr(DetectionModel, attr, _dual_predict_once)


# ==============================================================================
# 3. TIỆN ÍCH DỮ LIỆU, TÁI TẠO SPLIT N8a/N15/N16 & TIỀN XỬ LÝ 7 KÊNH
# ==============================================================================
def resolve_split_dirs(root: Path, split: str) -> Tuple[Path, Path]:
    candidates = [
        (root / "images" / split, root / "labels" / split),
        (root / split / "images", root / split / "labels"),
    ]
    for img_d, lbl_d in candidates:
        if img_d.exists():
            return img_d, lbl_d
    raise FileNotFoundError(f"Không tìm thấy thư mục ảnh cho split='{split}' trong {root}")


def parse_ids(fname: str) -> Tuple[str, str, str, str]:
    stem = Path(fname).stem
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", stem)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    dom = "dark" if "_dark_" in stem.lower() else "bright"
    return stem.split("_")[0], dom, "0", "0"


def build_exact_n8a_train_val_split(data_root: Path):
    """Tái tạo đúng split Train (4,400) & TRUE-VAL (384) của N8a/N10/N15/N16."""
    pool_items = []
    for sp in ("train", "val"):
        img_d, lbl_d = resolve_split_dirs(data_root, sp)
        for p in sorted(list(img_d.glob("*.jpg")) + list(img_d.glob("*.png"))):
            pool_items.append((p, lbl_d / f"{p.stem}.txt"))

    by_sid_cap = defaultdict(list)
    group_cls = defaultdict(Counter)
    total_cls = Counter()
    for img_p, lbl_p in pool_items:
        sid, dom, cap, crop = parse_ids(img_p.name)
        by_sid_cap[(sid, cap)].append((img_p, lbl_p))
        if lbl_p.exists():
            for ln in lbl_p.read_text().strip().splitlines():
                ps = ln.split()
                if len(ps) >= 5:
                    c = int(ps[0])
                    group_cls[(sid, cap)][c] += 1
                    total_cls[c] += 1

    all_sids = sorted(set(k[0] for k in by_sid_cap))
    best_val_keys, best_score = None, 1e9
    for try_seed in range(200, 260):
        rng = random.Random(try_seed)
        sids = list(all_sids)
        rng.shuffle(sids)
        val_keys = set()
        unseen_target = int(len(pool_items) * 0.04)
        cur = 0
        unseen_sids = set()
        for s in sids:
            s_keys = [k for k in by_sid_cap if k[0] == s]
            s_cnt = sum(len(by_sid_cap[k]) for k in s_keys)
            if cur + s_cnt <= unseen_target + 32:
                val_keys.update(s_keys)
                unseen_sids.add(s)
                cur += s_cnt
            if cur >= unseen_target:
                break
        seen_target = int(len(pool_items) * 0.04)
        cur_seen = 0
        multi_cap_sids = [s for s in sids if s not in unseen_sids and len([k for k in by_sid_cap if k[0] == s]) >= 2]
        rng.shuffle(multi_cap_sids)
        for s in multi_cap_sids:
            s_keys = sorted([k for k in by_sid_cap if k[0] == s])
            pick_k = rng.choice(s_keys)
            if cur_seen + len(by_sid_cap[pick_k]) <= seen_target + 32:
                val_keys.add(pick_k)
                cur_seen += len(by_sid_cap[pick_k])
            if cur_seen >= seen_target:
                break
        val_cnt = sum(len(by_sid_cap[k]) for k in val_keys)
        if not (352 <= val_cnt <= 416):
            continue
        val_cls = Counter()
        for k in val_keys:
            val_cls.update(group_cls[k])
        target_ratio = val_cnt / len(pool_items)
        score = sum(abs((val_cls[c] / max(1, total_cls[c])) - target_ratio) for c in range(NUM_CLASSES))
        if score < best_score:
            best_score = score
            best_val_keys = val_keys

    train_items, val_items = [], []
    for k, items in sorted(by_sid_cap.items()):
        if k in best_val_keys:
            val_items.extend(items)
        else:
            train_items.extend(items)

    test_img_d, test_lbl_d = resolve_split_dirs(data_root, "test")
    test_items = [
        (p, test_lbl_d / f"{p.stem}.txt")
        for p in sorted(list(test_img_d.glob("*.jpg")) + list(test_img_d.glob("*.png")))
    ]
    return train_items, val_items, test_items


def build_partner_map(items: List[Tuple[Path, Path]]) -> Dict[str, Path]:
    by_key = {}
    for img_p, _ in items:
        sid, dom, cap, crop = parse_ids(img_p.name)
        by_key[(sid, dom, cap, crop)] = img_p
    pmap = {}
    for img_p, _ in items:
        sid, dom, cap, crop = parse_ids(img_p.name)
        other = "dark" if dom == "bright" else "bright"
        pmap[str(img_p)] = by_key.get((sid, other, cap, crop), img_p)
    return pmap


def load_gt_448(items: List[Tuple[Path, Path]]) -> Dict[str, List[dict]]:
    gt = {}
    for img_p, lbl_p in items:
        boxes = []
        if lbl_p.exists():
            for ln in lbl_p.read_text().strip().splitlines():
                ps = ln.split()
                if len(ps) >= 5:
                    cls = int(ps[0])
                    if 0 <= cls < NUM_CLASSES:
                        xc, yc, w, h = map(float, ps[1:5])
                        boxes.append({
                            "category_id": cls,
                            "bbox": [(xc - w / 2) * ORIG_W, (yc - h / 2) * ORIG_H, w * ORIG_W, h * ORIG_H],
                        })
        gt[img_p.stem] = boxes
    return gt


def crop_and_pad_roi(img_bgr: np.ndarray) -> np.ndarray:
    cropped = img_bgr[:, ROI_X1:ROI_X2]
    return cv2.copyMakeBorder(cropped, PAD_TOP, PAD_BOT, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def apply_dark_clahe(bgr_img: np.ndarray, fname: str, clip_limit: float = 2.0) -> np.ndarray:
    if "_dark_" in fname.lower():
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
        enh = clahe.apply(bgr_img[:, :, 0])
        return np.stack([enh, enh, enh], axis=2)
    return bgr_img


def prepare_7ch_tensor(img_p: Path, partner_p: Path, eval_hw=(960, 384), hflip: bool = False) -> torch.Tensor:
    im_t = cv2.imread(str(img_p))
    im_p = cv2.imread(str(partner_p)) if partner_p.exists() else im_t.copy()
    im_t = apply_dark_clahe(crop_and_pad_roi(im_t), img_p.name)
    im_p = apply_dark_clahe(crop_and_pad_roi(im_p), partner_p.name)

    th, tw = eval_hw
    im_t = cv2.resize(im_t, (tw, th), interpolation=cv2.INTER_LINEAR)
    im_p = cv2.resize(im_p, (tw, th), interpolation=cv2.INTER_LINEAR)
    if hflip:
        im_t = np.ascontiguousarray(im_t[:, ::-1])
        im_p = np.ascontiguousarray(im_p[:, ::-1])

    # BGR -> RGB, [0, 1]
    t_rgb = im_t[:, :, ::-1].astype(np.float32) / 255.0
    p_rgb = im_p[:, :, ::-1].astype(np.float32) / 255.0
    is_dark = 1.0 if "_dark_" in img_p.name.lower() else 0.0
    dom_ch = np.full((th, tw, 1), is_dark, dtype=np.float32)
    x7 = np.concatenate([t_rgb, p_rgb, dom_ch], axis=2)  # (H, W, 7)
    return torch.from_numpy(x7).permute(2, 0, 1).contiguous()


def map_eval_xyxy_to_448_xywh(xyxy: np.ndarray, eval_hw=(960, 384), unflip_x: bool = False) -> List[float]:
    th, tw = eval_hw
    x1, y1, x2, y2 = xyxy.tolist()
    # Map từ không gian eval (tw x th) về ROI (192 x 480)
    rx1 = x1 * (ROI_W / float(tw))
    rx2 = x2 * (ROI_W / float(tw))
    ry1 = y1 * (ROI_H / float(th))
    ry2 = y2 * (ROI_H / float(th))
    if unflip_x:
        rx1, rx2 = ROI_W - rx2, ROI_W - rx1
    # Map từ ROI (192 x 480) về ảnh gốc 448x448
    ox1 = float(np.clip(rx1 + ROI_X1, 0.0, ORIG_W))
    ox2 = float(np.clip(rx2 + ROI_X1, 0.0, ORIG_W))
    oy1 = float(np.clip(ry1 - PAD_TOP, 0.0, ORIG_H))
    oy2 = float(np.clip(ry2 - PAD_TOP, 0.0, ORIG_H))
    return [ox1, oy1, max(0.0, ox2 - ox1), max(0.0, oy2 - oy1)]


# ==============================================================================
# 4. DIRECT FORWARD CHO CẢ one2many VÀ one2one (BỎ QUA MỌI MẬP MỜ CỦA m.val)
# ==============================================================================
def _decode_o2m_or_o2o_raw(head, feats: List[torch.Tensor], branch: str, eval_hw=(960, 384)):
    """
    Decode trực tiếp từ neck features qua head Detect của YOLO26l.
    Trả về boxes_xyxy (B, N, 4) và scores (B, N, C) theo tọa độ pixel eval_hw.
    """
    from ultralytics.utils.tal import dist2bbox, make_anchors

    B = feats[0].shape[0]
    nc = head.nc
    reg_max = getattr(head, "reg_max", 1)

    if branch == "o2o" and hasattr(head, "one2one_cv2") and hasattr(head, "one2one_cv3"):
        cv2_list, cv3_list = head.one2one_cv2, head.one2one_cv3
    else:
        cv2_list, cv3_list = head.cv2, head.cv3

    box_outs = [cv2_list[i](feats[i]) for i in range(len(feats))]
    cls_outs = [cv3_list[i](feats[i]) for i in range(len(feats))]

    anchor_pts, stride_t = make_anchors(feats, head.stride, 0.5)
    anchor_pts = anchor_pts.to(feats[0].device, feats[0].dtype)
    stride_t = stride_t.to(feats[0].device, feats[0].dtype)

    box_cat = torch.cat([b.view(B, 4 * reg_max, -1) for b in box_outs], dim=2)  # (B, 4*reg_max, N)
    cls_cat = torch.cat([c.view(B, nc, -1) for c in cls_outs], dim=2)           # (B, nc, N)

    if reg_max > 1 and hasattr(head, "dfl"):
        box_dist = head.dfl(box_cat)  # (B, 4, N)
    else:
        box_dist = box_cat  # (B, 4, N)

    # dist2bbox expects (B, 4, N) and anchor_pts (2, N) -> xyxy in stride space
    boxes = dist2bbox(box_dist, anchor_pts.T.unsqueeze(0), xywh=False, dim=1) * stride_t.T.unsqueeze(0)
    boxes = boxes.permute(0, 2, 1).contiguous()           # (B, N, 4)
    scores = cls_cat.sigmoid().permute(0, 2, 1).contiguous()  # (B, N, C)
    return boxes, scores


@torch.no_grad()
def run_direct_inference(
    pt_path: Path,
    items: List[Tuple[Path, Path]],
    branch: str = "o2m",
    eval_hw=(960, 384),
    conf_thr: float = 0.001,
    iou_nms: float = 0.55,
    max_det: int = 300,
    batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[List[dict], dict]:
    """
    Chạy forward trực tiếp qua backbone+neck -> decode rõ ràng nhánh 'o2m' hoặc 'o2o'.
    Với 'o2m': lọc conf_thr rồi chạy batched_nms(iou_nms).
    Với 'o2o': lấy top-max_det theo score KHÔNG dùng NMS (chuẩn end2end).
    """
    from ultralytics import YOLO

    register_dual_patches()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    y = YOLO(str(pt_path))
    model = y.model.to(dev).eval()
    head = model.model[-1]
    pmap = build_partner_map(items)

    preds_448 = []
    raw_cand_total = 0
    post_box_total = 0

    model._return_neck_feats_only = True
    try:
        for i0 in range(0, len(items), batch_size):
            batch_items = items[i0:i0 + batch_size]
            xs = [prepare_7ch_tensor(ip, pmap[str(ip)], eval_hw=eval_hw, hflip=False) for ip, _ in batch_items]
            x = torch.stack(xs, dim=0).to(dev)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model._predict_once(x)
                    boxes_b, scores_b = _decode_o2m_or_o2o_raw(head, feats, branch=branch, eval_hw=eval_hw)
            else:
                feats = model._predict_once(x)
                boxes_b, scores_b = _decode_o2m_or_o2o_raw(head, feats, branch=branch, eval_hw=eval_hw)

            boxes_b = boxes_b.float().cpu()
            scores_b = scores_b.float().cpu()

            for bi, (img_p, _) in enumerate(batch_items):
                boxes = boxes_b[bi]    # (N, 4)
                scores = scores_b[bi]  # (N, C)
                if branch == "o2o":
                    # End2end: mỗi anchor lấy best class (hoặc multi-label topk) không NMS
                    max_s, cls_idx = scores.max(dim=1)
                    keep_m = max_s >= conf_thr
                    raw_cand_total += int(keep_m.sum().item())
                    if keep_m.any():
                        b_k = boxes[keep_m]
                        s_k = max_s[keep_m]
                        c_k = cls_idx[keep_m]
                        if len(s_k) > max_det:
                            topv, topi = torch.topk(s_k, max_det)
                            b_k, s_k, c_k = b_k[topi], topv, c_k[topi]
                        post_box_total += len(s_k)
                        for bb, sc, cl in zip(b_k.numpy(), s_k.numpy(), c_k.numpy()):
                            bbox448 = map_eval_xyxy_to_448_xywh(bb, eval_hw=eval_hw)
                            if bbox448[2] > 0.5 and bbox448[3] > 0.5:
                                preds_448.append({
                                    "image_id": img_p.stem,
                                    "category_id": int(cl),
                                    "bbox": bbox448,
                                    "score": float(sc),
                                })
                else:
                    # one2many: lấy mọi cặp (anchor, class) >= conf_thr rồi batched_nms
                    idx_a, idx_c = torch.where(scores >= conf_thr)
                    raw_cand_total += int(len(idx_a))
                    if len(idx_a) > 0:
                        b_k = boxes[idx_a]
                        s_k = scores[idx_a, idx_c]
                        c_k = idx_c
                        # Giới hạn tiền-NMS giống Ultralytics (max_nms=30000)
                        if len(s_k) > 30000:
                            topv, topi = torch.topk(s_k, 30000)
                            b_k, s_k, c_k = b_k[topi], topv, c_k[topi]
                        keep = batched_nms(b_k, s_k, c_k, iou_nms)[:max_det]
                        b_k, s_k, c_k = b_k[keep], s_k[keep], c_k[keep]
                        post_box_total += len(s_k)
                        for bb, sc, cl in zip(b_k.numpy(), s_k.numpy(), c_k.numpy()):
                            bbox448 = map_eval_xyxy_to_448_xywh(bb, eval_hw=eval_hw)
                            if bbox448[2] > 0.5 and bbox448[3] > 0.5:
                                preds_448.append({
                                    "image_id": img_p.stem,
                                    "category_id": int(cl),
                                    "bbox": bbox448,
                                    "score": float(sc),
                                })
    finally:
        model._return_neck_feats_only = False

    stats = {
        "branch": branch,
        "num_images": len(items),
        "avg_raw_cands_per_img": raw_cand_total / max(1, len(items)),
        "avg_post_boxes_per_img": post_box_total / max(1, len(items)),
        "total_preds": len(preds_448),
    }
    return preds_448, stats


# ==============================================================================
# 5. CHẤM ĐIỂM OFFICIAL COCO 101-POINT (448x448)
# ==============================================================================
def iou_xywh(b1, b2) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-9, w1 * h1 + w2 * h2 - inter)


def iop_iog_xywh(pred_b, gt_b) -> Tuple[float, float, float]:
    """Trả về (IoU, IoP = inter/area_pred, IoG = inter/area_gt)."""
    x1, y1, w1, h1 = pred_b
    x2, y2, w2, h2 = gt_b
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1, a2 = max(1e-9, w1 * h1), max(1e-9, w2 * h2)
    iou = inter / max(1e-9, a1 + a2 - inter)
    return iou, inter / a1, inter / a2


def compute_ap_101(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0.0, 1.0, 101)
    return float(np.mean(np.interp(x, mrec, mpre)))


def eval_coco_448(preds: List[dict], gt_dict: Dict[str, List[dict]], dom_filter: Optional[str] = None) -> dict:
    if dom_filter is not None:
        valid_ids = {k for k in gt_dict if (f"_{dom_filter}_" in k.lower())}
    else:
        valid_ids = set(gt_dict.keys())

    thresholds = np.linspace(0.50, 0.95, 10)
    ap_per_cls = {c: [] for c in range(NUM_CLASSES)}

    by_cls_gt = defaultdict(lambda: defaultdict(list))
    for img_id in valid_ids:
        for g in gt_dict[img_id]:
            by_cls_gt[g["category_id"]][img_id].append(g["bbox"])

    by_cls_pr = defaultdict(list)
    for p in preds:
        if p["image_id"] in valid_ids:
            by_cls_pr[p["category_id"]].append(p)

    for c in range(NUM_CLASSES):
        n_gt = sum(len(v) for v in by_cls_gt[c].values())
        if n_gt == 0:
            ap_per_cls[c] = [0.0] * len(thresholds)
            continue
        pr_c = sorted(by_cls_pr[c], key=lambda x: -x["score"])
        for thr in thresholds:
            matched = {im: [False] * len(bbs) for im, bbs in by_cls_gt[c].items()}
            tp = np.zeros(len(pr_c), dtype=np.float32)
            fp = np.zeros(len(pr_c), dtype=np.float32)
            for idx, p in enumerate(pr_c):
                im = p["image_id"]
                gts = by_cls_gt[c].get(im, [])
                best_iou, best_j = thr - 1e-9, -1
                for j, gbb in enumerate(gts):
                    if matched[im][j]:
                        continue
                    iv = iou_xywh(p["bbox"], gbb)
                    if iv >= best_iou:
                        best_iou, best_j = iv, j
                if best_j >= 0 and best_iou >= thr:
                    matched[im][best_j] = True
                    tp[idx] = 1.0
                else:
                    fp[idx] = 1.0
            tp_c = np.cumsum(tp)
            fp_c = np.cumsum(fp)
            rec = tp_c / max(1, n_gt)
            prec = tp_c / np.maximum(1e-9, tp_c + fp_c)
            ap_per_cls[c].append(compute_ap_101(rec, prec))

    ap50_cls = {CLASS_NAMES[c]: ap_per_cls[c][0] for c in range(NUM_CLASSES)}
    ap50 = float(np.mean([ap_per_cls[c][0] for c in range(NUM_CLASSES)]))
    ap50_95 = float(np.mean([np.mean(ap_per_cls[c]) for c in range(NUM_CLASSES)]))
    return {"mAP50": ap50, "mAP50_95": ap50_95, "per_class_50": ap50_cls}


def print_eval_summary(tag: str, preds: List[dict], gt_dict: Dict[str, List[dict]], stats: dict):
    r_all = eval_coco_448(preds, gt_dict, None)
    r_bri = eval_coco_448(preds, gt_dict, "bright")
    r_drk = eval_coco_448(preds, gt_dict, "dark")
    cls_str = " ".join(f"{k[:3]}={v:.3f}" for k, v in r_all["per_class_50"].items())
    print(
        f"[{tag:<32s}] ALL={r_all['mAP50']:.4f}/{r_all['mAP50_95']:.4f} | "
        f"BRI={r_bri['mAP50']:.4f} | DRK={r_drk['mAP50']:.4f} | {cls_str} | "
        f"raw/img={stats['avg_raw_cands_per_img']:.1f}, post/img={stats['avg_post_boxes_per_img']:.1f}"
    )


# ==============================================================================
# 6. JOB 1: KIỂM CHỨNG BUG one2one vs one2many
# ==============================================================================
def run_eval_check(args, val_items, test_items):
    print("\n" + "=" * 110)
    print("JOB 1: KIỂM CHỨNG ĐỘC LẬP NHÁNH one2many (NMS) VS one2one (END2END) — KHÔNG QUA m.val()")
    print("=" * 110)
    val_gt = load_gt_448(val_items)
    test_gt = load_gt_448(test_items)

    targets = []
    if args.n16a_pt and Path(args.n16a_pt).exists():
        targets.append(("N16a", Path(args.n16a_pt)))
    if args.n15b_pt and Path(args.n15b_pt).exists():
        targets.append(("N15b", Path(args.n15b_pt)))

    if not targets:
        print("[BỎ QUA] Không có checkpoint --n16a-pt hoặc --n15b-pt hợp lệ.")
        return

    for name, pt in targets:
        for split_name, items, gt in [("TRUE-VAL", val_items, val_gt), ("TEST", test_items, test_gt)]:
            for branch in ("o2m", "o2o"):
                preds, st = run_direct_inference(
                    pt, items, branch=branch, eval_hw=DEFAULT_EVAL_HW,
                    conf_thr=0.001, iou_nms=0.55, max_det=300,
                    batch_size=args.batch_size, device=args.device,
                )
                print_eval_summary(f"{name} | {split_name} | {branch}@960", preds, gt, st)


# ==============================================================================
# 7. JOB 2: QUÉT NHIỄU NHÃN TẬP TRAIN (TOP HIGH-DISCREPANCY SAMPLES + CONTACT SHEET)
# ==============================================================================
def draw_audit_tile(img_path: Path, gts: List[dict], preds: List[dict], title_lines: List[str], tile_size=(256, 360)) -> np.ndarray:
    im = cv2.imread(str(img_path))
    if im is None:
        im = np.zeros((ORIG_H, ORIG_W, 3), dtype=np.uint8)
    # Crop vào vùng mũi khoan (ROI_X1-16 .. ROI_X2+16) cho dễ soi chi tiết
    x0, x1 = max(0, ROI_X1 - 24), min(ORIG_W, ROI_X2 + 24)
    crop = im[:, x0:x1].copy()
    ch, cw = crop.shape[:2]

    # Vẽ GT màu XANH LÁ (BGR: 0, 220, 0)
    for g in gts:
        gx, gy, gw, gh = g["bbox"]
        p1 = (int(round(gx - x0)), int(round(gy)))
        p2 = (int(round(gx + gw - x0)), int(round(gy + gh)))
        cv2.rectangle(crop, p1, p2, (0, 230, 0), 2)
        cv2.putText(crop, f"GT:{CLASS_NAMES[g['category_id']][:3]}", (max(2, p1[0]), max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 0), 1, cv2.LINE_AA)

    # Vẽ Pred màu ĐỎ (BGR: 0, 40, 255)
    for p in preds:
        px, py, pw, ph = p["bbox"]
        p1 = (int(round(px - x0)), int(round(py)))
        p2 = (int(round(px + pw - x0)), int(round(py + ph)))
        cv2.rectangle(crop, p1, p2, (0, 40, 255), 2)
        lbl = f"P:{CLASS_NAMES[p['category_id']][:3]} {p['score']:.2f}"
        cv2.putText(crop, lbl, (max(2, p1[0]), min(ch - 4, p2[1] + 13)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 80, 255), 1, cv2.LINE_AA)

    tw, th = tile_size
    header_h = 46
    img_h = th - header_h
    resized = cv2.resize(crop, (tw, img_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((th, tw, 3), 24, dtype=np.uint8)
    canvas[header_h:, :] = resized
    for li, txt in enumerate(title_lines[:2]):
        cv2.putText(canvas, txt[:34], (6, 17 + li * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def save_contact_sheet(records: List[dict], img_lookup: Dict[str, Path], gt_dict: Dict[str, List[dict]],
                       pred_by_img: Dict[str, List[dict]], out_path: Path, max_items: int = 36, cols: int = 6):
    if not records:
        return
    sel = records[:max_items]
    tiles = []
    for r in sel:
        im_id = r["image_id"]
        p_vis = [p for p in pred_by_img[im_id] if p["score"] >= 0.25]
        t_lines = [
            f"{r['specimen_id']} {r['domain'][:3]} | {r['class_name'][:4]} {r['issue_type'][:11]}",
            f"sc={r['max_score']:.2f} iou={r['best_iou']:.2f} {r['detail'][:16]}",
        ]
        tiles.append(draw_audit_tile(img_lookup[im_id], gt_dict[im_id], p_vis, t_lines))

    rows = math.ceil(len(tiles) / cols)
    th, tw = tiles[0].shape[:2]
    grid = np.full((rows * th, cols * tw, 3), 16, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        rr, cc = divmod(idx, cols)
        grid[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = tile
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"  -> Đã xuất contact-sheet ({len(sel)} ảnh): {out_path}")


def run_label_audit(args, train_items, out_dir: Path):
    print("\n" + "=" * 110)
    print("JOB 2: QUÉT NHIỄU NHÃN & RANH GIỚI MƠ HỒ TRÊN TẬP TRAIN (4,400 ẢNH) BẰNG N15b")
    print("=" * 110)
    pt = Path(args.n15b_pt) if args.n15b_pt else None
    if not pt or not pt.exists():
        print("[BỎ QUA] Cần cung cấp --n15b-pt hợp lệ để quét tập train.")
        return

    gt_dict = load_gt_448(train_items)
    img_lookup = {ip.stem: ip for ip, _ in train_items}

    preds, st = run_direct_inference(
        pt, train_items, branch="o2m", eval_hw=DEFAULT_EVAL_HW,
        conf_thr=0.10, iou_nms=0.55, max_det=100,
        batch_size=args.batch_size, device=args.device,
    )
    print(f"Đã chạy inference Train ({len(train_items)} ảnh) | total_preds(>=0.10)={st['total_preds']}")

    pred_by_img = defaultdict(list)
    for p in preds:
        pred_by_img[p["image_id"]].append(p)

    audit_rows = []
    for img_p, _ in train_items:
        im_id = img_p.stem
        sid, dom, cap, crop = parse_ids(img_p.name)
        gts = gt_dict[im_id]
        prs = [p for p in pred_by_img[im_id] if p["score"] >= 0.25]

        # 1) Kiểm tra từng GT: UNMATCHED_GT_FN, SPLIT_BOX, LOC_MISMATCH
        for g in gts:
            cid = g["category_id"]
            cname = CLASS_NAMES[cid]
            same_cls_p = [p for p in prs if p["category_id"] == cid]
            if not same_cls_p:
                audit_rows.append({
                    "image_id": im_id, "specimen_id": sid, "domain": dom,
                    "issue_type": "UNMATCHED_GT_FN", "class_name": cname,
                    "gt_count": len(gts), "pred_count": len(prs),
                    "best_iou": 0.0, "max_score": 0.0, "severity": 1.0,
                    "detail": "N15b_miss_gt",
                })
                continue

            ious = [iop_iog_xywh(p["bbox"], g["bbox"]) for p in same_cls_p]
            best_idx = int(np.argmax([x[0] for x in ious]))
            best_iou, best_iop, best_iog = ious[best_idx]
            best_sc = same_cls_p[best_idx]["score"]

            # Kiểm tra SPLIT_BOX: có >= 2 pred cùng class nằm lọt trong GT (IoP >= 0.55)
            inside_preds = [p for p, (iv, iop, iog) in zip(same_cls_p, ious) if iop >= 0.55 and p["score"] >= 0.30]
            if len(inside_preds) >= 2 and best_iog < 0.72:
                audit_rows.append({
                    "image_id": im_id, "specimen_id": sid, "domain": dom,
                    "issue_type": "SPLIT_BOX", "class_name": cname,
                    "gt_count": len(gts), "pred_count": len(prs),
                    "best_iou": best_iou, "max_score": max(p["score"] for p in inside_preds),
                    "severity": float(len(inside_preds)) * (1.0 - best_iou),
                    "detail": f"split={len(inside_preds)}p_in_1gt",
                })
            elif best_iou < 0.10:
                audit_rows.append({
                    "image_id": im_id, "specimen_id": sid, "domain": dom,
                    "issue_type": "UNMATCHED_GT_FN", "class_name": cname,
                    "gt_count": len(gts), "pred_count": len(prs),
                    "best_iou": best_iou, "max_score": best_sc, "severity": 0.95,
                    "detail": "gt_no_overlap",
                })
            elif 0.10 <= best_iou < 0.50 and best_sc >= 0.40:
                audit_rows.append({
                    "image_id": im_id, "specimen_id": sid, "domain": dom,
                    "issue_type": "LOC_MISMATCH", "class_name": cname,
                    "gt_count": len(gts), "pred_count": len(prs),
                    "best_iou": best_iou, "max_score": best_sc,
                    "severity": best_sc * (0.55 - best_iou),
                    "detail": f"iop={best_iop:.2f},iog={best_iog:.2f}",
                })

        # 2) Kiểm tra từng Pred tự tin cao: MERGE_BOX hoặc MISSING_LABEL_FP
        for p in prs:
            cid = p["category_id"]
            cname = CLASS_NAMES[cid]
            same_cls_g = [g for g in gts if g["category_id"] == cid]
            if same_cls_g:
                metrics = [iop_iog_xywh(p["bbox"], g["bbox"]) for g in same_cls_g]
                covered_gts = [g for g, (iv, iop, iog) in zip(same_cls_g, metrics) if iog >= 0.60]
                max_iou = max(m[0] for m in metrics)
                if len(covered_gts) >= 2 and p["score"] >= 0.40:
                    audit_rows.append({
                        "image_id": im_id, "specimen_id": sid, "domain": dom,
                        "issue_type": "MERGE_BOX", "class_name": cname,
                        "gt_count": len(gts), "pred_count": len(prs),
                        "best_iou": max_iou, "max_score": p["score"],
                        "severity": p["score"] * len(covered_gts),
                        "detail": f"1p_covers_{len(covered_gts)}gt",
                    })
                    continue
            else:
                max_iou = 0.0

            # Nghi sót nhãn: pred tự tin >= 0.65 nhưng không trùng bất kỳ GT nào cùng class (IoU < 0.10)
            if p["score"] >= 0.65 and max_iou < 0.10:
                bg_tag = "empty_bg" if len(gts) == 0 else "has_other_gt"
                audit_rows.append({
                    "image_id": im_id, "specimen_id": sid, "domain": dom,
                    "issue_type": "MISSING_LABEL_FP", "class_name": cname,
                    "gt_count": len(gts), "pred_count": len(prs),
                    "best_iou": max_iou, "max_score": p["score"],
                    "severity": p["score"],
                    "detail": bg_tag,
                })

    # Ghi CSV tổng hợp
    csv_path = out_dir / "train_label_audit.csv"
    audit_rows.sort(key=lambda r: -r["severity"])
    fieldnames = ["image_id", "specimen_id", "domain", "issue_type", "class_name",
                  "gt_count", "pred_count", "best_iou", "max_score", "severity", "detail"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(audit_rows)

    cnt_type = Counter(r["issue_type"] for r in audit_rows)
    cnt_cls_type = Counter((r["issue_type"], r["class_name"]) for r in audit_rows)
    print(f"Tổng số ca nghi vấn trên tập Train: {len(audit_rows)} -> lưu tại {csv_path}")
    for itype, n in cnt_type.most_common():
        sub = ", ".join(f"{c}:{cnt_cls_type[(itype, c)]}" for c in CLASS_NAMES if cnt_cls_type[(itype, c)] > 0)
        print(f"  - {itype:<18s}: {n:4d} ca  ({sub})")

    # Xuất 3 contact-sheet quan trọng nhất để soi bằng mắt
    rust_scr_loc = [
        r for r in audit_rows
        if r["class_name"] in ("Severe_Rust", "Scratched")
        and r["issue_type"] in ("SPLIT_BOX", "MERGE_BOX", "LOC_MISMATCH")
    ]
    missing_fp = [r for r in audit_rows if r["issue_type"] == "MISSING_LABEL_FP"]
    unmatched_fn = [r for r in audit_rows if r["issue_type"] == "UNMATCHED_GT_FN"]

    save_contact_sheet(rust_scr_loc, img_lookup, gt_dict, pred_by_img, out_dir / "top36_rust_scratched_split_loc.jpg", 36)
    save_contact_sheet(missing_fp, img_lookup, gt_dict, pred_by_img, out_dir / "top36_train_missing_label_fp.jpg", 36)
    save_contact_sheet(unmatched_fn, img_lookup, gt_dict, pred_by_img, out_dir / "top36_train_unmatched_gt_fn.jpg", 36)


# ==============================================================================
# 8. JOB 3: THỐNG KÊ EFFECTIVE SAMPLE SIZE & ĐỘ LỆCH NHÃN CẶP BRIGHT <-> DARK
# ==============================================================================
def run_specimen_stats(train_items, val_items, test_items, out_dir: Path):
    print("\n" + "=" * 110)
    print("JOB 3: THỐNG KÊ SỐ MŨI KHOAN VẬT LÝ (EFFECTIVE SAMPLE SIZE) & ĐỘ LỆCH NHÃN BRIGHT <-> DARK")
    print("=" * 110)

    summary = {}
    for sp_name, items in [("TRAIN", train_items), ("TRUE-VAL", val_items), ("TEST", test_items)]:
        gt = load_gt_448(items)
        sids = Counter()
        cls_sids = defaultdict(set)
        pairs = defaultdict(dict)

        for img_p, _ in items:
            sid, dom, cap, crop = parse_ids(img_p.name)
            sids[sid] += 1
            pairs[(sid, cap, crop)][dom] = img_p.stem
            for g in gt[img_p.stem]:
                cls_sids[CLASS_NAMES[g["category_id"]]].add(sid)

        # Kiểm tra độ lệch nhãn giữa ảnh Bright và ảnh Dark của CÙNG 1 góc chụp
        paired_total = 0
        one_sided_label_pairs = 0
        one_sided_by_cls = Counter()
        for key, dmap in pairs.items():
            if "bright" in dmap and "dark" in dmap:
                paired_total += 1
                gb = Counter(g["category_id"] for g in gt[dmap["bright"]])
                gd = Counter(g["category_id"] for g in gt[dmap["dark"]])
                if gb != gd:
                    one_sided_label_pairs += 1
                    for c in range(NUM_CLASSES):
                        if gb[c] != gd[c]:
                            one_sided_by_cls[CLASS_NAMES[c]] += 1

        avg_imgs_per_sid = len(items) / max(1, len(sids))
        print(
            f"[{sp_name:<8s}] ảnh={len(items):4d} | mũi khoan duy nhất (Sxxx)={len(sids):3d} "
            f"(trung bình {avg_imgs_per_sid:.1f} ảnh/mũi) | "
            f"cặp Bright<->Dark lệch số lượng nhãn: {one_sided_label_pairs}/{paired_total} "
            f"({100.0 * one_sided_label_pairs / max(1, paired_total):.1f}%)"
        )
        cls_sid_str = ", ".join(f"{c}:{len(cls_sids[c])} mũi" for c in CLASS_NAMES)
        print(f"           Số mũi có lỗi theo class: {cls_sid_str}")
        if one_sided_by_cls:
            asym_str = ", ".join(f"{c}:{one_sided_by_cls[c]}" for c in CLASS_NAMES if one_sided_by_cls[c] > 0)
            print(f"           Lệch nhãn Bright<->Dark theo class: {asym_str}")

        summary[sp_name] = {
            "num_images": len(items),
            "unique_specimens": len(sids),
            "avg_images_per_specimen": round(avg_imgs_per_sid, 2),
            "specimens_per_class": {c: len(cls_sids[c]) for c in CLASS_NAMES},
            "paired_total": paired_total,
            "one_sided_label_pairs": one_sided_label_pairs,
            "one_sided_by_class": dict(one_sided_by_cls),
        }

    (out_dir / "specimen_and_pair_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  -> Đã lưu JSON thống kê: {out_dir / 'specimen_and_pair_stats.json'}")


# ==============================================================================
# 9. MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Local Audit cho N15b / N16a và rà soát nhiễu nhãn tập Train")
    parser.add_argument("--data-root", type=str, default=r"D:\NEW_EXPER\drill_yolo_score_side",
                        help="Thư mục gốc dataset drill-yolo-score (chứa train/val/test)")
    parser.add_argument("--n15b-pt", type=str,
                        default=r"D:\NEW_EXPER\new_exper\kaggle_output\N15b_BornAgain_CrossArch_BCKD_YOLO26l\weights\n15b_wsoup.pt",
                        help="Đường dẫn tới n15b_wsoup.pt")
    parser.add_argument("--n16a-pt", type=str,
                        default=r"D:\NEW_EXPER\new_exper\kaggle_output\N18b_final_exper\runs_n18b\N18b_DarkAug_3T_YOLO26l\weights\n18b_clean_late_wsoup.pt",
                        help="Đường dẫn tới n16a_clean_late_wsoup.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NEW_EXPER\new_exper\eval_outputs\local_audit_out",
                        help="Thư mục xuất CSV và contact-sheet PNG")
    parser.add_argument("--mode", nargs="+", default=["specimen_stats", "eval_check", "label_audit"],
                        choices=["specimen_stats", "eval_check", "label_audit"],
                        help="Chọn các tác vụ muốn chạy")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size khi chạy inference local")
    parser.add_argument("--device", type=str, default="cuda", help="'cuda' hoặc 'cpu'")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, val_items, test_items = build_exact_n8a_train_val_split(data_root)
    print(f"Dataset loaded: TRAIN={len(train_items)} | TRUE-VAL={len(val_items)} | TEST={len(test_items)}")

    if "specimen_stats" in args.mode:
        run_specimen_stats(train_items, val_items, test_items, out_dir)
    if "eval_check" in args.mode:
        run_eval_check(args, val_items, test_items)
    if "label_audit" in args.mode:
        run_label_audit(args, train_items, out_dir)

    print("\nHoàn tất audit local!")


if __name__ == "__main__":
    main()