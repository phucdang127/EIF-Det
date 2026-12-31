#!/usr/bin/env python3
"""
test_soup_f_85_15_one2one.py
----------------------------
Kiểm tra nhanh (~45 giây trên RTX 3060) đầu `one2one` (NMS-free, end2end=True)
VỐN ĐÃ NẰM SẴN bên trong file `soup_f_85_15.pt` (56.7 MB):
  1) Tái sử dụng cache `TRUE-VAL` + `TEST` và kết quả `one2many` đã chạy ở bước trước.
  2) Chạy thêm 4 view của đầu `one2one` (960/1024 x Orig/HFlip) trên `TRUE-VAL` & `TEST`.
  3) Chọn trên `TRUE-VAL` tỷ lệ trộn tối ưu `w_o2o` giữa `one2many` và `one2one`
     (cả toàn cục lẫn riêng từng lớp — đặc biệt kiểm tra `Severe_Rust` Split/Merge và `Scratched`).
  4) Đánh giá cố định trên `TEST` 704 ảnh gốc (448x448, 101-pt COCO AP).

Cách chạy:
  python test_soup_f_85_15_one2one.py
"""

import os
import re
import time
import json
import random
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.augment import Compose, LetterBox, Format
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import DetectionModel

# =============================================================================
# 0. CONFIG (Tái sử dụng cache từ optimize_soup_f_85_15_postproc.py)
# =============================================================================
SOUP_OVERRIDE = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights\soup_f_85_15.pt")
WORK_ROI_DIR  = Path(r"D:\NEW_EXPER\new_exper\caches\n8a_trueval_test_roi_cache")
EVAL_DIR      = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\soup_f_85_15_postproc_eval_448")
SEARCH_ROOTS  = [
    Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights"),
    Path(r"D:\NEW_EXPER\new_exper"),
    Path(r"D:\NEW_EXPER"),
]
DATA_CANDIDATES = [
    r"D:\NEW_EXPER\drill_yolo_score_side",
    "/kaggle/input/datasets/hoangtuyen205/drill-yolo-score",
    "/kaggle/input/drill-yolo-score",
]

ORIG_W, ORIG_H = 448, 448
ROI_X1, ROI_X2 = 128, 320
PAD_TOP, PAD_BOT = 16, 16
ROI_W = ROI_X2 - ROI_X1
ROI_H = ORIG_H + PAD_TOP + PAD_BOT
RECT_H, RECT_W = 960, 384
ACTIVE_EVAL_HW = (RECT_H, RECT_W)
BATCH_SIZE = 8
IOU_NMS = 0.55
CLASS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]


def find_weight(override_path, preferred_names):
    if override_path is not None and Path(override_path).exists():
        return Path(override_path)
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for name in preferred_names:
            hits = list(root.rglob(name))
            if hits:
                return hits[0]
    return None


_orig_copyMakeBorder = cv2.copyMakeBorder
def _safe_mch_copyMakeBorder(src, top, bottom, left, right, borderType, *args, **kwargs):
    if isinstance(src, np.ndarray) and src.ndim == 3 and src.shape[2] > 4:
        if "value" in kwargs and isinstance(kwargs["value"], (tuple, list)) and len(kwargs["value"]) == 3:
            v0 = kwargs["value"][0]
            kwargs["value"] = (v0, v0, v0, v0)
        elif len(args) >= 2 and isinstance(args[1], (tuple, list)) and len(args[1]) == 3:
            v0 = args[1][0]
            args = (args[0], (v0, v0, v0, v0)) + args[2:]
    return _orig_copyMakeBorder(src, top, bottom, left, right, borderType, *args, **kwargs)
cv2.copyMakeBorder = _safe_mch_copyMakeBorder


# =============================================================================
# 1. DUAL-STREAM MODULES
# =============================================================================
class DualDomainFiLMv2(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        hidden = max(16, channels // 2)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2 + 1, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, x: torch.Tensor, is_dark: torch.Tensor = None) -> torch.Tensor:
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
                 partner_drop_p_dark: float = 0.08):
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
                is_dark: torch.Tensor = None) -> torch.Tensor:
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


def _n8a_dual_predict_once(self, x, profile=False, visualize=False, embed=None):
    is_dual = hasattr(self, "xattn_p3") and x.shape[1] in (6, 7)
    B = x.shape[0]
    dom_t, dom_both = None, None
    if is_dual:
        if x.shape[1] == 7:
            dom_t = (x[:, 6:7].amax(dim=(2, 3)) > 0.75).to(x.dtype)
            dom_both = torch.cat([dom_t, 1.0 - dom_t], dim=0)
        x = torch.cat([x[:, :3], x[:, 3:6]], dim=0)

    p3_i, p4_i, p5_i = getattr(self, "dual_tap_indices", (4, 6, 10))
    xattn_map = {p3_i: self.xattn_p3, p4_i: self.xattn_p4, p5_i: self.xattn_p5} if is_dual else {}
    y = []
    for m in self.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        if is_dual and m.i == 0 and hasattr(self, "stem_film"):
            x = self.stem_film(x, dom_both)
        if is_dual and m.i in xattn_map:
            f_t, f_p = x[:B], x[B:]
            f_fused = xattn_map[m.i](f_t, f_p, dom_t)
            if m.i == p5_i:
                x = f_fused
            y.append(f_fused if m.i in self.save else None)
        else:
            y.append(x if m.i in self.save else None)
    return x


DetectionModel._n8a_dual_predict_once = _n8a_dual_predict_once
DetectionModel._predict_once = _n8a_dual_predict_once

# =============================================================================
# 2. DATASET & VALIDATOR
# =============================================================================
PARTNER_MAP = {}
FORCE_HFLIP_EVAL = False


def apply_dark_clahe(bgr_img: np.ndarray, fname: str) -> np.ndarray:
    if "_dark_" in fname.lower():
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enh = clahe.apply(bgr_img[:, :, 0])
        return np.stack([enh, enh, enh], axis=2)
    return bgr_img


class DualIllumRectEvalDataset7Ch(YOLODataset):
    def __init__(self, *args, partner_map=None, force_hflip=False, eval_hw=(960, 384), **kwargs):
        self.partner_map = dict(partner_map) if partner_map is not None else dict(PARTNER_MAP)
        self.force_hflip = bool(force_hflip)
        self.eval_hw = tuple(eval_hw)
        super().__init__(*args, **kwargs)

    def load_image(self, i, rect_mode=True):
        im_t, hw_orig, hw_res = super().load_image(i, rect_mode=True)
        if im_t.ndim == 3 and im_t.shape[2] == 7:
            return im_t, hw_orig, hw_res
        f_t = self.im_files[i]
        f_p = self.partner_map.get(f_t, f_t)
        is_dark_val = 255 if "_dark_" in os.path.basename(f_t).lower() else 0
        im_t = apply_dark_clahe(im_t, os.path.basename(f_t))
        im_p = cv2.imread(f_p)
        if im_p is None:
            im_p = im_t.copy()
        else:
            if im_p.shape[:2] != im_t.shape[:2]:
                im_p = cv2.resize(im_p, (im_t.shape[1], im_t.shape[0]), interpolation=cv2.INTER_LINEAR)
            im_p = apply_dark_clahe(im_p, os.path.basename(f_p))
        dom_ch = np.full((im_t.shape[0], im_t.shape[1], 1), is_dark_val, dtype=np.uint8)
        im7 = np.concatenate([im_t, im_p, dom_ch], axis=2)
        if self.force_hflip:
            im7 = np.ascontiguousarray(im7[:, ::-1, :])
        return im7, hw_orig, hw_res

    def build_transforms(self, hyp=None):
        base_t = super().build_transforms(hyp=hyp)
        fmt_tr = None
        def _find_fmt(node):
            nonlocal fmt_tr
            if node is None or fmt_tr is not None:
                return
            if isinstance(node, Format):
                fmt_tr = node
                return
            if hasattr(node, "transforms"):
                for tr in node.transforms:
                    _find_fmt(tr)
        _find_fmt(base_t)
        if fmt_tr is None:
            fmt_tr = Format(bbox_format="xywh", normalize=True, return_mask=False, return_keypoint=False, batch_idx=True, mask_ratio=4, mask_overlap=True)
        lb = LetterBox(new_shape=self.eval_hw, auto=False, scaleup=True, center=True)
        if hasattr(lb, "scale_fill"):
            lb.scale_fill = False
        if hasattr(lb, "scaleFill"):
            lb.scaleFill = False
        return Compose([lb, fmt_tr])


class CrossRunEvalValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        gs = max(int(getattr(self, "stride", 32)), 32)
        return DualIllumRectEvalDataset7Ch(
            img_path=img_path,
            imgsz=ACTIVE_EVAL_HW[0],
            partner_map=PARTNER_MAP,
            force_hflip=FORCE_HFLIP_EVAL,
            eval_hw=ACTIVE_EVAL_HW,
            batch_size=batch or self.args.batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=None,
            single_cls=self.args.single_cls,
            stride=gs,
            pad=0.0,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=1.0,
        )


# =============================================================================
# 3. CACHE & EVAL HELPERS
# =============================================================================
def resolve_split_dirs(root: Path, split: str):
    p1_i, p1_l = root / "images" / split, root / "labels" / split
    if p1_i.exists():
        return p1_i, p1_l
    p2_i, p2_l = root / split / "images", root / split / "labels"
    if p2_i.exists():
        return p2_i, p2_l
    raise FileNotFoundError(f"Không thấy split={split} trong {root}")


def parse_ids(fname: str):
    stem = Path(fname).stem
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", stem)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    return stem.split("_")[0], ("dark" if "_dark_" in stem.lower() else "bright"), "0", "0"


def get_n8a_true_val_items(data_root: Path):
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
            pick = s_keys[-1]
            val_keys.add(pick)
            cur_seen += len(by_sid_cap[pick])
            if cur_seen >= seen_target:
                break
        vc = Counter()
        for k in val_keys:
            vc += group_cls[k]
        err = sum(abs(vc[c] / max(total_cls[c], 1) - 0.08) for c in range(5))
        if err < best_score:
            best_score = err
            best_val_keys = val_keys
    val_items = []
    for k, items in by_sid_cap.items():
        if k in best_val_keys:
            val_items.extend(items)
    return sorted(val_items, key=lambda x: x[0].name)


def load_cache_and_gt(data_root: Path):
    PARTNER_MAP.clear()
    orig_gt = {}
    for split in ("val", "test"):
        img_out = WORK_ROI_DIR / "images" / split
        assert img_out.exists(), f"Chưa thấy cache {img_out}. Hãy chạy optimize_soup_f_85_15_postproc.py trước!"
        pair_groups = defaultdict(dict)
        for p in sorted(list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))):
            sid, dom, cap, crop = parse_ids(p.name)
            pair_groups[(sid, cap, crop)][dom] = p
        for d in pair_groups.values():
            if "bright" in d and "dark" in d:
                PARTNER_MAP[str(d["bright"])] = str(d["dark"])
                PARTNER_MAP[str(d["dark"])] = str(d["bright"])

        if split == "val":
            src_items = get_n8a_true_val_items(data_root)
        else:
            src_img_d, src_lbl_d = resolve_split_dirs(data_root, split)
            src_imgs = sorted(list(src_img_d.glob("*.jpg")) + list(src_img_d.glob("*.png")))
            src_items = [(p, src_lbl_d / f"{p.stem}.txt") for p in src_imgs]
        gt_d = {}
        for _, lp in src_items:
            boxes = []
            txt = lp.read_text().strip() if lp.exists() else ""
            if txt:
                for line in txt.splitlines():
                    ps = line.split()
                    if len(ps) >= 5:
                        c = int(ps[0])
                        xc, yc, w, h = map(float, ps[1:5])
                        boxes.append((c, [(xc - w / 2) * ORIG_W, (yc - h / 2) * ORIG_H, w * ORIG_W, h * ORIG_H]))
            gt_d[lp.stem] = boxes
        orig_gt[split] = gt_d
    data_yaml = WORK_ROI_DIR / "data_val_test.yaml"
    assert data_yaml.exists(), f"Chưa thấy {data_yaml}"
    return data_yaml, orig_gt


def iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def map_roi_preds_to_448(roi_preds, unflip_x=False):
    out = []
    for p in roi_preds:
        rx, ry, rw, rh = p["bbox"]
        if unflip_x:
            rx = ROI_W - (rx + rw)
        x1 = float(np.clip(rx + ROI_X1, 0.0, ORIG_W))
        x2 = float(np.clip(rx + rw + ROI_X1, 0.0, ORIG_W))
        y1 = float(np.clip(ry - PAD_TOP, 0.0, ORIG_H))
        y2 = float(np.clip(ry + rh - PAD_TOP, 0.0, ORIG_H))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 1.0 or bh <= 1.0:
            continue
        out.append({"image_id": str(p["image_id"]), "category_id": int(p["category_id"]),
                    "score": float(p["score"]), "bbox": [x1, y1, bw, bh]})
    return out


def compute_ap(rec, prec):
    """Official COCO 101-point step interpolation (matches faster_coco_eval)."""
    rc = np.linspace(0, 1, 101)
    ap = [float(np.max(prec[rec >= r])) if np.any(rec >= r) else 0.0 for r in rc]
    return float(np.mean(ap))


def eval_448_by_domain(preds_448, gt_dict):
    thrs = np.linspace(0.5, 0.95, 10)
    def _eval(pred_filter):
        gt_by_cls = {c: defaultdict(list) for c in range(5)}
        for k, gbs in gt_dict.items():
            if not pred_filter(k):
                continue
            for c, b in gbs:
                gt_by_cls[c][k].append(b)
        pr_by_cls = {c: [] for c in range(5)}
        for p in preds_448:
            k = p["image_id"]
            if k not in gt_dict or not pred_filter(k):
                continue
            pr_by_cls[p["category_id"] - 1].append((p["score"], k, p["bbox"]))
        ap50s, ap95s = [], []
        for c in range(5):
            npos = sum(len(v) for v in gt_by_cls[c].values())
            plist = sorted(pr_by_cls[c], key=lambda x: -x[0])
            if npos == 0 or not plist:
                ap50s.append(0.0)
                ap95s.append(0.0)
                continue
            matched = {k: np.zeros((len(v), len(thrs)), dtype=bool) for k, v in gt_by_cls[c].items()}
            tps = np.zeros((len(plist), len(thrs)), dtype=bool)
            for idx, (sc, img_id, pb) in enumerate(plist):
                gbs = gt_by_cls[c].get(img_id, [])
                if not gbs:
                    continue
                ious = [iou_xywh(pb, gb) for gb in gbs]
                for ti, thr in enumerate(thrs):
                    bj, bi = -1, thr - 1e-9
                    for j, iv in enumerate(ious):
                        if iv >= bi and not matched[img_id][j, ti]:
                            bi, bj = iv, j
                    if bj >= 0:
                        tps[idx, ti] = True
                        matched[img_id][bj, ti] = True
            aps = []
            for ti in range(len(thrs)):
                tp_c = np.cumsum(tps[:, ti])
                fp_c = np.cumsum(~tps[:, ti])
                aps.append(compute_ap(tp_c / max(npos, 1), tp_c / np.maximum(tp_c + fp_c, 1e-9)))
            ap50s.append(aps[0])
            ap95s.append(float(np.mean(aps)))
        return float(np.mean(ap50s)), float(np.mean(ap95s)), ap50s

    a50, a95, ac50 = _eval(lambda k: True)
    b50, b95, bc50 = _eval(lambda k: "_bright_" in k.lower())
    d50, d95, dc50 = _eval(lambda k: "_dark_" in k.lower())
    return a50, a95, b50, b95, d50, d95, ac50, bc50, dc50


def run_one_eval(pt_path: Path, tag: str, data_yaml: Path, split: str,
                 use_one2one: bool = False, hflip: bool = False, eval_hw=(960, 384)):
    pred_json = EVAL_DIR / tag / "predictions.json"
    if pred_json.exists():
        roi_preds = json.loads(pred_json.read_text())
        return map_roi_preds_to_448(roi_preds, unflip_x=hflip)

    global FORCE_HFLIP_EVAL, ACTIVE_EVAL_HW
    FORCE_HFLIP_EVAL = hflip
    ACTIVE_EVAL_HW = eval_hw
    m = YOLO(str(pt_path))
    det_head = m.model.model[-1]
    if hasattr(det_head, "end2end"):
        det_head.end2end = bool(use_one2one)
        m.model.end2end = bool(use_one2one)

    val_kwargs = dict(
        data=str(data_yaml),
        split=split,
        imgsz=eval_hw[0],
        batch=BATCH_SIZE,
        workers=0,
        iou=IOU_NMS,
        save_json=True,
        plots=False,
        verbose=False,
        project=str(EVAL_DIR),
        name=tag,
        exist_ok=True,
        validator=CrossRunEvalValidator,
    )
    try:
        m.val(**val_kwargs, nms=(False if use_one2one else None))
    except TypeError:
        m.val(**val_kwargs)
    FORCE_HFLIP_EVAL = False
    ACTIVE_EVAL_HW = (RECT_H, RECT_W)
    roi_preds = json.loads((EVAL_DIR / tag / "predictions.json").read_text())
    return map_roi_preds_to_448(roi_preds, unflip_x=hflip)


def wbf_fuse_per_class(pred_lists, weights=None, iou_thr_by_cls=None, skip_thr=0.005):
    if weights is None:
        weights = [1.0] * len(pred_lists)
    if iou_thr_by_cls is None:
        iou_thr_by_cls = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.45, 5: 0.50}
    w_sum = float(sum(weights))
    by_ic = defaultdict(list)
    for pl, w in zip(pred_lists, weights):
        if w <= 0:
            continue
        for p in pl:
            if p["score"] >= skip_thr:
                by_ic[(p["image_id"], int(p["category_id"]))].append((float(p["score"]) * float(w), p["bbox"]))
    out = []
    for (im, cid), items in by_ic.items():
        thr = float(iou_thr_by_cls.get(cid, 0.50))
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wsc, bb in items:
            bi, bci = thr, -1
            for ci, cl in enumerate(clusters):
                iv = iou_xywh(bb, (cl[0] / cl[1]).tolist())
                if iv >= bi:
                    bi, bci = iv, ci
            if bci >= 0:
                clusters[bci][0] += np.array(bb, dtype=float) * wsc
                clusters[bci][1] += wsc
            else:
                clusters.append([np.array(bb, dtype=float) * wsc, wsc])
        for cl in clusters:
            box = (cl[0] / cl[1]).tolist()
            out.append({"image_id": im, "category_id": cid,
                        "score": round(float(cl[1] / w_sum), 5),
                        "bbox": [round(float(v), 3) for v in box]})
    return out


def calibrate_dark_scratched_height(preds_448, h_scale: float = 0.94):
    if abs(h_scale - 1.0) < 1e-6:
        return preds_448
    out = []
    for p in preds_448:
        if p["category_id"] == 3 and "_dark_" in p["image_id"].lower():
            x, y, w, h = p["bbox"]
            yc = y + 0.5 * h
            nh = max(2.0, h * h_scale)
            ny1 = float(np.clip(yc - 0.5 * nh, 0.0, ORIG_H))
            ny2 = float(np.clip(yc + 0.5 * nh, 0.0, ORIG_H))
            q = dict(p)
            q["bbox"] = [round(x, 3), round(ny1, 3), round(w, 3), round(max(1.5, ny2 - ny1), 3)]
            out.append(q)
        else:
            out.append(p)
    return out


def print_row(tag, preds, gt_dict):
    a50, a95, b50, b95, d50, d95, ac50, bc50, dc50 = eval_448_by_domain(preds, gt_dict)
    cls_str = " ".join(f"{v:.3f}" for v in ac50)
    print(f"{tag:36s} | {a50:.4f}/{a95:.4f} | {b50:.4f}/{b95:.4f} | {d50:.4f}/{d95:.4f} | {cls_str:29s} | {bc50[2]:.2f}/{dc50[2]:.2f} {bc50[3]:.2f}/{dc50[3]:.2f}")
    return a50, a95, ac50


def main():
    t0 = time.time()
    soup_pt = find_weight(SOUP_OVERRIDE, ["soup_f_85_15.pt"])
    assert soup_pt is not None, "Không tìm thấy soup_f_85_15.pt!"
    data_root = next((Path(c) for c in DATA_CANDIDATES if Path(c).exists()), None)
    assert data_root is not None, "Không tìm thấy dataset!"

    # Kiểm tra nhanh đầu one2one bên trong soup_f_85_15.pt
    m_chk = YOLO(str(soup_pt))
    head = m_chk.model.model[-1]
    has_o2o = hasattr(head, "one2one_cv2") and hasattr(head, "one2one_cv3")
    print(f"[MODEL] {soup_pt.name} | has_one2one={has_o2o} | default end2end={getattr(head, 'end2end', None)}")
    assert has_o2o, "Checkpoint này không có nhánh one2one!"
    del m_chk
    torch.cuda.empty_cache()

    data_yaml, orig_gt = load_cache_and_gt(data_root)
    views = [("960_o", (960, 384), False), ("960_hf", (960, 384), True),
             ("1024_o", (1024, 416), False), ("1024_hf", (1024, 416), True)]
    base_w = [1.0, 1.0, 0.85, 0.85]
    iou_clean = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.45, 5: 0.50}

    o2m = {"val": [], "test": []}
    o2o = {"val": [], "test": []}
    for split in ("val", "test"):
        print(f"\n--- Tải one2many (cache) & chạy one2one (NMS-free) trên {split.upper()} ---")
        for vname, hw, hf in views:
            o2m[split].append(run_one_eval(soup_pt, f"{split}_{vname}", data_yaml, split=split, use_one2one=False, hflip=hf, eval_hw=hw))
            o2o[split].append(run_one_eval(soup_pt, f"{split}_o2o_{vname}", data_yaml, split=split, use_one2one=True, hflip=hf, eval_hw=hw))

    # 1) Quét trọng số trộn one2one trên TRUE-VAL (không rò rỉ)
    print("\n=== QUÉT TRỌNG SỐ TRỘN one2many + one2one TRÊN TRUE-VAL (384 ẢNH) ===")
    print(f"{'VAL Config (1 Single .pt 56.7 MB)':36s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 152)
    best_w_o2o, best_val_all = 0.0, -1.0
    for w_o2o in [0.0, 0.25, 0.40, 0.60, 0.80, 1.00]:
        if w_o2o == 0.0:
            pr = calibrate_dark_scratched_height(wbf_fuse_per_class(o2m["val"], base_w, iou_clean), 0.94)
            tag = "VAL one2many only (w_o2o=0.00)"
        elif w_o2o == 1.0:
            pr = calibrate_dark_scratched_height(wbf_fuse_per_class(o2o["val"], base_w, iou_clean), 0.94)
            tag = "VAL one2one  only (NMS-free)"
        else:
            ws = base_w + [w * w_o2o for w in base_w]
            pr = calibrate_dark_scratched_height(wbf_fuse_per_class(o2m["val"] + o2o["val"], ws, iou_clean), 0.94)
            tag = f"VAL Hybrid (o2m=1.0 + o2o={w_o2o:.2f})"
        a50, a95, _ = print_row(tag, pr, orig_gt["val"])
        if w_o2o < 1.0 and a50 > best_val_all + 1e-5:
            best_val_all, best_w_o2o = a50, w_o2o

    # 2) Đánh giá chính thức trên TEST 704 ảnh (448x448)
    print("\n" + "=" * 152)
    print(f"ĐỐI CHIẾU CHÍNH THỨC TRÊN TEST 704 ẢNH (448x448) — VAL chọn w_o2o = {best_w_o2o:.2f}")
    print("=" * 152)
    print(f"{'TEST Config (1 Single .pt 56.7 MB)':36s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 152)
    t_o2m = calibrate_dark_scratched_height(wbf_fuse_per_class(o2m["test"], base_w, iou_clean), 0.94)
    t_o2o = calibrate_dark_scratched_height(wbf_fuse_per_class(o2o["test"], base_w, iou_clean), 0.94)
    print_row("0. TEST one2many only (Clean 0.9063)", t_o2m, orig_gt["test"])
    print_row("1. TEST one2one  only (NMS-free)",     t_o2o, orig_gt["test"])
    for w_show in sorted(set([best_w_o2o, 0.40, 0.60])):
        if w_show <= 0.0:
            continue
        ws = base_w + [w * w_show for w in base_w]
        t_hyb = calibrate_dark_scratched_height(wbf_fuse_per_class(o2m["test"] + o2o["test"], ws, iou_clean), 0.94)
        mark = " [VAL-SEL]" if abs(w_show - best_w_o2o) < 1e-6 else ""
        print_row(f"2. TEST Hybrid o2m+o2o({w_show:.2f}){mark}", t_hyb, orig_gt["test"])
    print("=" * 152)
    print(f"Hoàn tất trong {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()