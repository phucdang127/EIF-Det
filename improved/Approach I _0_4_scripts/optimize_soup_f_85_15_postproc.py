#!/usr/bin/env python3
"""
optimize_soup_f_85_15_postproc.py
---------------------------------
Tối ưu hậu xử lý & Multi-Scale TTA KHÔNG RÒ RỈ (100% chọn siêu tham số trên tập VAL,
sau đó kiểm chứng cố định 1 lần trên tập TEST 704 ảnh gốc 448x448) cho đúng 1 model đơn:
  soup_f_85_15.pt (56.7 MB, baseline MS4_HF(w50) = 0.9063 / 0.5370).

Các bước kiểm thử (~2-3 phút trên RTX 3060 Laptop):
  1) Suy luận 6 view của soup_f_85_15.pt trên cả VAL và TEST:
       (960x384 Orig/HFlip), (1024x416 Orig/HFlip), (896x352 Orig/HFlip)
  2) Chọn trên VAL ngưỡng WBF IoU riêng cho từng lớp (0..4) — xử lý Split/Merge Severe_Rust
  3) So sánh 4-view (960+1024) vs 6-view (896+960+1024) trên VAL
  4) Chọn trên VAL hệ số hiệu chỉnh chiều cao box cho riêng Dark Scratched (pred_h/gt_h = 1.61x)
  5) Chọn trên VAL hệ số tăng điểm xác nhận chéo cặp Bright<->Dark (Partner-Agreement Boost,
     chỉ nâng thứ hạng box có sẵn, KHÔNG tạo thêm box mới -> 0 PartnerLeak)
  6) Xuất bảng đối chiếu VAL & TEST đầy đủ + lưu cấu hình tối ưu deploy_config_soup_f_85_15.json

Cách chạy:
  python optimize_soup_f_85_15_postproc.py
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
# 0. CONFIG
# =============================================================================
SEARCH_ROOTS = [
    Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights"),
    Path(r"D:\NEW_EXPER\new_exper\kaggle_output"),
    Path(r"D:\NEW_EXPER\new_exper"),
    Path(r"D:\NEW_EXPER"),
]

SOUP_OVERRIDE = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights\soup_f_85_15.pt")
WORK_ROI_DIR  = Path(r"D:\NEW_EXPER\new_exper\caches\n8a_trueval_test_roi_cache")
EVAL_DIR      = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\soup_f_85_15_postproc_eval_448")

DATA_CANDIDATES = [
    r"D:\NEW_EXPER\drill_yolo_score_side",
    "/kaggle/input/datasets/hoangtuyen205/drill-yolo-score",
    "/kaggle/input/drill-yolo-score",
]

ORIG_W, ORIG_H = 448, 448
ROI_X1, ROI_X2 = 128, 320
PAD_TOP, PAD_BOT = 16, 16
ROI_W = ROI_X2 - ROI_X1             # 192
ROI_H = ORIG_H + PAD_TOP + PAD_BOT  # 480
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
# 1. ĐỊNH NGHĨA MODULE DUAL-STREAM ĐỂ UNPICKLE soup_f_85_15.pt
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
# 2. DATASET 7 KÊNH (EVAL) & VALIDATOR (WINDOWS-SAFE workers=0)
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
# 3. CHUẨN BỊ CACHE ROI CHO CẢ VAL & TEST + CHẤM ĐIỂM 101-PT COCO AP 448x448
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


def crop_and_pad_image(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr.shape[1] != ORIG_W or img_bgr.shape[0] != ORIG_H:
        img_bgr = cv2.resize(img_bgr, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR)
    cropped = img_bgr[:, ROI_X1:ROI_X2]
    return cv2.copyMakeBorder(cropped, PAD_TOP, PAD_BOT, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def remap_yolo_labels_to_roi(lbl_path: Path):
    if not lbl_path.exists():
        return []
    txt = lbl_path.read_text().strip()
    if not txt:
        return []
    out_lines = []
    for line in txt.splitlines():
        ps = line.strip().split()
        if len(ps) < 5:
            continue
        cls = int(ps[0])
        xc, yc, w, h = map(float, ps[1:5])
        x1, x2 = (xc - w / 2.0) * ORIG_W, (xc + w / 2.0) * ORIG_W
        y1, y2 = (yc - h / 2.0) * ORIG_H, (yc + h / 2.0) * ORIG_H
        rx1, rx2 = np.clip(x1 - ROI_X1, 0.0, ROI_W), np.clip(x2 - ROI_X1, 0.0, ROI_W)
        ry1, ry2 = np.clip(y1 + PAD_TOP, 0.0, ROI_H), np.clip(y2 + PAD_TOP, 0.0, ROI_H)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw <= 1.0 or rh <= 1.0:
            continue
        out_lines.append(f"{cls} {(rx1 + rx2) * 0.5 / ROI_W:.6f} {(ry1 + ry2) * 0.5 / ROI_H:.6f} {rw / ROI_W:.6f} {rh / ROI_H:.6f}")
    return out_lines


def get_n8a_true_val_items(data_root: Path):
    """Tái tạo chính xác 384 ảnh val_items mà N8a & N10 KHÔNG dùng để train."""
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
        multi_cap_sids = [
            s for s in sids
            if s not in unseen_sids and len([k for k in by_sid_cap if k[0] == s]) >= 2
        ]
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


def prepare_roi_cache(data_root: Path):
    PARTNER_MAP.clear()
    stem_partner_map = {"val": {}, "test": {}}
    orig_gt_by_split = {}

    for split in ("val", "test"):
        img_out = WORK_ROI_DIR / "images" / split
        lbl_out = WORK_ROI_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        if split == "val":
            src_items = get_n8a_true_val_items(data_root)
        else:
            src_img_d, src_lbl_d = resolve_split_dirs(data_root, split)
            src_imgs = sorted(list(src_img_d.glob("*.jpg")) + list(src_img_d.glob("*.png")))
            src_items = [(p, src_lbl_d / f"{p.stem}.txt") for p in src_imgs]

        existing = list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))
        if len(existing) != len(src_items):
            print(f"Đang chuẩn bị {len(src_items)} ảnh {split.upper()} Active-ROI ({ROI_W}x{ROI_H})...")
            def _one(item):
                ip, lp = item
                im = cv2.imread(str(ip))
                if im is None:
                    return
                cv2.imwrite(str(img_out / ip.name), crop_and_pad_image(im), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
                lines = remap_yolo_labels_to_roi(lp)
                (lbl_out / f"{ip.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(_one, src_items))

        pair_groups = defaultdict(dict)
        for p in sorted(list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))):
            sid, dom, cap, crop = parse_ids(p.name)
            pair_groups[(sid, cap, crop)][dom] = p
        for d in pair_groups.values():
            if "bright" in d and "dark" in d:
                PARTNER_MAP[str(d["bright"])] = str(d["dark"])
                PARTNER_MAP[str(d["dark"])] = str(d["bright"])
                stem_partner_map[split][d["bright"].stem] = d["dark"].stem
                stem_partner_map[split][d["dark"].stem] = d["bright"].stem

        orig_gt = {}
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
            orig_gt[lp.stem] = boxes
        orig_gt_by_split[split] = orig_gt
        label_tag = "TRUE-VAL" if split == "val" else "TEST"
        print(f"[{label_tag:8s}] GT gốc: {len(orig_gt)} ảnh | Paired ROI: {len(stem_partner_map[split])} ảnh")

    data_yaml = WORK_ROI_DIR / "data_val_test.yaml"
    data_yaml.write_text(
        f"path: {WORK_ROI_DIR.as_posix()}\n"
        f"train: images/val\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 5\n"
        f"names: {CLASS_NAMES}\n"
    )
    return data_yaml, orig_gt_by_split, stem_partner_map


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
        out.append({
            "image_id": str(p["image_id"]),
            "category_id": int(p["category_id"]),
            "score": float(p["score"]),
            "bbox": [x1, y1, bw, bh],
        })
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
                 iou_nms: float = IOU_NMS, hflip: bool = False, eval_hw=(960, 384)):
    pred_json = EVAL_DIR / tag / "predictions.json"
    if pred_json.exists():
        roi_preds = json.loads(pred_json.read_text())
        return map_roi_preds_to_448(roi_preds, unflip_x=hflip)
    global FORCE_HFLIP_EVAL, ACTIVE_EVAL_HW
    FORCE_HFLIP_EVAL = hflip
    ACTIVE_EVAL_HW = eval_hw
    m = YOLO(str(pt_path))
    if hasattr(m.model.model[-1], "end2end"):
        m.model.model[-1].end2end = False
        m.model.end2end = False
    val_kwargs = dict(
        data=str(data_yaml),
        split=split,
        imgsz=eval_hw[0],
        batch=BATCH_SIZE,
        workers=0,
        iou=iou_nms,
        save_json=True,
        plots=False,
        verbose=False,
        project=str(EVAL_DIR),
        name=tag,
        exist_ok=True,
        validator=CrossRunEvalValidator,
    )
    try:
        m.val(**val_kwargs, nms=None)
    except TypeError:
        m.val(**val_kwargs)
    FORCE_HFLIP_EVAL = False
    ACTIVE_EVAL_HW = (RECT_H, RECT_W)
    roi_preds = json.loads((EVAL_DIR / tag / "predictions.json").read_text())
    return map_roi_preds_to_448(roi_preds, unflip_x=hflip)


# =============================================================================
# 4. CÁC HÀM HẬU XỬ LÝ TỐI ƯU TRÊN VAL (ZERO-LEAKAGE)
# =============================================================================
def wbf_fuse_per_class(pred_lists, weights=None, iou_thr_by_cls=None, skip_thr=0.005):
    """WBF hỗ trợ ngưỡng IoU riêng cho từng lớp (category_id 1..5)."""
    if weights is None:
        weights = [1.0] * len(pred_lists)
    if iou_thr_by_cls is None:
        iou_thr_by_cls = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50}
    w_sum = float(sum(weights))
    by_ic = defaultdict(list)
    for pl, w in zip(pred_lists, weights):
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
            out.append({
                "image_id": im,
                "category_id": cid,
                "score": round(float(cl[1] / w_sum), 5),
                "bbox": [round(float(v), 3) for v in box],
            })
    return out


def calibrate_dark_scratched_height(preds_448, h_scale: float = 1.0):
    """Thu gọn chiều cao box riêng cho Dark Scratched (category_id=3) quanh tâm dọc."""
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


def apply_partner_agreement_boost(preds_448, stem_partner_map: dict,
                                  beta: float = 0.0, partner_conf_thr: float = 0.35,
                                  iou_thr: float = 0.30, target_cids=(3, 4)):
    """
    Chỉ nâng điểm các box ĐÃ DỰ ĐOÁN (không tạo box mới -> 0 PartnerLeak)
    khi ảnh đối ứng (Bright<->Dark) cũng phát hiện cùng lớp với score >= partner_conf_thr và IoU >= iou_thr.
    """
    if beta <= 1e-6:
        return preds_448
    by_img_cls = defaultdict(list)
    for p in preds_448:
        if p["score"] >= partner_conf_thr and p["category_id"] in target_cids:
            by_img_cls[(p["image_id"], p["category_id"])].append((p["score"], p["bbox"]))

    out = []
    for p in preds_448:
        cid = p["category_id"]
        if cid in target_cids:
            partner_id = stem_partner_map.get(p["image_id"])
            p_boxes = by_img_cls.get((partner_id, cid), []) if partner_id else []
            matched_sc = 0.0
            for psc, pbb in p_boxes:
                if iou_xywh(p["bbox"], pbb) >= iou_thr:
                    matched_sc = max(matched_sc, psc)
            if matched_sc > 0.0:
                q = dict(p)
                # Nhân mềm theo độ tự tin của partner, giữ score <= 0.999
                q["score"] = round(min(0.999, float(p["score"]) * (1.0 + beta * matched_sc)), 5)
                out.append(q)
                continue
        out.append(p)
    return out


def print_row(tag, preds, gt_dict):
    a50, a95, b50, b95, d50, d95, ac50, bc50, dc50 = eval_448_by_domain(preds, gt_dict)
    cls_str = " ".join(f"{v:.3f}" for v in ac50)
    print(f"{tag:34s} | {a50:.4f}/{a95:.4f} | {b50:.4f}/{b95:.4f} | {d50:.4f}/{d95:.4f} | {cls_str:29s} | {bc50[2]:.2f}/{dc50[2]:.2f} {bc50[3]:.2f}/{dc50[3]:.2f}")
    return a50, a95, ac50, bc50, dc50


def main():
    t0 = time.time()
    soup_pt = find_weight(SOUP_OVERRIDE, ["soup_f_85_15.pt"])
    assert soup_pt is not None, "Không tìm thấy soup_f_85_15.pt! Hãy kiểm tra SOUP_OVERRIDE."

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    data_root = None
    for c in DATA_CANDIDATES:
        if Path(c).exists():
            data_root = Path(c)
            break
    assert data_root is not None, f"Không tìm thấy dataset tại {DATA_CANDIDATES}"

    print(f"[MODEL]  {soup_pt} ({soup_pt.stat().st_size / 1e6:.1f} MB)")
    if torch.cuda.is_available():
        print(f"[DEVICE] {torch.cuda.get_device_name(0)}")

    data_yaml, orig_gt, stem_partner = prepare_roi_cache(data_root)

    # 1) Suy luận 6 views trên cả VAL (720 ảnh) và TEST (704 ảnh)
    view_specs = [
        ("960_o",   (960, 384),  False),
        ("960_hf",  (960, 384),  True),
        ("1024_o",  (1024, 416), False),
        ("1024_hf", (1024, 416), True),
        ("896_o",   (896, 352),  False),
        ("896_hf",  (896, 352),  True),
    ]
    preds_cache = {"val": {}, "test": {}}
    for split in ("val", "test"):
        print(f"\n--- Chạy 6 views của soup_f_85_15.pt trên tập {split.upper()} ---")
        for vname, hw, hf in view_specs:
            tag = f"{split}_{vname}"
            preds_cache[split][vname] = run_one_eval(soup_pt, tag, data_yaml, split=split, iou_nms=IOU_NMS, hflip=hf, eval_hw=hw)

    # 2) So sánh 4-view (960+1024) vs 6-view (896+960+1024) trên VAL
    v_ms4_list = [preds_cache["val"]["960_o"], preds_cache["val"]["960_hf"],
                  preds_cache["val"]["1024_o"], preds_cache["val"]["1024_hf"]]
    v_ms4_w    = [1.0, 1.0, 0.85, 0.85]
    v_ms6_list = v_ms4_list + [preds_cache["val"]["896_o"], preds_cache["val"]["896_hf"]]
    v_ms6_w    = [1.0, 1.0, 0.85, 0.85, 0.75, 0.75]

    val_ms4_base = wbf_fuse_per_class(v_ms4_list, v_ms4_w)
    val_ms6_base = wbf_fuse_per_class(v_ms6_list, v_ms6_w)
    s4, s4_95, _, _, _ = eval_448_by_domain(val_ms4_base, orig_gt["val"])[:5]
    s6, s6_95, _, _, _ = eval_448_by_domain(val_ms6_base, orig_gt["val"])[:5]
    use_ms6 = (s6 > s4 + 1e-4)
    print(f"\n[VAL View Selection] MS4(960+1024)={s4:.4f}/{s4_95:.4f} vs MS6(896+960+1024)={s6:.4f}/{s6_95:.4f} -> Chọn {'MS6' if use_ms6 else 'MS4'}")

    sel_val_views = v_ms6_list if use_ms6 else v_ms4_list
    sel_weights   = v_ms6_w if use_ms6 else v_ms4_w

    # 3) Tối ưu ngưỡng WBF IoU RIÊNG TỪNG LỚP trên VAL
    iou_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    best_iou_by_cls = {}
    print("\n[VAL Per-Class WBF IoU Sweep]")
    for cid in range(1, 6):
        best_thr, best_ap = 0.50, -1.0
        scores_str = []
        for thr in iou_grid:
            f_tmp = wbf_fuse_per_class(sel_val_views, sel_weights, {1: thr, 2: thr, 3: thr, 4: thr, 5: thr})
            _, _, _, _, _, _, ac50, _, _ = eval_448_by_domain(f_tmp, orig_gt["val"])
            ap_c = ac50[cid - 1]
            scores_str.append(f"{thr:.2f}:{ap_c:.4f}")
            if ap_c > best_ap + 1e-5:
                best_ap, best_thr = ap_c, thr
        best_iou_by_cls[cid] = best_thr
        print(f"  {CLASS_NAMES[cid-1]:12s}: {' | '.join(scores_str)}  -> Chọn {best_thr:.2f}")

    val_after_wbf = wbf_fuse_per_class(sel_val_views, sel_weights, best_iou_by_cls)

    # 4) Tối ưu hiệu chỉnh chiều cao Dark Scratched trên VAL
    print("\n[VAL Dark Scratched Height Calibration Sweep]")
    best_hscale, best_dscr_ap = 1.00, -1.0
    for hs in [0.78, 0.82, 0.86, 0.90, 0.94, 1.00]:
        cal = calibrate_dark_scratched_height(val_after_wbf, h_scale=hs)
        a50, a95, _, _, _, _, ac50, bc50, dc50 = eval_448_by_domain(cal, orig_gt["val"])
        print(f"  h_scale={hs:.2f} -> VAL ALL={a50:.4f}/{a95:.4f} | Scr(ALL={ac50[2]:.4f}, Dark={dc50[2]:.4f})")
        if dc50[2] > best_dscr_ap + 1e-4:
            best_dscr_ap, best_hscale = dc50[2], hs
    print(f"  -> Chọn h_scale={best_hscale:.2f}")
    val_after_cal = calibrate_dark_scratched_height(val_after_wbf, h_scale=best_hscale)

    # 5) Tối ưu Partner-Agreement Score Boost trên VAL
    print("\n[VAL Paired Bright<->Dark Agreement Boost Sweep (Scratched & Severe_Rust)]")
    best_beta, best_val_all = 0.0, -1.0
    for beta in [0.0, 0.15, 0.30, 0.50, 0.75]:
        bst = apply_partner_agreement_boost(val_after_cal, stem_partner["val"], beta=beta)
        a50, a95, _, _, _, _, ac50, bc50, dc50 = eval_448_by_domain(bst, orig_gt["val"])
        print(f"  beta={beta:.2f} -> VAL ALL={a50:.4f}/{a95:.4f} | Scr={ac50[2]:.4f} (D:{dc50[2]:.4f}) | Rst={ac50[3]:.4f} (D:{dc50[3]:.4f})")
        if a50 > best_val_all + 1e-5:
            best_val_all, best_beta = a50, beta
    print(f"  -> Chọn beta={best_beta:.2f}")

    # 6) ĐÁNH GIÁ CHÍNH THỨC TRÊN TEST GỐC 704 ẢNH (448x448) VỚI CẤU HÌNH ĐÃ KHÓA TỪ VAL
    t_ms4_list = [preds_cache["test"]["960_o"], preds_cache["test"]["960_hf"],
                  preds_cache["test"]["1024_o"], preds_cache["test"]["1024_hf"]]
    t_ms6_list = t_ms4_list + [preds_cache["test"]["896_o"], preds_cache["test"]["896_hf"]]
    sel_test_views = t_ms6_list if use_ms6 else t_ms4_list

    t_base_ms4  = wbf_fuse_per_class(t_ms4_list, v_ms4_w)
    t_base_ms6  = wbf_fuse_per_class(t_ms6_list, v_ms6_w)
    t_per_cls   = wbf_fuse_per_class(sel_test_views, sel_weights, best_iou_by_cls)
    t_hcal      = calibrate_dark_scratched_height(t_per_cls, h_scale=best_hscale)
    t_final     = apply_partner_agreement_boost(t_hcal, stem_partner["test"], beta=best_beta)
    # Kiểm chứng độc lập từng kỹ thuật trên nền MS4 baseline để dễ nhìn đóng góp
    t_ms4_pcls  = wbf_fuse_per_class(t_ms4_list, v_ms4_w, best_iou_by_cls)
    t_ms4_hcal  = calibrate_dark_scratched_height(t_base_ms4, h_scale=best_hscale)
    t_ms4_boost = apply_partner_agreement_boost(t_base_ms4, stem_partner["test"], beta=best_beta)

    print("\n" + "=" * 150)
    print("BẢNG ĐỐI CHIẾU CHÍNH THỨC TRÊN TẬP TEST GỐC 704 ẢNH (448x448) — 1 MODEL ĐƠN soup_f_85_15.pt (56.7 MB)")
    print("Siêu tham số khóa từ VAL: views=%s | iou_by_cls=%s | h_scale=%.2f | partner_beta=%.2f" % (
        "MS6" if use_ms6 else "MS4", {CLASS_NAMES[k-1]: v for k, v in best_iou_by_cls.items()}, best_hscale, best_beta
    ))
    print("=" * 150)
    print(f"{'Config (1 Single .pt 56.7 MB)':34s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 150)
    print_row("0. Baseline MS4_HF(w50)",             t_base_ms4,  orig_gt["test"])
    print_row("1. MS6_HF(896+960+1024, w50)",      t_base_ms6,  orig_gt["test"])
    print_row("2. MS4 + PerClass WBF IoU (Val)",   t_ms4_pcls,  orig_gt["test"])
    print_row("3. MS4 + DarkScr h_scale (Val)",    t_ms4_hcal,  orig_gt["test"])
    print_row("4. MS4 + Partner Boost (Val)",      t_ms4_boost, orig_gt["test"])
    print_row("5. FINAL Combined (Val-Selected)",  t_final,     orig_gt["test"])
    print("=" * 150)

    # Lưu kết quả & cấu hình deploy
    (EVAL_DIR / "soup_f_85_15_final_val_selected_448.json").write_text(json.dumps(t_final))
    deploy_cfg = {
        "model_file": str(soup_pt),
        "views": [v[0] for v in (view_specs if use_ms6 else view_specs[:4])],
        "view_weights": sel_weights,
        "wbf_iou_by_class": {CLASS_NAMES[k - 1]: v for k, v in best_iou_by_cls.items()},
        "dark_scratched_h_scale": best_hscale,
        "partner_agreement_beta": best_beta,
        "partner_conf_thr": 0.35,
        "partner_iou_thr": 0.30,
    }
    cfg_path = EVAL_DIR / "deploy_config_soup_f_85_15.json"
    cfg_path.write_text(json.dumps(deploy_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu cấu hình deploy tại: {cfg_path} (Hoàn tất trong {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()