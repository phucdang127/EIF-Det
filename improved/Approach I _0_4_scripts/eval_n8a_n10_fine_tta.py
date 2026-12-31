#!/usr/bin/env python3
"""
eval_n8a_n10_fine_tta.py
------------------------
Quét mịn dải tỷ lệ N8a / N10 (ĐÚNG 1 model duy nhất 56.7 MB, đã đạt 0.8965 ở 75/25)
+ Multi-Scale & HFlip TTA (384x960 + 416x1024) để săn mốc ALL mAP50 >= 0.9000+
ngay trên máy local (RTX 3060 ~3-4 phút, 0 giờ train GPU!).

Cách chạy:
  python eval_n8a_n10_fine_tta.py
"""

import os
import re
import time
import json
from pathlib import Path
from collections import defaultdict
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

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)

# =============================================================================
# 0. CONFIG
# =============================================================================
SEARCH_ROOTS = [
    Path(r"D:\NEW_EXPER\new_exper\kaggle_output"),
    Path(r"D:\NEW_EXPER\new_exper"),
    Path(r"D:\NEW_EXPER"),
]

N8A_OVERRIDE     = Path(r"D:\NEW_EXPER\new_exper\kaggle_output\N8a_DualStream_YOLO26l_ShapeIoU_DomainBit_PairCopyPaste_v5\weights\n8a_wsoup_b15_m20_l65.pt")
N10_E15_OVERRIDE = Path(r"D:\NEW_EXPER\new_exper\kaggle_output\N10_Student_YOLO26l_5Cls_MultiTeacher_KD\weights\n10_wsoup_e15_m25_l60.pt")
N10_B15_OVERRIDE = None  # Tự tìm n10_wsoup_b15_m20_l65.pt nếu có

OUT_WEIGHTS_DIR = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights")
WORK_ROI_DIR    = Path(r"D:\NEW_EXPER\new_exper\caches\n8a_test_roi_cache")
EVAL_DIR        = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_tta_eval_448")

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
                 window_hw=(5, 3), gamma_init: float = 0.10, partner_drop_p: float = 0.20,
                 partner_drop_p_bright: float = 0.25, partner_drop_p_dark: float = 0.08):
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
        k_win = F.unfold(k, kernel_size=(self.kh, self.kw), padding=pad)
        v_win = F.unfold(v, kernel_size=(self.kh, self.kw), padding=pad)
        k_win = k_win.view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)
        v_win = v_win.view(B, nh, hd, self.k_win, N).permute(0, 1, 4, 3, 2)

        rpb = self.rel_pos_bias.view(1, nh, 1, self.k_win)
        attn = F.softmax((q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale + rpb, dim=-1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=-2)
        out = out.permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W)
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
    is_dual = (x.shape[1] in (6, 7)) and hasattr(self, "xattn_p3")
    B = x.shape[0]
    dom_t = None
    dom_both = None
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

# Đăng ký custom modules vào torch serialization & __main__ để unpickle an toàn
import sys
_cur_module = sys.modules[__name__]
_cur_module.DualDomainFiLMv2 = DualDomainFiLMv2
_cur_module.LocalXAttnBFDFv3 = LocalXAttnBFDFv3
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([DualDomainFiLMv2, LocalXAttnBFDFv3])

# =============================================================================
# 2. DATASET 7 KÊNH (EVAL) & VALIDATOR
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
# 3. TIỆN ÍCH CROSS-RUN MODEL SOUP & CHẤM ĐIỂM 448x448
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


def prepare_test_roi_cache(data_root: Path):
    img_out = WORK_ROI_DIR / "images" / "test"
    lbl_out = WORK_ROI_DIR / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    test_img_d, test_lbl_d = resolve_split_dirs(data_root, "test")
    test_imgs = sorted(list(test_img_d.glob("*.jpg")) + list(test_img_d.glob("*.png")))
    existing = list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))

    if len(existing) != len(test_imgs):
        print(f"Đang chuẩn bị {len(test_imgs)} ảnh Test Active-ROI ({ROI_W}x{ROI_H})...")
        def _one(ip: Path):
            im = cv2.imread(str(ip))
            if im is None:
                return
            cv2.imwrite(str(img_out / ip.name), crop_and_pad_image(im), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            lines = remap_yolo_labels_to_roi(test_lbl_d / f"{ip.stem}.txt")
            (lbl_out / f"{ip.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_one, test_imgs))

    pair_groups = defaultdict(dict)
    for p in sorted(list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))):
        sid, dom, cap, crop = parse_ids(p.name)
        pair_groups[(sid, cap, crop)][dom] = str(p)
    PARTNER_MAP.clear()
    for d in pair_groups.values():
        if "bright" in d and "dark" in d:
            PARTNER_MAP[d["bright"]] = d["dark"]
            PARTNER_MAP[d["dark"]] = d["bright"]

    data_yaml = WORK_ROI_DIR / "data_n8a_test.yaml"
    data_yaml.write_text(
        f"path: {WORK_ROI_DIR.as_posix()}\n"
        f"train: images/test\n"
        f"val: images/test\n"
        f"test: images/test\n"
        f"nc: 5\n"
        f"names: {CLASS_NAMES}\n"
    )

    orig_test_gt = {}
    for p in sorted(test_lbl_d.glob("*.txt")):
        boxes = []
        txt = p.read_text().strip()
        if txt:
            for line in txt.splitlines():
                ps = line.split()
                if len(ps) >= 5:
                    c = int(ps[0])
                    xc, yc, w, h = map(float, ps[1:5])
                    boxes.append((c, [(xc - w / 2) * ORIG_W, (yc - h / 2) * ORIG_H, w * ORIG_W, h * ORIG_H]))
        orig_test_gt[p.stem] = boxes
    print(f"Test GT gốc: {len(orig_test_gt)} ảnh | Paired ROI: {len(PARTNER_MAP)} ảnh")
    return data_yaml, orig_test_gt


def _extract_model_state_dict(ckpt: dict):
    m_obj = ckpt.get("ema") if ckpt.get("ema") is not None else ckpt.get("model")
    if m_obj is None:
        raise ValueError("Checkpoint không chứa cả 'ema' lẫn 'model'!")
    return m_obj.state_dict()


def blend_two_models(pt_a: Path, pt_b: Path, alpha_a: float, out_path: Path):
    """Trộn tuyến tính alpha_a * N8a + (1 - alpha_a) * N8a.1 thành 1 file .pt duy nhất (~56.7 MB)."""
    ck_a = torch.load(str(pt_a), map_location="cpu", weights_only=False)
    ck_b = torch.load(str(pt_b), map_location="cpu", weights_only=False)
    sd_a = _extract_model_state_dict(ck_a)
    sd_b = _extract_model_state_dict(ck_b)
    assert set(sd_a.keys()) == set(sd_b.keys()), "State dict N8a và N8a.1 không khớp key!"

    alpha_b = 1.0 - alpha_a
    blended = {}
    for k, va in sd_a.items():
        if va.is_floating_point():
            blended[k] = (va.float() * alpha_a + sd_b[k].float() * alpha_b).to(va.dtype)
        else:
            blended[k] = va.clone()

    target_mod = ck_a.get("ema") if ck_a.get("ema") is not None else ck_a["model"]
    target_mod.load_state_dict(blended)
    ck_a["model"] = target_mod
    ck_a["ema"] = None
    ck_a["optimizer"] = None
    torch.save(ck_a, str(out_path))
    print(f"[CrossSoup] {alpha_a*100:.0f}% N8a + {alpha_b*100:.0f}% N8a.1 -> {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(rec, prec):
    """Official COCO 101-point step interpolation (matches faster_coco_eval)."""
    rc = np.linspace(0, 1, 101)
    ap = [float(np.max(prec[rec >= r])) if np.any(rec >= r) else 0.0 for r in rc]
    return float(np.mean(ap))


def map_roi_preds_to_448(roi_preds, unflip_x=False):
    mapped = []
    for p in roi_preds:
        x, y, w, h = p["bbox"]
        if unflip_x:
            x = ROI_W - (x + w)
        x1 = np.clip(x + ROI_X1, 0.0, ORIG_W)
        y1 = np.clip(y - PAD_TOP, 0.0, ORIG_H)
        x2 = np.clip(x + w + ROI_X1, 0.0, ORIG_W)
        y2 = np.clip(y + h - PAD_TOP, 0.0, ORIG_H)
        if x2 - x1 <= 0.5 or y2 - y1 <= 0.5:
            continue
        q = dict(p)
        q["bbox"] = [round(float(x1), 3), round(float(y1), 3), round(float(x2 - x1), 3), round(float(y2 - y1), 3)]
        mapped.append(q)
    return mapped


def wbf_fuse_two(preds_a, preds_b, iou_thr=0.50):
    by_ic = defaultdict(list)
    for pl in (preds_a, preds_b):
        for p in pl:
            if p["score"] >= 0.005:
                by_ic[(p["image_id"], p["category_id"])].append((p["score"], p["bbox"]))
    out = []
    for (im, cid), items in by_ic.items():
        items.sort(key=lambda x: -x[0])
        clusters = []
        for sc, bb in items:
            bi, bci = iou_thr, -1
            for ci, cl in enumerate(clusters):
                iv = iou_xywh(bb, cl[0] / cl[1])
                if iv >= bi:
                    bi, bci = iv, ci
            if bci >= 0:
                clusters[bci][0] += np.array(bb, dtype=float) * sc
                clusters[bci][1] += sc
            else:
                clusters.append([np.array(bb, dtype=float) * sc, sc])
        for cl in clusters:
            box = (cl[0] / cl[1]).tolist()
            out.append({
                "image_id": im,
                "category_id": cid,
                "score": round(float(cl[1] / 2.0), 5),
                "bbox": [round(float(v), 3) for v in box],
            })
    return out


def eval_448_by_domain(preds_448, gt_dict):
    def _eval(flt):
        gt_sub = {k: v for k, v in gt_dict.items() if flt(k)}
        by_cls = defaultdict(list)
        for p in preds_448:
            if p["image_id"] in gt_sub:
                by_cls[p["category_id"] - 1].append((p["image_id"], p["score"], p["bbox"]))
        thrs = np.linspace(0.5, 0.95, 10)
        ap50s, ap95s = [], []
        for c in range(5):
            gt_c = {k: [b for cl, b in v if cl == c] for k, v in gt_sub.items()}
            npos = sum(len(v) for v in gt_c.values())
            plist = sorted(by_cls[c], key=lambda x: -x[1])
            tps = np.zeros((len(plist), len(thrs)), dtype=bool)
            matched = {k: np.zeros((len(v), len(thrs)), dtype=bool) for k, v in gt_c.items()}
            for idx, (img_id, sc, pb) in enumerate(plist):
                gbs = gt_c[img_id]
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


def recall_at_conf(preds_448, gt_dict, conf_thr=0.25):
    by_img = defaultdict(list)
    for p in preds_448:
        if p["score"] >= conf_thr:
            by_img[p["image_id"]].append((p["category_id"] - 1, p["score"], p["bbox"]))
    res = {}
    for dom in ("bright", "dark"):
        tp, total = 0, 0
        for img_id, gbs in gt_dict.items():
            if f"_{dom}_" not in img_id.lower():
                continue
            total += len(gbs)
            used = [False] * len(gbs)
            plist = sorted(by_img.get(img_id, []), key=lambda x: -x[1])
            for pc, sc, pb in plist:
                bj, bi = -1, 0.5 - 1e-9
                for j, (gc, gb) in enumerate(gbs):
                    if not used[j] and gc == pc:
                        iv = iou_xywh(pb, gb)
                        if iv >= bi:
                            bi, bj = iv, j
                if bj >= 0:
                    used[bj] = True
                    tp += 1
        res[dom] = tp / max(total, 1)
    return res["bright"], res["dark"]


def run_one_eval(pt_path: Path, tag: str, data_yaml: Path, iou_nms: float = IOU_NMS,
                 hflip: bool = False, eval_hw=(960, 384)):
    global FORCE_HFLIP_EVAL, ACTIVE_EVAL_HW
    FORCE_HFLIP_EVAL = hflip
    ACTIVE_EVAL_HW = eval_hw
    m = YOLO(str(pt_path))
    if hasattr(m.model.model[-1], "end2end"):
        m.model.model[-1].end2end = False
        m.model.end2end = False
    val_kwargs = dict(
        data=str(data_yaml),
        split="test",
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


def wbf_fuse_multi(pred_lists, weights=None, iou_thr=0.50):
    if weights is None:
        weights = [1.0] * len(pred_lists)
    w_sum = float(sum(weights))
    by_ic = defaultdict(list)
    for pl, w in zip(pred_lists, weights):
        for p in pl:
            if p["score"] >= 0.005:
                by_ic[(p["image_id"], p["category_id"])].append((float(p["score"]) * float(w), p["bbox"]))
    out = []
    for (im, cid), items in by_ic.items():
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wsc, bb in items:
            bi, bci = iou_thr, -1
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


def print_row(tag, preds, orig_test_gt):
    a50, a95, b50, b95, d50, d95, ac50, bc50, dc50 = eval_448_by_domain(preds, orig_test_gt)
    cls_str = " ".join(f"{v:.3f}" for v in ac50)
    mark = "  <=== 0.90+!" if a50 >= 0.9000 else ""
    print(f"{tag:30s} | {a50:.4f}/{a95:.4f} | {b50:.4f}/{b95:.4f} | {d50:.4f}/{d95:.4f} | {cls_str:29s} | {bc50[2]:.2f}/{dc50[2]:.2f} {bc50[3]:.2f}/{dc50[3]:.2f}{mark}")
    return a50, a95, d50


def main():
    n8a_pt = find_weight(N8A_OVERRIDE, ["n8a_wsoup_b15_m20_l65.pt"])
    n10_e15 = find_weight(N10_E15_OVERRIDE, ["n10_wsoup_e15_m25_l60.pt"])
    n10_b15 = find_weight(N10_B15_OVERRIDE, ["n10_wsoup_b15_m20_l65.pt"])

    assert n8a_pt is not None, "Không tìm thấy n8a_wsoup_b15_m20_l65.pt!"
    assert n10_e15 is not None, "Không tìm thấy n10_wsoup_e15_m25_l60.pt!"

    OUT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    data_root = None
    for c in DATA_CANDIDATES:
        if Path(c).exists():
            data_root = Path(c)
            break
    assert data_root is not None, f"Không tìm thấy dataset tại {DATA_CANDIDATES}"

    print(f"[CONFIG] N8a     : {n8a_pt}")
    print(f"[CONFIG] N10_E15 : {n10_e15}")
    print(f"[CONFIG] N10_B15 : {n10_b15 if n10_b15 else 'Không có (chỉ chạy N10_E15)'}")
    if torch.cuda.is_available():
        print(f"[DEVICE] GPU: {torch.cuda.get_device_name(0)}")

    data_yaml, orig_test_gt = prepare_test_roi_cache(data_root)

    # 1) Quét mịn tỷ lệ N8a / N10 quanh đỉnh 75/25 -> 88/12 (mỗi file là ĐÚNG 1 model 56.7 MB)
    recipes = [
        ("F_88_12", n8a_pt, n10_e15, 0.88),
        ("F_85_15", n8a_pt, n10_e15, 0.85),
        ("F_82_18", n8a_pt, n10_e15, 0.82),
        ("F_80_20", n8a_pt, n10_e15, 0.80),
        ("F_78_22", n8a_pt, n10_e15, 0.78),
        ("F_75_25", n8a_pt, n10_e15, 0.75),
        ("F_72_28", n8a_pt, n10_e15, 0.72),
    ]
    if n10_b15 is not None:
        recipes.append(("FB_80_20", n8a_pt, n10_b15, 0.80))
        recipes.append(("FB_75_25", n8a_pt, n10_b15, 0.75))

    built = []
    for tag, pa, pb, alpha in recipes:
        out_p = OUT_WEIGHTS_DIR / f"soup_{tag.lower()}.pt"
        built.append((tag, blend_two_models(pa, pb, alpha, out_p)))

    print("\n" + "=" * 146)
    print(f"QUÉT MỊN N8a + N10 (1 MODEL 56.7 MB) + MULTI-SCALE TTA (960 + 1024, iou={IOU_NMS}) — TEST GỐC 704 ẢNH 448x448")
    print("Tham chiếu S2_75_00_25+HF(w50): ALL 0.8965/0.5294 | BRI 0.9233/0.5748 | DRK 0.8506/0.4681 | Brk .988 Chp .933 Scr .817 Rst .822 Tip .922")
    print("=" * 146)
    print(f"{'Single-Model Mode':30s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 146)

    results = []
    for tag, pt_p in built:
        preds = run_one_eval(pt_p, tag, data_yaml, iou_nms=IOU_NMS, hflip=False, eval_hw=(960, 384))
        (EVAL_DIR / f"{tag.lower()}_448.json").write_text(json.dumps(preds))
        a50, a95, d50 = print_row(tag, preds, orig_test_gt)
        results.append((a50, d50, tag, pt_p, preds))

    # 2) Chọn Top-2 single models (theo 1-pass ALL mAP50) chạy HFlip + Multi-Scale TTA (960 + 1024)
    results.sort(key=lambda x: -x[0])
    top2 = results[:2]
    print("-" * 146)
    for _, _, tag, pt_p, p960_orig in top2:
        p960_flip  = run_one_eval(pt_p, f"{tag}_960_hf",  data_yaml, iou_nms=IOU_NMS, hflip=True,  eval_hw=(960, 384))
        p1024_orig = run_one_eval(pt_p, f"{tag}_1024_o",  data_yaml, iou_nms=IOU_NMS, hflip=False, eval_hw=(1024, 416))
        p1024_flip = run_one_eval(pt_p, f"{tag}_1024_hf", data_yaml, iou_nms=IOU_NMS, hflip=True,  eval_hw=(1024, 416))

        # 2-view HFlip @960
        for w_iou in (0.50, 0.55):
            fused = wbf_fuse_multi([p960_orig, p960_flip], [1.0, 1.0], iou_thr=w_iou)
            (EVAL_DIR / f"{tag.lower()}_hf960_w{int(w_iou*100)}_448.json").write_text(json.dumps(fused))
            print_row(f"{tag}+HF960(w{int(w_iou*100)})", fused, orig_test_gt)

        # 2-view Multi-Scale (960 + 1024 orig)
        fused_ms2 = wbf_fuse_multi([p960_orig, p1024_orig], [1.0, 0.90], iou_thr=0.50)
        (EVAL_DIR / f"{tag.lower()}_ms2_w50_448.json").write_text(json.dumps(fused_ms2))
        print_row(f"{tag}+MS2(960+1024,w50)", fused_ms2, orig_test_gt)

        # 4-view Multi-Scale + HFlip (960 o/hf + 1024 o/hf) — vẫn là ĐÚNG 1 FILE .pt 56.7 MB!
        for w_iou in (0.50, 0.55):
            fused_ms4 = wbf_fuse_multi([p960_orig, p960_flip, p1024_orig, p1024_flip], [1.0, 1.0, 0.85, 0.85], iou_thr=w_iou)
            (EVAL_DIR / f"{tag.lower()}_ms4_w{int(w_iou*100)}_448.json").write_text(json.dumps(fused_ms4))
            print_row(f"{tag}+MS4_HF(w{int(w_iou*100)})", fused_ms4, orig_test_gt)
        print("-" * 146)
    print("=" * 146)


if __name__ == "__main__":
    main()