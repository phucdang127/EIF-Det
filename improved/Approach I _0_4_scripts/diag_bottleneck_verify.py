#!/usr/bin/env python3
"""
diag_bottleneck_verify.py
-------------------------
Script kiểm tra nhanh (zero-training, ~3-5 phút) nhằm xác minh
4 giả thuyết nút thắt cốt lõi trước khi thiết kế & huấn luyện phiên bản single-model tiếp theo:

  1. Color Audit: Kiểm tra ảnh _dark_ gốc có phải RGB thật hay grayscale (để quyết định bỏ/sửa apply_dark_clahe).
  2. Ablation tầng P3/P4/P5 + Raw Dark + NMS IoU + rect (tách riêng Bright vs Dark).
  3. Single-Model Checkpoint Soup (trung bình trọng số các checkpoint cùng run -> vẫn là 1 model duy nhất).
  4. Visual Audit: Xuất ảnh cặp Bright | Dark cho các ca FP_PartnerLeak, FP_Localization, FN điển hình.

Tự động nhận diện đường dẫn thông minh trên máy Local Windows và môi trường Kaggle.
"""

import os
import re
import sys
import copy
import glob
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss

# =============================================================================
# 0. CONFIG — TỰ ĐỘNG NHẬN DIỆN ĐƯỜNG DẪN LOCAL WINDOWS & KAGGLE
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# 1. Dataset gốc
DATA_CANDIDATES = [
    BASE_DIR / "drill_yolo_score_side",
    Path("D:/NEW_EXPER/drill_yolo_score_side"),
    Path("/kaggle/input/datasets/hoangtuyen205/drill-yolo-score"),
    Path("/kaggle/input/drill-yolo-score"),
]

# 2. Checkpoint N5.1 Best
N51_CANDIDATES = [
    BASE_DIR / "new_exper" / "kaggle_output" / "N5_1_DualStream_LocalXAttn_NWD" / "n5_1_best.pt",
    Path("D:/NEW_EXPER/new_exper/kaggle_output/N5_1_DualStream_LocalXAttn_NWD/n5_1_best.pt"),
    BASE_DIR / "N5_1_v5a_CleanStart_NeckEntryFusion_800px" / "n5_1_v5a_best.pt",
    Path("/kaggle/input/n5-1-weights/best.pt"),
    Path("/kaggle/working/n5_1_best.pt"),
]
WEIGHTS_N51_BEST = next((str(p) for p in N51_CANDIDATES if Path(p).is_file()), "")

# 3. Checkpoint N6.1 Best
N61_CANDIDATES = [
    BASE_DIR / "new_exper" / "kaggle_output" / "N6_1_DualStream_AsymWin_GroupNorm_640" / "n6_1_best.pt",
    BASE_DIR / "new_exper" / "kaggle_output" / "N6_1_DualStream_AsymWin_GroupNorm_640" / "runs" / "n6_1_dual_asym_gn_640" / "weights" / "best.pt",
    Path("D:/NEW_EXPER/new_exper/kaggle_output/N6_1_DualStream_AsymWin_GroupNorm_640/n6_1_best.pt"),
    BASE_DIR / "new_exper" / "kaggle_output" / "N6_DualStream_BiGatedFuse_768" / "n6_best.pt",
    Path("/kaggle/working/runs/N6_1/weights/best.pt"),
    Path("/kaggle/working/n6_1_best.pt"),
]
WEIGHTS_N61_BEST = next((str(p) for p in N61_CANDIDATES if Path(p).is_file()), "")

# 4. Danh sách các checkpoint cùng run N6.1 để test Single-Model Checkpoint Soup (SWA)
N61_RUN_WEIGHTS = BASE_DIR / "new_exper" / "kaggle_output" / "N6_1_DualStream_AsymWin_GroupNorm_640" / "runs" / "n6_1_dual_asym_gn_640" / "weights"
if N61_RUN_WEIGHTS.is_dir():
    N61_SOUP_PATHS = [
        str(N61_RUN_WEIGHTS / "best.pt"),
        str(N61_RUN_WEIGHTS / "epoch50.pt"),
        str(N61_RUN_WEIGHTS / "epoch55.pt"),
        str(N61_RUN_WEIGHTS / "epoch60.pt"),
        str(N61_RUN_WEIGHTS / "last.pt"),
    ]
else:
    N61_SOUP_PATHS = [
        WEIGHTS_N61_BEST,
        "/kaggle/working/runs/N6_1/weights/epoch50.pt",
        "/kaggle/working/runs/N6_1/weights/epoch55.pt",
        "/kaggle/working/runs/N6_1/weights/epoch60.pt",
        "/kaggle/working/runs/N6_1/weights/last.pt",
    ]

# 5. Thư mục đầu ra
if Path("/kaggle/working").exists():
    OUT_DIR = Path("/kaggle/working/diag_outputs")
else:
    OUT_DIR = Path(__file__).resolve().parent / "diag_bottleneck_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMGSZ = 640
BATCH = 8
CLASS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]


# =============================================================================
# 1. ĐỊNH NGHĨA CÁC MODULE DUAL-STREAM (ĐỂ TORCH.LOAD UNPICKLE CHUẨN)
# =============================================================================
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
        mu = x.mean(dim=(2, 3))
        sd = x.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        stats = torch.cat([mu, sd], dim=1)
        gb = self.mlp(stats).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class LocalXAttnBFDF(nn.Module):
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
        self.out_proj = nn.Sequential(nn.Conv2d(dim, channels, 1, bias=False), nn.GroupNorm(32, channels))
        self.rel_pos_bias = nn.Parameter(torch.zeros(1, num_heads, 1, self.k_win))
        gate_mid = max(16, channels // 4)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, gate_mid, 1, bias=False),
            nn.GroupNorm(min(16, gate_mid), gate_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_mid, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

    def forward(self, f_target: torch.Tensor, f_partner: torch.Tensor) -> torch.Tensor:
        if self.training and self.partner_drop_p > 0.0:
            B = f_target.shape[0]
            keep = (torch.rand(B, 1, 1, 1, device=f_target.device) >= self.partner_drop_p).to(f_target.dtype)
            f_partner = f_partner * keep + f_target.detach() * (1.0 - keep)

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
        attn_logits = (q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale + self.rel_pos_bias
        attn = F.softmax(attn_logits, dim=-1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=-2)
        out = out.permute(0, 1, 3, 2).contiguous().view(B, nh * hd, H, W)
        out = self.out_proj(out)
        gate = self.spatial_gate(torch.cat([f_target, out], dim=1))
        return f_target + self.gamma * (gate * out)


class NWDBboxLoss(BboxLoss):
    def __init__(self, reg_max: int = 16, nwd_weight: float = 0.25):
        super().__init__(reg_max)
        self.nwd_weight = nwd_weight


def _diag_dual_predict_once(self, x, profile=False, visualize=False, embed=None):
    is_dual = (x.shape[1] == 6) and hasattr(self, "xattn_p3")
    B = x.shape[0]
    if is_dual:
        x = torch.cat([x[:, :3], x[:, 3:]], dim=0)
    y = []
    xattn_map = {4: self.xattn_p3, 6: self.xattn_p4, 10: self.xattn_p5} if is_dual else {}
    for m in self.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        if is_dual and m.i == 0 and hasattr(self, "stem_film"):
            x = self.stem_film(x)
        if is_dual and m.i in xattn_map:
            f_t, f_p = x[:B], x[B:]
            f_fused = xattn_map[m.i](f_t, f_p)
            if m.i == 10:
                x = f_fused
            y.append(f_fused if m.i in self.save else None)
        else:
            y.append(x if m.i in self.save else None)
    return x


def _dummy_init_criterion(self):
    return DetectionModel.init_criterion(self)


# Gán alias methods an toàn cho cả N5.1, N6, N6.1
for name in ["_diag_dual_predict_once", "_n5_dual_predict_once", "_n6_dual_predict_once", "_n61_dual_predict_once", "_dual_predict_once", "_predict_once"]:
    setattr(DetectionModel, name, _diag_dual_predict_once)
    setattr(sys.modules["__main__"], name, _diag_dual_predict_once)

for name in ["_dummy_init_criterion", "_n5_init_criterion", "_n6_init_criterion", "_n61_init_criterion", "_init_criterion"]:
    setattr(DetectionModel, name, _dummy_init_criterion)
    setattr(sys.modules["__main__"], name, _dummy_init_criterion)

for cls in [DualDomainFiLM, LocalXAttnBFDF, NWDBboxLoss]:
    setattr(sys.modules["__main__"], cls.__name__, cls)


# =============================================================================
# 2. TIỆN ÍCH DATASET, PAIRING & ĐÁNH GIÁ TÁCH RIÊNG BRIGHT / DARK
# =============================================================================
def find_data_root() -> Path:
    for c in DATA_CANDIDATES:
        p = Path(c)
        if p.is_dir():
            return p
    glob_cands = glob.glob("/kaggle/input/**/drill-yolo-score*", recursive=True)
    if glob_cands:
        return Path(glob_cands[0])
    raise FileNotFoundError(f"Không tìm thấy dataset tại các vị trí: {DATA_CANDIDATES}")


def parse_pair_key(fname: str):
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", Path(fname).stem)
    if m:
        return (m.group(1), m.group(3), m.group(4)), m.group(2)
    return None, None


def build_partner_map(data_root: Path):
    all_imgs = list(data_root.rglob("*.jpg")) + list(data_root.rglob("*.png"))
    groups = defaultdict(dict)
    for p in all_imgs:
        k, dom = parse_pair_key(p.name)
        if k:
            groups[k][dom] = str(p)
    pmap = {}
    for k, d in groups.items():
        if "bright" in d and "dark" in d:
            pmap[d["bright"]] = d["dark"]
            pmap[d["dark"]] = d["bright"]
    return pmap


DARK_MODE = "clahe_blue"  # 'clahe_blue' | 'raw' | 'lab_clahe'
PARTNER_MAP = {}
EVAL_RECT = False
EVAL_PAD = 0.0


def preprocess_dark(bgr_img: np.ndarray, fname: str) -> np.ndarray:
    if "_dark_" not in fname.lower():
        return bgr_img
    if DARK_MODE == "raw":
        return bgr_img
    if DARK_MODE == "lab_clahe":
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # Mặc định giống N5.1 / N6.1
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(bgr_img[:, :, 0])
    return np.stack([enh, enh, enh], axis=2)


class DiagDualDataset(YOLODataset):
    def load_image(self, i, rect_mode=True, **kwargs):
        im_t, hw_orig, hw_res = super().load_image(i, rect_mode=rect_mode, **kwargs)
        if im_t.ndim == 3 and im_t.shape[2] == 6:
            return im_t, hw_orig, hw_res
        f_t = self.im_files[i]
        f_p = PARTNER_MAP.get(f_t) or PARTNER_MAP.get(str(Path(f_t).resolve())) or f_t
        im_t = preprocess_dark(im_t, os.path.basename(f_t))
        im_p = cv2.imread(str(f_p))
        if im_p is None:
            im_p = im_t.copy()
        else:
            if im_p.shape[:2] != im_t.shape[:2]:
                im_p = cv2.resize(im_p, (im_t.shape[1], im_t.shape[0]), interpolation=cv2.INTER_LINEAR)
            im_p = preprocess_dark(im_p, os.path.basename(f_p))
        return np.concatenate([im_t, im_p], axis=2), hw_orig, hw_res


class DiagDualValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        model = getattr(self, "model", None)
        if model is not None and hasattr(model, "stride"):
            gs = max(int(model.stride.max()), 32)
        elif getattr(self, "stride", None) is not None:
            gs = max(int(self.stride), 32)
        else:
            gs = 32
        return DiagDualDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch or self.args.batch,
            augment=False,
            hyp=self.args,
            rect=EVAL_RECT,
            cache=None,
            single_cls=self.args.single_cls,
            stride=gs,
            pad=EVAL_PAD,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=1.0,
        )


def iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def load_test_gt(test_lbl_dir: Path):
    gt = {}
    for p in sorted(test_lbl_dir.glob("*.txt")):
        boxes = []
        try:
            txt = p.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if txt:
            for line in txt.splitlines():
                ps = line.split()
                if len(ps) >= 5:
                    c = int(ps[0])
                    xc, yc, w, h = map(float, ps[1:5])
                    boxes.append((c, [(xc - w / 2) * 448.0, (yc - h / 2) * 448.0, w * 448.0, h * 448.0]))
        gt[p.stem] = boxes
    return gt


def compute_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz_fn(np.interp(x, mrec, mpre), x))


def eval_json_by_domain(pred_json: Path, gt_dict: dict):
    preds = json.loads(pred_json.read_text(encoding="utf-8"))

    def _eval(flt):
        gt_sub = {k: v for k, v in gt_dict.items() if flt(k)}
        by_cls = defaultdict(list)
        for p in preds:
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
    b50, b95, _ = _eval(lambda k: "_bright_" in k.lower())
    d50, d95, _ = _eval(lambda k: "_dark_" in k.lower())
    return a50, a95, b50, b95, d50, d95, ac50, preds


# =============================================================================
# 3. CHECK 1: AUDIT KÊNH MÀU THẬT CỦA ẢNH _DARK_ VÀ _BRIGHT_
# =============================================================================
def run_color_audit(test_img_dir: Path, test_gt: dict):
    print("\n" + "=" * 90)
    print("CHECK 1: KIỂM TRA KÊNH MÀU THẬT (RGB vs GRAYSCALE) CỦA ẢNH _DARK_ & _BRIGHT_")
    print("=" * 90)
    for dom in ["bright", "dark"]:
        imgs = sorted([p for p in test_img_dir.glob("*.jpg") if f"_{dom}_" in p.name.lower()])[:120]
        br_diffs, gr_diffs, max_diffs = [], [], []
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            b, g, r = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
            br_diffs.append(np.mean(np.abs(b - r)))
            gr_diffs.append(np.mean(np.abs(g - r)))
            max_diffs.append(np.max(np.abs(b - r)))
        print(
            f"  {dom.upper():6s} (n={len(br_diffs):3d}): mean|B-R|={np.mean(br_diffs):.3f}, "
            f"mean|G-R|={np.mean(gr_diffs):.3f}, max|B-R|={np.max(max_diffs):.1f}"
        )

    # Tạo ảnh so sánh 4 mẫu Dark có Severe_Rust hoặc Scratched: Raw | Blue-CLAHE | LAB-CLAHE
    dark_samples = [
        p for p in sorted(test_img_dir.glob("*.jpg"))
        if "_dark_" in p.name.lower() and any(c in (2, 3) for c, _ in test_gt.get(p.stem, []))
    ][:4]
    rows = []
    for p in dark_samples:
        im = cv2.imread(str(p))
        if im is None:
            continue
        clahe_b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im[:, :, 0])
        im_blue = np.stack([clahe_b, clahe_b, clahe_b], axis=2)
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        im_lab = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        panels = []
        for tag, img_v in [("Raw Dark", im), ("Blue-CLAHE (hien tai)", im_blue), ("LAB-CLAHE (L=1.5)", im_lab)]:
            v = img_v.copy()
            cv2.putText(v, tag, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            panels.append(v)
        rows.append(np.hstack(panels))
    if rows:
        out_p = OUT_DIR / "diag_dark_channels.jpg"
        cv2.imwrite(str(out_p), np.vstack(rows))
        print(f"  -> Đã lưu ảnh so sánh tiền xử lý Dark: {out_p}")


# =============================================================================
# 4. CHECK 2 & 3: ABLATION + SINGLE-MODEL CHECKPOINT SOUP
# =============================================================================
def run_eval_case(weight_path: str, yaml_path: Path, test_gt: dict, exp_name: str,
                  dark_mode="clahe_blue", zero_levels=(), nms_iou=0.45, rect=False, pad=0.0, force_rerun=False):
    global DARK_MODE, EVAL_RECT, EVAL_PAD
    DARK_MODE = dark_mode
    EVAL_RECT = rect
    EVAL_PAD = pad

    save_dir = OUT_DIR / f"eval_{exp_name}"
    pred_json = save_dir / "predictions.json"
    if not pred_json.exists() or force_rerun:
        device = 0 if torch.cuda.is_available() else "cpu"
        m = YOLO(weight_path)
        det = m.model
        for lv in zero_levels:
            mod = getattr(det, f"xattn_{lv}", None)
            if mod is not None and hasattr(mod, "gamma"):
                with torch.no_grad():
                    mod.gamma.zero_()

        m.val(
            data=str(yaml_path),
            split="test",
            imgsz=IMGSZ,
            batch=BATCH,
            iou=nms_iou,
            save_json=True,
            plots=False,
            verbose=False,
            project=str(OUT_DIR),
            name=f"eval_{exp_name}",
            exist_ok=True,
            validator=DiagDualValidator,
            workers=0,
            device=device,
        )

    a50, a95, b50, b95, d50, d95, ac50, preds = eval_json_by_domain(pred_json, test_gt)
    print(
        f"{exp_name:28s} | ALL {a50:.4f}/{a95:.4f} | BRI {b50:.4f}/{b95:.4f} | "
        f"DRK {d50:.4f}/{d95:.4f} | "
        f"Brk {ac50[0]:.3f} Chp {ac50[1]:.3f} Scr {ac50[2]:.3f} Rst {ac50[3]:.3f} Tip {ac50[4]:.3f}"
    )
    return preds


def extract_model_obj(ck):
    if ck.get("model") is not None:
        return ck["model"]
    if ck.get("ema") is not None:
        m = ck["ema"]
        return getattr(m, "ema", m)
    raise ValueError("Không tìm thấy model hoặc ema trong checkpoint")


def build_single_model_soup(ckpt_paths, out_path: Path):
    valid = [p for p in ckpt_paths if p and Path(p).is_file()]
    if len(valid) < 2:
        print(f"  [Soup] Cần >=2 checkpoint cùng run, hiện chỉ thấy {len(valid)} file -> bỏ qua.")
        return None
    print(f"  [Soup] Đang trung bình trọng số {len(valid)} checkpoints thành 1 model duy nhất:")
    for p in valid:
        print(f"    - {p}")
    base_ckpt = torch.load(valid[0], map_location="cpu", weights_only=False)
    m0 = extract_model_obj(base_ckpt)
    avg_sd = copy.deepcopy(m0.state_dict())
    for k, v in avg_sd.items():
        if v.is_floating_point():
            avg_sd[k] = v.float()
    for p in valid[1:]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = extract_model_obj(ck).state_dict()
        for k, v in avg_sd.items():
            if v.is_floating_point():
                avg_sd[k] += sd[k].float()
    for k, v in avg_sd.items():
        if v.is_floating_point():
            avg_sd[k] = (v / len(valid)).to(m0.state_dict()[k].dtype)
    m0.load_state_dict(avg_sd)
    base_ckpt["model"] = m0
    base_ckpt["ema"] = None
    torch.save(base_ckpt, str(out_path))
    print(f"  [Soup] Đã lưu single-model soup: {out_path}")
    return str(out_path)


# =============================================================================
# 5. CHECK 4: VISUALIZE 12 CA LỖI ĐIỂN HÌNH (BRIGHT | DARK SIDE-BY-SIDE)
# =============================================================================
def draw_boxes(img, gboxes, pboxes):
    vis = img.copy()
    # GT màu xanh lá
    for c, (x, y, w, h) in gboxes:
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 220, 0), 2)
        cv2.putText(vis, f"GT:{CLASS_NAMES[c][:4]}", (int(x), max(14, int(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 0), 1)
    # Pred màu đỏ
    for c, sc, (x, y, w, h) in pboxes:
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 60, 255), 2)
        cv2.putText(vis, f"P:{CLASS_NAMES[c][:4]} {sc:.2f}", (int(x), min(440, int(y + h) + 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 60, 255), 1)
    return vis


def save_error_collage(preds, test_img_dir: Path, test_gt: dict):
    by_img = defaultdict(list)
    for p in preds:
        if p["score"] >= 0.25:
            by_img[p["image_id"]].append((p["category_id"] - 1, p["score"], p["bbox"]))

    # Map bright <-> dark stems
    stem_to_path = {p.stem: p for p in test_img_dir.glob("*.jpg")}
    pairs = defaultdict(dict)
    for s in test_gt:
        k, dom = parse_pair_key(s)
        if k:
            pairs[k][dom] = s

    partner_leak, loc_errs, fn_errs = [], [], []
    for k, d in sorted(pairs.items()):
        if "bright" not in d or "dark" not in d:
            continue
        bs, ds = d["bright"], d["dark"]
        bg, dg = test_gt[bs], test_gt[ds]
        bp, dp = by_img[bs], by_img[ds]

        # 1) PartnerLeak trên Dark (pred ở Dark khớp GT Bright >=0.3 nhưng không có GT Dark cùng class)
        for pc, sc, pb in dp:
            has_dg = any(gc == pc and iou_xywh(pb, gb) >= 0.1 for gc, gb in dg)
            match_bg = any(gc == pc and iou_xywh(pb, gb) >= 0.3 for gc, gb in bg)
            if (not has_dg) and match_bg and pc in (2, 4):
                partner_leak.append((sc, bs, ds, f"PartnerLeak Dark {CLASS_NAMES[pc]}"))
                break

        # 2) Localization FP (0.15 <= IoU < 0.48 trên Scratched / Severe_Rust)
        for dom_s, gbs, pbs in [(bs, bg, bp), (ds, dg, dp)]:
            for pc, sc, pb in pbs:
                if pc not in (2, 3):
                    continue
                best_i = max([iou_xywh(pb, gb) for gc, gb in gbs if gc == pc] + [0.0])
                if 0.15 <= best_i < 0.48:
                    loc_errs.append((sc, bs, ds, f"LocFP IoU={best_i:.2f} {CLASS_NAMES[pc]}"))
                    break

        # 3) FN trên Severe_Rust / Scratched (không có pred >=0.25 nào khớp IoU>=0.5)
        for gc, gb in bg:
            if gc in (2, 3) and not any(pc == gc and iou_xywh(pb, gb) >= 0.5 for pc, _, pb in bp):
                fn_errs.append((1.0, bs, ds, f"FN Bright {CLASS_NAMES[gc]}"))
                break

    selected = (
        sorted(partner_leak, key=lambda x: -x[0])[:4]
        + sorted(loc_errs, key=lambda x: -x[0])[:4]
        + fn_errs[:4]
    )
    rows = []
    for _, bs, ds, tag in selected:
        if bs not in stem_to_path or ds not in stem_to_path:
            continue
        im_b = cv2.imread(str(stem_to_path[bs]))
        im_d = cv2.imread(str(stem_to_path[ds]))
        if im_b is None or im_d is None:
            continue
        vb = draw_boxes(im_b, test_gt[bs], by_img[bs])
        vd = draw_boxes(im_d, test_gt[ds], by_img[ds])
        cv2.putText(vb, f"BRIGHT | {tag}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)
        cv2.putText(vd, f"DARK   | {bs.split('_')[0]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)
        rows.append(np.hstack([vb, vd]))
    if rows:
        out_p = OUT_DIR / "diag_error_cases.jpg"
        cv2.imwrite(str(out_p), np.vstack(rows))
        print(f"  -> Đã lưu ảnh 12 ca lỗi điển hình (GT=Xanh, Pred=Đỏ): {out_p}")


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    global PARTNER_MAP
    data_root = find_data_root()
    test_img_dir = data_root / "images" / "test"
    test_lbl_dir = data_root / "labels" / "test"
    if not test_img_dir.exists():
        test_img_dir = data_root / "test" / "images"
        test_lbl_dir = data_root / "test" / "labels"

    print(f"[CONFIG] DATA_ROOT       : {data_root.resolve()}")
    print(f"[CONFIG] WEIGHTS_N51_BEST: {WEIGHTS_N51_BEST if WEIGHTS_N51_BEST else '(Không tìm thấy)'}")
    print(f"[CONFIG] WEIGHTS_N61_BEST: {WEIGHTS_N61_BEST if WEIGHTS_N61_BEST else '(Không tìm thấy)'}")
    print(f"[CONFIG] OUT_DIR         : {OUT_DIR.resolve()}")

    PARTNER_MAP = build_partner_map(data_root)
    test_gt = load_test_gt(test_lbl_dir)
    print(f"[CONFIG] Paired images: {len(PARTNER_MAP)} | Test GT: {len(test_gt)}")

    # Ghi file YAML dạng Posix path (dấu /)
    yaml_path = OUT_DIR / "diag_test.yaml"
    posix_root = str(data_root.resolve()).replace("\\", "/")
    posix_test = str(test_img_dir.resolve()).replace("\\", "/")
    yaml_path.write_text(
        f"path: {posix_root}\n"
        f"train: {posix_test}\n"
        f"val: {posix_test}\n"
        f"test: {posix_test}\n"
        f"nc: 5\n"
        f"names: {CLASS_NAMES}\n",
        encoding="utf-8"
    )

    # Check 1: Color Audit
    run_color_audit(test_img_dir, test_gt)

    # Check 2: Ablation trên N6.1_best và N5.1_best
    print("\n" + "=" * 115)
    print("CHECK 2: ZERO-TRAINING ABLATION (TÁCH RIÊNG BRIGHT vs DARK)")
    print("=" * 115)
    ref_preds = None

    if WEIGHTS_N61_BEST and Path(WEIGHTS_N61_BEST).is_file():
        ref_preds = run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_baseline_clahe")
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_raw_dark_no_clahe", dark_mode="raw")
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_lab_clahe", dark_mode="lab_clahe")
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_zero_P3", zero_levels=("p3",))
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_zero_P4", zero_levels=("p4",))
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_zero_P5", zero_levels=("p5",))
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_nms_iou_060", nms_iou=0.60)
        run_eval_case(WEIGHTS_N61_BEST, yaml_path, test_gt, "N61_rect_true_pad05", rect=True, pad=0.5)
    else:
        print(f"  [Bỏ qua N6.1] Không thấy file: {WEIGHTS_N61_BEST}")

    if WEIGHTS_N51_BEST and Path(WEIGHTS_N51_BEST).is_file():
        p51 = run_eval_case(WEIGHTS_N51_BEST, yaml_path, test_gt, "N51_baseline_clahe")
        run_eval_case(WEIGHTS_N51_BEST, yaml_path, test_gt, "N51_raw_dark_no_clahe", dark_mode="raw")
        run_eval_case(WEIGHTS_N51_BEST, yaml_path, test_gt, "N51_zero_P3", zero_levels=("p3",))
        run_eval_case(WEIGHTS_N51_BEST, yaml_path, test_gt, "N51_nms_iou_060", nms_iou=0.60)
        if ref_preds is None:
            ref_preds = p51
    else:
        print(f"  [Bỏ qua N5.1] Không thấy file: {WEIGHTS_N51_BEST}")

    # Check 3: Single-Model Checkpoint Soup (N6.1)
    print("\n" + "=" * 115)
    print("CHECK 3: SINGLE-MODEL CHECKPOINT SOUP (TRUNG BÌNH TRỌNG SỐ CÙNG RUN -> 1 MODEL DUY NHẤT)")
    print("=" * 115)
    soup_path = build_single_model_soup(N61_SOUP_PATHS, OUT_DIR / "n61_soup_single.pt")
    if soup_path:
        run_eval_case(soup_path, yaml_path, test_gt, "N61_single_soup")

    # Check 4: Visual collage
    if ref_preds is not None:
        print("\n" + "=" * 115)
        print("CHECK 4: XUẤT ẢNH 12 CA LỖI ĐIỂN HÌNH (FP_PartnerLeak / FP_Localization / FN)")
        print("=" * 115)
        save_error_collage(ref_preds, test_img_dir, test_gt)

    print(f"\nHoàn tất toàn bộ xác minh nút thắt! Kết quả đã lưu tại: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
