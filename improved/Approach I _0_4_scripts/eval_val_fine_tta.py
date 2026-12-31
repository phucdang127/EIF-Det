#!/usr/bin/env python3
"""
eval_val_fine_tta.py
--------------------
Script chuẩn hóa đánh giá & chọn lọc mô hình trên ĐÚNG tập VALIDATION nội bộ (384 ảnh)
được tách ra từ (train + val) bằng cùng logic seed 200..260 của N8a & N10 (không bao giờ
nằm trong 4,400 ảnh train_items và hoàn toàn tách biệt với 704 ảnh test).

Mục tiêu:
  - Đưa quy trình chọn Soup / TTA / Pruning về đúng quỹ đạo chuẩn (chọn trên VAL, đóng băng TEST).
  - Không làm rò rỉ siêu tham số sang tập TEST.

Cách chạy:
  python eval_val_fine_tta.py
"""

import json
import random
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch

import eval_n8a_n10_fine_tta as base

# Bắt buộc khai báo ở __main__ để torch.load unpickle các module Dual-Stream
DualDomainFiLMv2 = base.DualDomainFiLMv2
LocalXAttnBFDFv3 = base.LocalXAttnBFDFv3
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([DualDomainFiLMv2, LocalXAttnBFDFv3])

VAL_ROI_DIR = Path(r"D:\NEW_EXPER\new_exper\caches\n8a_val_roi_cache")
VAL_EVAL_DIR = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_val_eval_448")
SOUP_DIR = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights")

base.WORK_ROI_DIR = VAL_ROI_DIR
base.EVAL_DIR = VAL_EVAL_DIR


def get_n8a_true_val_items(data_root: Path):
    """Tái tạo chính xác 384 ảnh val_items mà N8a & N10 KHÔNG dùng để train."""
    pool_items = []
    for sp in ["train", "val"]:
        img_d, lbl_d = base.resolve_split_dirs(data_root, sp)
        for p in sorted(list(img_d.glob("*.jpg")) + list(img_d.glob("*.png"))):
            pool_items.append((p, lbl_d / f"{p.stem}.txt"))

    by_sid_cap = defaultdict(list)
    group_cls = defaultdict(Counter)
    total_cls = Counter()
    for img_p, lbl_p in pool_items:
        sid, dom, cap, crop = base.parse_ids(img_p.name)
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


def prepare_val_roi_cache(data_root: Path):
    img_out = VAL_ROI_DIR / "images" / "val"
    lbl_out = VAL_ROI_DIR / "labels" / "val"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    val_items = get_n8a_true_val_items(data_root)
    existing = list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))

    if len(existing) != len(val_items):
        print(f"Đang chuẩn bị {len(val_items)} ảnh True-Val Active-ROI ({base.ROI_W}x{base.ROI_H})...")
        def _one(item):
            ip, lp = item
            im = cv2.imread(str(ip))
            if im is None:
                return
            cv2.imwrite(str(img_out / ip.name), base.crop_and_pad_image(im), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            lines = base.remap_yolo_labels_to_roi(lp)
            (lbl_out / f"{ip.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_one, val_items))

    pair_groups = defaultdict(dict)
    for p in sorted(list(img_out.glob("*.jpg")) + list(img_out.glob("*.png"))):
        sid, dom, cap, crop = base.parse_ids(p.name)
        pair_groups[(sid, cap, crop)][dom] = str(p)
    base.PARTNER_MAP.clear()
    for d in pair_groups.values():
        if "bright" in d and "dark" in d:
            base.PARTNER_MAP[d["bright"]] = d["dark"]
            base.PARTNER_MAP[d["dark"]] = d["bright"]

    data_yaml = VAL_ROI_DIR / "data_n8a_val.yaml"
    data_yaml.write_text(
        f"path: {VAL_ROI_DIR.as_posix()}\n"
        f"train: images/val\n"
        f"val: images/val\n"
        f"test: images/val\n"
        f"nc: 5\n"
        f"names: {base.CLASS_NAMES}\n"
    )

    orig_val_gt = {}
    for _, lp in val_items:
        boxes = []
        txt = lp.read_text().strip() if lp.exists() else ""
        if txt:
            for line in txt.splitlines():
                ps = line.split()
                if len(ps) >= 5:
                    c = int(ps[0])
                    xc, yc, w, h = map(float, ps[1:5])
                    boxes.append((c, [(xc - w / 2) * base.ORIG_W, (yc - h / 2) * base.ORIG_H, w * base.ORIG_W, h * base.ORIG_H]))
        orig_val_gt[lp.stem] = boxes
    print(f"True-Val GT gốc: {len(orig_val_gt)} ảnh | Paired ROI: {len(base.PARTNER_MAP)} ảnh")
    return data_yaml, orig_val_gt


def run_val_eval(pt_path: Path, tag: str, data_yaml: Path, iou_nms: float = base.IOU_NMS,
                 hflip: bool = False, eval_hw=(960, 384)):
    pred_json = VAL_EVAL_DIR / tag / "predictions.json"
    if pred_json.exists():
        roi_preds = json.loads(pred_json.read_text())
        return base.map_roi_preds_to_448(roi_preds, unflip_x=hflip)
    base.FORCE_HFLIP_EVAL = hflip
    base.ACTIVE_EVAL_HW = eval_hw
    m = base.YOLO(str(pt_path))
    if hasattr(m.model.model[-1], "end2end"):
        m.model.model[-1].end2end = False
        m.model.end2end = False
    val_kwargs = dict(
        data=str(data_yaml),
        split="val",
        imgsz=eval_hw[0],
        batch=base.BATCH_SIZE,
        iou=iou_nms,
        save_json=True,
        plots=False,
        verbose=False,
        project=str(VAL_EVAL_DIR),
        name=tag,
        exist_ok=True,
        validator=base.CrossRunEvalValidator,
        workers=0,
    )
    try:
        m.val(**val_kwargs, nms=None)
    except TypeError:
        m.val(**val_kwargs)
    base.FORCE_HFLIP_EVAL = False
    base.ACTIVE_EVAL_HW = (base.RECT_H, base.RECT_W)
    roi_preds = json.loads((VAL_EVAL_DIR / tag / "predictions.json").read_text())
    return base.map_roi_preds_to_448(roi_preds, unflip_x=hflip)


def main():
    VAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    data_root = next((Path(c) for c in base.DATA_CANDIDATES if Path(c).exists()), None)
    assert data_root is not None, f"Không tìm thấy dataset tại {base.DATA_CANDIDATES}"

    n8a_pt = base.find_weight(base.N8A_OVERRIDE, ["n8a_wsoup_b15_m20_l65.pt"])
    n10_pt = base.find_weight(base.N10_E15_OVERRIDE, ["n10_wsoup_e15_m25_l60.pt"])
    assert n8a_pt is not None and n10_pt is not None

    candidates = [
        ("N8a_only", n8a_pt),
        ("N10_only", n10_pt),
        ("F_88_12", SOUP_DIR / "soup_f_88_12.pt"),
        ("F_85_15", SOUP_DIR / "soup_f_85_15.pt"),
        ("F_82_18", SOUP_DIR / "soup_f_82_18.pt"),
        ("F_80_20", SOUP_DIR / "soup_f_80_20.pt"),
        ("F_75_25", SOUP_DIR / "soup_f_75_25.pt"),
    ]
    candidates = [(t, p) for t, p in candidates if p is not None and p.exists()]

    if torch.cuda.is_available():
        print(f"[DEVICE] GPU: {torch.cuda.get_device_name(0)}")
    data_yaml, orig_val_gt = prepare_val_roi_cache(data_root)

    print("\n" + "=" * 146)
    print(f"ĐÁNH GIÁ CHUẨN TRÊN TẬP TRUE-VAL NỘI BỘ (384 ẢNH UNSEEN KHI TRAIN N8a/N10, iou={base.IOU_NMS})")
    print("=" * 146)
    print(f"{'True-Val Mode':30s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 146)

    results = []
    for tag, pt_p in candidates:
        preds = run_val_eval(pt_p, tag, data_yaml, iou_nms=base.IOU_NMS, hflip=False, eval_hw=(960, 384))
        (VAL_EVAL_DIR / f"{tag.lower()}_448.json").write_text(json.dumps(preds))
        a50, a95, d50 = base.print_row(tag, preds, orig_val_gt)
        results.append((a50, d50, tag, pt_p, preds))

    # Chọn Top-2 trên TRUE-VAL (và đảm bảo có F_85_15 để đối chiếu)
    results.sort(key=lambda x: -x[0])
    tta_targets = list(results[:2])
    if not any(t[2] == "F_85_15" for t in tta_targets):
        f85 = [r for r in results if r[2] == "F_85_15"]
        if f85:
            tta_targets.append(f85[0])

    print("-" * 146)
    for _, _, tag, pt_p, p960_orig in tta_targets:
        p960_flip  = run_val_eval(pt_p, f"{tag}_960_hf",  data_yaml, iou_nms=base.IOU_NMS, hflip=True,  eval_hw=(960, 384))
        p1024_orig = run_val_eval(pt_p, f"{tag}_1024_o",  data_yaml, iou_nms=base.IOU_NMS, hflip=False, eval_hw=(1024, 416))
        p1024_flip = run_val_eval(pt_p, f"{tag}_1024_hf", data_yaml, iou_nms=base.IOU_NMS, hflip=True,  eval_hw=(1024, 416))

        for w_iou in (0.50, 0.55):
            fused = base.wbf_fuse_multi([p960_orig, p960_flip], [1.0, 1.0], iou_thr=w_iou)
            (VAL_EVAL_DIR / f"{tag.lower()}_hf960_w{int(w_iou*100)}_448.json").write_text(json.dumps(fused))
            base.print_row(f"{tag}+HF960(w{int(w_iou*100)})", fused, orig_val_gt)

        fused_ms2 = base.wbf_fuse_multi([p960_orig, p1024_orig], [1.0, 0.90], iou_thr=0.50)
        (VAL_EVAL_DIR / f"{tag.lower()}_ms2_w50_448.json").write_text(json.dumps(fused_ms2))
        base.print_row(f"{tag}+MS2(960+1024,w50)", fused_ms2, orig_val_gt)

        for w_iou in (0.50, 0.55):
            fused_ms4 = base.wbf_fuse_multi([p960_orig, p960_flip, p1024_orig, p1024_flip], [1.0, 1.0, 0.85, 0.85], iou_thr=w_iou)
            (VAL_EVAL_DIR / f"{tag.lower()}_ms4_w{int(w_iou*100)}_448.json").write_text(json.dumps(fused_ms4))
            base.print_row(f"{tag}+MS4_HF(w{int(w_iou*100)})", fused_ms4, orig_val_gt)
        print("-" * 146)
    print("=" * 146)


if __name__ == "__main__":
    main()
