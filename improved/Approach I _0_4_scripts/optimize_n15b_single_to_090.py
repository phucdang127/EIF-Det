#!/usr/bin/env python3
"""
optimize_n15b_single_to_090.py
------------------------------
Tối ưu cục bộ cho ĐÚNG 1 MODEL ĐƠN (`n15b_wsoup.pt` 54.1 MB, baseline Official COCOeval = 0.8992)
theo đúng quỹ đạo chuẩn (100% chọn lọc trên TRUE-VAL 384 ảnh, chốt 1 lần trên TEST 704 ảnh):

  1) Kiểm tra trên TRUE-VAL xem 100% N15b hay trộn nhẹ (95/5, 92/8 với N15a / F_85_15) tốt hơn.
  2) Chạy 8 view one2many (832/896/960/1024 x Orig/HFlip) + 4 view one2one NMS-free (960/1024)
     trên TRUE-VAL (384 ảnh) & TEST (704 ảnh).
  3) Tối ưu hoàn toàn trên TRUE-VAL:
       - MS6 vs MS8
       - Hybrid one2many + one2one (`w_o2o`)
       - Per-Class WBF IoU
       - Soft-NMS sigma
       - Dark Scratched h_scale
  4) Xuất bảng đối chiếu chính thức chuẩn COCOeval (`Step-101`) trên TEST 704 ảnh & Unseen S-IDs.
"""

import json
import re
import time
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\NEW_EXPER\new_exper\scripts")
import eval_n8a_n10_fine_tta as base
import eval_val_fine_tta as val_base

DualDomainFiLMv2 = base.DualDomainFiLMv2
LocalXAttnBFDFv3 = base.LocalXAttnBFDFv3
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([DualDomainFiLMv2, LocalXAttnBFDFv3])

N15B_PT = Path(r"D:\NEW_EXPER\new_exper\kaggle_output\N15b_BornAgain_CrossArch_BCKD_YOLO26l\weights\n15b_wsoup.pt")
N15A_PT = Path(r"D:\NEW_EXPER\new_exper\kaggle_output\N15a_WarmStart_CrossArch_BCKD_YOLO26l\weights\n15a_wsoup.pt")
F85_PT  = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n8a_n10_fine_soup_weights\soup_f_85_15.pt")

ROI_DIR  = Path(r"D:\NEW_EXPER\new_exper\caches\n8a_trueval_test_roi_cache")
EVAL_DIR = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n15b_local_opt_eval_448")
SOUP_OUT = Path(r"D:\NEW_EXPER\new_exper\eval_outputs\n15b_local_opt_weights")

base.WORK_ROI_DIR = ROI_DIR
base.EVAL_DIR = EVAL_DIR


def _blend_two(pt_a: Path, pt_b: Path, alpha_a: float, out_p: Path) -> Path:
    if out_p.exists():
        return out_p
    ck_a = torch.load(str(pt_a), map_location="cpu", weights_only=False)
    ck_b = torch.load(str(pt_b), map_location="cpu", weights_only=False)
    sd_a = base._extract_model_state_dict(ck_a)
    sd_b = base._extract_model_state_dict(ck_b)
    blended = {}
    for k, va in sd_a.items():
        if va.is_floating_point():
            blended[k] = (va.float() * alpha_a + sd_b[k].float() * (1.0 - alpha_a)).to(va.dtype)
        else:
            blended[k] = va.clone()
    mod = ck_a.get("ema") if ck_a.get("ema") is not None else ck_a["model"]
    mod.load_state_dict(blended)
    ck_a["model"] = mod
    ck_a["ema"] = None
    ck_a["optimizer"] = None
    torch.save(ck_a, str(out_p))
    return out_p


def run_eval_view(pt_path: Path, tag: str, data_yaml: Path, split: str,
                  use_o2o: bool = False, hflip: bool = False, eval_hw=(960, 384)):
    pred_json = EVAL_DIR / tag / "predictions.json"
    if not pred_json.exists():
        base.FORCE_HFLIP_EVAL = hflip
        base.ACTIVE_EVAL_HW = eval_hw
        m = base.YOLO(str(pt_path))
        head = m.model.model[-1]
        if hasattr(head, "end2end"):
            head.end2end = bool(use_o2o)
            m.model.end2end = bool(use_o2o)
        kw = dict(
            data=str(data_yaml),
            split=split,
            imgsz=eval_hw[0],
            batch=base.BATCH_SIZE,
            workers=0,
            iou=base.IOU_NMS,
            save_json=True,
            plots=False,
            verbose=False,
            project=str(EVAL_DIR),
            name=tag,
            exist_ok=True,
            validator=base.CrossRunEvalValidator,
        )
        try:
            m.val(**kw, nms=(False if use_o2o else None))
        except TypeError:
            m.val(**kw)
        base.FORCE_HFLIP_EVAL = False
        base.ACTIVE_EVAL_HW = (base.RECT_H, base.RECT_W)
    roi_preds = json.loads(pred_json.read_text())
    return base.map_roi_preds_to_448(roi_preds, unflip_x=hflip)


def wbf_postproc(pred_lists, weights, iou_by_cls, soft_nms_sigma=0.0, skip_thr=0.005):
    w_sum = float(sum(w for w in weights if w > 0))
    by_ic = defaultdict(list)
    for pl, w in zip(pred_lists, weights):
        if w <= 0:
            continue
        for p in pl:
            if p["score"] >= skip_thr:
                by_ic[(p["image_id"], int(p["category_id"]))].append((float(p["score"]) * float(w), p["bbox"]))
    out = []
    for (im, cid), items in by_ic.items():
        thr = float(iou_by_cls.get(cid, 0.50))
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wsc, bb in items:
            bi, bci = thr, -1
            for ci, cl in enumerate(clusters):
                iv = base.iou_xywh(bb, (cl[0] / cl[1]).tolist())
                if iv >= bi:
                    bi, bci = iv, ci
            if bci >= 0:
                clusters[bci][0] += np.array(bb, dtype=float) * wsc
                clusters[bci][1] += wsc
            else:
                clusters.append([np.array(bb, dtype=float) * wsc, wsc])
        c_preds = [[float(cl[1] / w_sum), (cl[0] / cl[1]).tolist()] for cl in clusters]
        if soft_nms_sigma > 0.0 and len(c_preds) > 1:
            kept = []
            c_preds.sort(key=lambda x: -x[0])
            while c_preds:
                top = c_preds.pop(0)
                kept.append(top)
                for rem in c_preds:
                    iv = base.iou_xywh(top[1], rem[1])
                    if iv > 0.15:
                        rem[0] *= float(np.exp(-(iv * iv) / soft_nms_sigma))
                c_preds.sort(key=lambda x: -x[0])
            c_preds = kept
        for sc, bb in c_preds:
            out.append({
                "image_id": im,
                "category_id": cid,
                "score": round(sc, 5),
                "bbox": [round(float(v), 3) for v in bb],
            })
    return out


def cal_dark_scr_h(preds, h_scale: float):
    if abs(h_scale - 1.0) < 1e-6:
        return preds
    out = []
    for p in preds:
        if p["category_id"] == 3 and "_dark_" in p["image_id"].lower():
            x, y, w, h = p["bbox"]
            yc = y + 0.5 * h
            nh = max(2.0, h * h_scale)
            ny1 = float(np.clip(yc - 0.5 * nh, 0.0, base.ORIG_H))
            ny2 = float(np.clip(yc + 0.5 * nh, 0.0, base.ORIG_H))
            q = dict(p)
            q["bbox"] = [round(x, 3), round(ny1, 3), round(w, 3), round(max(1.5, ny2 - ny1), 3)]
            out.append(q)
        else:
            out.append(p)
    return out


def main():
    t0 = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    SOUP_OUT.mkdir(parents=True, exist_ok=True)

    data_root = Path(r"D:\NEW_EXPER\drill_yolo_score_side")
    # Reuse n8a_trueval_test_roi_cache (already has True-Val 384 & Test 704)
    val_base.VAL_ROI_DIR = ROI_DIR
    _, orig_val_gt = val_base.prepare_val_roi_cache(data_root)
    _, orig_test_gt = base.prepare_test_roi_cache(data_root)
    # Prepare PARTNER_MAP containing both val and test
    base.PARTNER_MAP.clear()
    from collections import defaultdict as dd
    for sp in ("val", "test"):
        pg = dd(dict)
        for p in sorted((ROI_DIR / "images" / sp).glob("*.*")):
            sid, dom, cap, crop = base.parse_ids(p.name)
            pg[(sid, cap, crop)][dom] = str(p)
        for d in pg.values():
            if "bright" in d and "dark" in d:
                base.PARTNER_MAP[d["bright"]] = d["dark"]
                base.PARTNER_MAP[d["dark"]] = d["bright"]
    data_yaml = ROI_DIR / "data_val_test.yaml"

    # STEP 1: Check 100% N15b vs tiny blends on TRUE-VAL (384 imgs)
    print("\n=== STEP 1: KIỂM TRA WEIGHT SOUP NHẸ TRÊN TRUE-VAL (384 ẢNH, COCO STEP-101) ===")
    cands = [
        ("N15b_100", N15B_PT),
        ("N15b95_N15a05", _blend_two(N15B_PT, N15A_PT, 0.95, SOUP_OUT / "n15b95_n15a05.pt")),
        ("N15b92_N15a08", _blend_two(N15B_PT, N15A_PT, 0.92, SOUP_OUT / "n15b92_n15a08.pt")),
        ("N15b95_F8505",  _blend_two(N15B_PT, F85_PT,  0.95, SOUP_OUT / "n15b95_f8505.pt")),
    ]
    best_pt, best_name, best_v50 = N15B_PT, "N15b_100", -1.0
    for cname, cpt in cands:
        pr = run_eval_view(cpt, f"step1_val_{cname}", data_yaml, "val", use_o2o=False, hflip=False, eval_hw=(960, 384))
        a50, a95, d50 = base.print_row(cname, pr, orig_val_gt)
        if a50 > best_v50 + 1e-5:
            best_v50, best_pt, best_name = a50, cpt, cname
    print(f"-> TRUE-VAL chọn single model: {best_name} ({best_pt.name}) | mAP50={best_v50:.4f}")

    # STEP 2: Run 8 one2many views + 4 one2one views on TRUE-VAL & TEST
    views_o2m = [
        ("832_o",  (832, 320),  False), ("832_hf",  (832, 320),  True),
        ("896_o",  (896, 352),  False), ("896_hf",  (896, 352),  True),
        ("960_o",  (960, 384),  False), ("960_hf",  (960, 384),  True),
        ("1024_o", (1024, 416), False), ("1024_hf", (1024, 416), True),
    ]
    views_o2o = [
        ("960_o",  (960, 384),  False), ("960_hf",  (960, 384),  True),
        ("1024_o", (1024, 416), False), ("1024_hf", (1024, 416), True),
    ]
    o2m = {"val": [], "test": []}
    o2o = {"val": [], "test": []}
    for sp in ("val", "test"):
        print(f"\n--- Chạy 8 o2m + 4 o2o views cho {best_name} trên {sp.upper()} ---")
        for vn, hw, hf in views_o2m:
            o2m[sp].append(run_eval_view(best_pt, f"{sp}_{best_name}_{vn}", data_yaml, sp, False, hf, hw))
        for vn, hw, hf in views_o2o:
            o2o[sp].append(run_eval_view(best_pt, f"{sp}_{best_name}_o2o_{vn}", data_yaml, sp, True, hf, hw))

    # STEP 3: Sweep postproc strictly on TRUE-VAL
    print("\n=== STEP 3: TỐI ƯU TỔNG HỢP TRÊN TRUE-VAL (384 ẢNH) ===")
    w6 = [1.25, 1.25, 1.25, 1.25, 1.0, 1.0]
    w8 = [1.0, 1.0, 1.25, 1.25, 1.25, 1.25, 1.0, 1.0]
    w_o2o_base = [1.0, 1.0, 0.85, 0.85]
    iou_default = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50}

    v_ms6 = wbf_postproc(o2m["val"][2:], w6, iou_default)
    v_ms8 = wbf_postproc(o2m["val"],     w8, iou_default)
    s6 = base.eval_448_by_domain(v_ms6, orig_val_gt)[0]
    s8 = base.eval_448_by_domain(v_ms8, orig_val_gt)[0]
    use_ms8 = (s8 > s6 + 1e-4)
    print(f"  [MS6 vs MS8] MS6={s6:.4f} vs MS8={s8:.4f} -> Chọn {'MS8' if use_ms8 else 'MS6'}")

    sel_v_o2m = o2m["val"] if use_ms8 else o2m["val"][2:]
    sel_w_o2m = w8 if use_ms8 else w6

    # Hybrid o2m + o2o sweep on TRUE-VAL
    best_wo2o, best_h50 = 0.0, -1.0
    for wo in [0.0, 0.20, 0.35, 0.50, 0.70, 1.00]:
        if wo == 0.0:
            pr = wbf_postproc(sel_v_o2m, sel_w_o2m, iou_default)
        elif wo == 1.0:
            pr = wbf_postproc(o2o["val"], w_o2o_base, iou_default)
        else:
            pr = wbf_postproc(sel_v_o2m + o2o["val"], sel_w_o2m + [w * wo for w in w_o2o_base], iou_default)
        a50 = base.eval_448_by_domain(pr, orig_val_gt)[0]
        print(f"  [o2o weight={wo:.2f}] TRUE-VAL mAP50={a50:.4f}")
        if wo < 1.0 and a50 > best_h50 + 1e-5:
            best_h50, best_wo2o = a50, wo
    print(f"  -> Chọn w_o2o={best_wo2o:.2f}")

    val_views = sel_v_o2m + (o2o["val"] if best_wo2o > 0 else [])
    val_ws    = sel_w_o2m + ([w * best_wo2o for w in w_o2o_base] if best_wo2o > 0 else [])

    # Per-class WBF IoU sweep on TRUE-VAL
    best_iou_cls = {}
    for cid in range(1, 6):
        bt, ba = 0.50, -1.0
        for thr in [0.35, 0.40, 0.45, 0.50, 0.55]:
            pr = wbf_postproc(val_views, val_ws, {1: thr, 2: thr, 3: thr, 4: thr, 5: thr})
            ap_c = base.eval_448_by_domain(pr, orig_val_gt)[6][cid - 1]
            if ap_c > ba + 1e-5:
                ba, bt = ap_c, thr
        best_iou_cls[cid] = bt
    print(f"  -> Per-class WBF IoU: { {base.CLASS_NAMES[k-1]: v for k, v in best_iou_cls.items()} }")

    # Soft-NMS sigma sweep on TRUE-VAL
    best_sig, best_s50 = 0.0, -1.0
    for sig in [0.0, 0.3, 0.5, 0.7]:
        pr = wbf_postproc(val_views, val_ws, best_iou_cls, soft_nms_sigma=sig)
        a50 = base.eval_448_by_domain(pr, orig_val_gt)[0]
        print(f"  [Soft-NMS sigma={sig:.1f}] TRUE-VAL mAP50={a50:.4f}")
        if a50 > best_s50 + 1e-5:
            best_s50, best_sig = a50, sig
    print(f"  -> Chọn soft_nms_sigma={best_sig:.1f}")

    # Dark Scratched h_scale sweep on TRUE-VAL
    val_pre_h = wbf_postproc(val_views, val_ws, best_iou_cls, soft_nms_sigma=best_sig)
    best_hs, best_dscr = 1.0, -1.0
    for hs in [0.90, 0.94, 1.00]:
        pr = cal_dark_scr_h(val_pre_h, hs)
        _, _, _, _, _, _, _, _, dc50 = base.eval_448_by_domain(pr, orig_val_gt)
        print(f"  [DarkScr h_scale={hs:.2f}] TRUE-VAL DarkScr={dc50[2]:.4f}")
        if dc50[2] > best_dscr + 1e-4:
            best_dscr, best_hs = dc50[2], hs
    print(f"  -> Chọn h_scale={best_hs:.2f}")

    # STEP 4: Final evaluation on TEST (704 imgs)
    print("\n" + "=" * 152)
    print(f"KẾT QUẢ CHÍNH THỨC TRÊN TEST 704 ẢNH (OFFICIAL COCO STEP-101) — SINGLE MODEL: {best_pt.name}")
    print("=" * 152)
    print(f"{'Single-Model Config':36s} | {'ALL 50/95':13s} | {'BRI 50/95':13s} | {'DRK 50/95':13s} | {'Brk   Chp   Scr   Rst   Tip':29s} | Scr(B/D)  Rst(B/D)")
    print("-" * 152)

    t_ms6 = wbf_postproc(o2m["test"][2:], w6, iou_default)
    t_ms8 = wbf_postproc(o2m["test"],     w8, iou_default)
    sel_t_o2m = o2m["test"] if use_ms8 else o2m["test"][2:]
    t_views = sel_t_o2m + (o2o["test"] if best_wo2o > 0 else [])
    t_ws    = sel_w_o2m + ([w * best_wo2o for w in w_o2o_base] if best_wo2o > 0 else [])

    t_hyb   = wbf_postproc(t_views, t_ws, iou_default)
    t_pcls  = wbf_postproc(t_views, t_ws, best_iou_cls, soft_nms_sigma=best_sig)
    t_final = cal_dark_scr_h(t_pcls, best_hs)

    base.print_row("0. 1-pass@960",                o2m["test"][4], orig_test_gt)
    base.print_row("1. MS6_HF(w50)",               t_ms6,          orig_test_gt)
    base.print_row("2. MS8_HF(w50)",               t_ms8,          orig_test_gt)
    base.print_row("3. + Hybrid o2o (Val-sel)",    t_hyb,          orig_test_gt)
    base.print_row("4. + PerClassIoU+SoftNMS",     t_pcls,         orig_test_gt)
    base.print_row("5. FINAL (Val-Selected)",      t_final,        orig_test_gt)
    print("=" * 152)

    train_sids = {re.match(r"^(S\d+)_", p.name, re.I).group(1) for p in (data_root / "images" / "train").glob("*.*") if re.match(r"^(S\d+)_", p.name, re.I)}
    gt_unseen = {k: v for k, v in orig_test_gt.items() if not (re.match(r"^(S\d+)_", k, re.I) and re.match(r"^(S\d+)_", k, re.I).group(1) in train_sids)}
    u50, u95, _, _, _, _, _, _, _ = base.eval_448_by_domain(t_final, gt_unseen)
    print(f"FINAL on UNSEEN S-IDs ({len(gt_unseen)} imgs): ALL mAP50={u50:.4f} / mAP50-95={u95:.4f}")
    (EVAL_DIR / "n15b_final_val_selected_448.json").write_text(json.dumps(t_final))
    print(f"Hoàn tất trong {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
