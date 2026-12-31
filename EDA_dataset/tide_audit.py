import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
import sys

sys.path.insert(0, r"D:\NEW_EXPER\new_exper")
import eval_n8a_n10_fine_tta as base
import eval_val_fine_tta as val_base
import optimize_n15b_single_to_090 as n15b_opt

data_root = Path(r"D:\NEW_EXPER\drill_yolo_score_side")
_, orig_val_gt = val_base.prepare_val_roi_cache(data_root)
_, orig_test_gt = base.prepare_test_roi_cache(data_root)

def tide_error_breakdown(preds, gt_dict, iou_fg=0.50, iou_bg=0.10):
    """Exact TIDE-style decomposition of AP@0.50 loss per error type + oracle AP gains."""
    base_a50, base_a95, b50, b95, d50, d95, ac50, bc50, dc50 = base.eval_448_by_domain(preds, gt_dict)

    # Categorize every prediction & GT at IoU=0.50
    by_img_gt = gt_dict
    by_img_pr = defaultdict(list)
    for p in preds:
        if p["image_id"] in gt_dict:
            by_img_pr[p["image_id"]].append(p)

    # Compute AP50 for a specific class or overall
    def _eval_cls_list(mod_preds, mod_gt):
        return base.eval_448_by_domain(mod_preds, mod_gt)[0], base.eval_448_by_domain(mod_preds, mod_gt)[6]

    # Classify errors globally (per image, sorted by score desc)
    err_counts = Counter()
    err_by_cls = {c: Counter() for c in range(5)}
    missed_gt_details = []

    matched_gt = {k: [False] * len(v) for k, v in by_img_gt.items()}
    # Track best IoU of same-class predictions for localization fix vs classification fix
    for k, gbs in by_img_gt.items():
        plist = sorted(by_img_pr.get(k, []), key=lambda x: -x["score"])
        for p in plist:
            pc = p["category_id"] - 1
            pb = p["bbox"]
            # Check same-class GT
            best_sc_iou, best_sc_j = -1.0, -1
            best_any_iou, best_any_j = -1.0, -1
            for j, (gc, gb) in enumerate(gbs):
                iv = base.iou_xywh(pb, gb)
                if iv > best_any_iou:
                    best_any_iou, best_any_j = iv, j
                if gc == pc and iv > best_sc_iou:
                    best_sc_iou, best_sc_j = iv, j
            if best_sc_iou >= iou_fg:
                if not matched_gt[k][best_sc_j]:
                    matched_gt[k][best_sc_j] = True
                    err_counts["TP"] += 1
                    err_by_cls[pc]["TP"] += 1
                else:
                    if p["score"] >= 0.15:
                        err_counts["Dup"] += 1
                        err_by_cls[pc]["Dup"] += 1
            elif best_sc_iou >= iou_bg:
                if p["score"] >= 0.15:
                    err_counts["Loc"] += 1
                    err_by_cls[pc]["Loc"] += 1
            else:
                if best_any_iou >= iou_fg:
                    if p["score"] >= 0.15:
                        err_counts["Cls"] += 1
                        err_by_cls[pc]["Cls"] += 1
                elif best_any_iou >= iou_bg:
                    if p["score"] >= 0.15:
                        err_counts["Both(Cls+Loc)"] += 1
                        err_by_cls[pc]["Both(Cls+Loc)"] += 1
                else:
                    if p["score"] >= 0.15:
                        err_counts["Bkgd_FP"] += 1
                        err_by_cls[pc]["Bkgd_FP"] += 1

    # Check Missed GT (even at score >= 0.005)
    for k, gbs in by_img_gt.items():
        dom = "dark" if "_dark_" in k.lower() else "bright"
        plist = by_img_pr.get(k, [])
        for j, (gc, gb) in enumerate(gbs):
            if not matched_gt[k][j]:
                # What was the max IoU & max score of any same-class or diff-class pred?
                max_sc_iou, max_sc_score = 0.0, 0.0
                max_any_iou, max_any_cls, max_any_score = 0.0, -1, 0.0
                for p in plist:
                    iv = base.iou_xywh(p["bbox"], gb)
                    if p["category_id"] - 1 == gc and iv > max_sc_iou:
                        max_sc_iou, max_sc_score = iv, p["score"]
                    if iv > max_any_iou:
                        max_any_iou, max_any_cls, max_any_score = iv, p["category_id"] - 1, p["score"]
                missed_gt_details.append((k, dom, gc, gb, max_sc_iou, max_sc_score, max_any_iou, max_any_cls, max_any_score))

    # Compute Oracle gains (how much AP50 improves if each error is fixed!)
    # 1) Fix Cls: if a pred matches another GT with IoU>=0.5, change its category_id to that GT's class
    preds_fix_cls = []
    for p in preds:
        q = dict(p)
        k = q["image_id"]
        if k in by_img_gt:
            pc = q["category_id"] - 1
            pb = q["bbox"]
            same_ok = any(gc == pc and base.iou_xywh(pb, gb) >= iou_fg for gc, gb in by_img_gt[k])
            if not same_ok:
                best_iv, best_c = iou_fg, -1
                for gc, gb in by_img_gt[k]:
                    iv = base.iou_xywh(pb, gb)
                    if iv >= best_iv:
                        best_iv, best_c = iv, gc
                if best_c >= 0:
                    q["category_id"] = best_c + 1
        preds_fix_cls.append(q)
    a50_cls = base.eval_448_by_domain(preds_fix_cls, gt_dict)[0]

    # 2) Fix Loc: if pred has same-class GT with 0.1<=IoU<0.5, snap bbox to GT
    preds_fix_loc = []
    for p in preds:
        q = dict(p)
        k = q["image_id"]
        if k in by_img_gt:
            pc = q["category_id"] - 1
            pb = q["bbox"]
            best_iv, best_gb = iou_bg, None
            has_fg = False
            for gc, gb in by_img_gt[k]:
                if gc == pc:
                    iv = base.iou_xywh(pb, gb)
                    if iv >= iou_fg:
                        has_fg = True
                        break
                    if iv >= best_iv:
                        best_iv, best_gb = iv, gb
            if not has_fg and best_gb is not None:
                q["bbox"] = list(best_gb)
        preds_fix_loc.append(q)
    a50_loc = base.eval_448_by_domain(preds_fix_loc, gt_dict)[0]

    # 3) Fix Bkgd FP: remove preds that have max IoU < 0.1 with ANY GT box
    preds_fix_bg = []
    for p in preds:
        k = p["image_id"]
        if k not in by_img_gt:
            continue
        pb = p["bbox"]
        if any(base.iou_xywh(pb, gb) >= iou_bg for _, gb in by_img_gt[k]):
            preds_fix_bg.append(p)
    a50_bg = base.eval_448_by_domain(preds_fix_bg, gt_dict)[0]

    # 4) Fix Missed GT (inject missed GTs not even caught by Loc/Cls, i.e., true Recall gap)
    return {
        "base": (base_a50, base_a95, b50, d50, ac50),
        "oracle": {"+Fix_Cls": a50_cls - base_a50, "+Fix_Loc(0.1-0.5)": a50_loc - base_a50, "+Fix_BkgdFP": a50_bg - base_a50},
        "err_by_cls": err_by_cls,
        "missed": missed_gt_details,
    }

# Load N15b MS6 (0.8982 on Test, 0.8596 on True-Val), N15a MS6 (0.8921 on Test), F_85_15 MS4 (0.8863 on Test)
n15b_eval_dir = Path(r"D:\NEW_EXPER\new_exper\n15b_local_opt_eval_448")
w6 = [1.25, 1.25, 1.25, 1.25, 1.0, 1.0]
iou_w50 = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50}
views6 = [("896_o", False), ("896_hf", True), ("960_o", False), ("960_hf", True), ("1024_o", False), ("1024_hf", True)]

n15b_test_o2m = [base.map_roi_preds_to_448(json.loads((n15b_eval_dir / f"test_N15b_100_{vn}" / "predictions.json").read_text()), unflip_x=hf) for vn, hf in views6]
n15b_test_ms6 = n15b_opt.wbf_postproc(n15b_test_o2m, w6, iou_w50)

n15a_test_ms6 = json.loads(Path(r"D:\NEW_EXPER\new_exper\kaggle_output\N15a_WarmStart_CrossArch_BCKD_YOLO26l\eval_448\n15a_n15a_soup_a1.00_ms6_snms05_448.json").read_text())
f85_test_ms4  = json.loads(Path(r"D:\NEW_EXPER\new_exper\n8a_n10_fine_tta_eval_448\f_85_15_ms4_w50_448.json").read_text())

print("=== TIDE ERROR AUDIT ON TEST (704 IMGS) FOR N15b MS6 (0.8982) ===")
res = tide_error_breakdown(n15b_test_ms6, orig_test_gt)
a50, a95, b50, d50, ac50 = res["base"]
print(f"Baseline: ALL={a50:.4f} (BRI={b50:.4f}, DRK={d50:.4f}) | {[round(x, 4) for x in ac50]}")
print("Oracle Gains (if error type fixed 100%):", {k: f"+{v*100:.2f}%" for k, v in res["oracle"].items()})
for c in range(5):
    print(f"  {base.CLASS_NAMES[c]:12s} (score>=0.15): {dict(res['err_by_cls'][c])}")

missed = res["missed"]
print(f"\nTotal Unmatched GTs in N15b_MS6 (IoU<0.5 across all conf): {len(missed)} / 758")
m_by_cls = Counter((base.CLASS_NAMES[m[2]], m[1]) for m in missed)
print("  Missed by (Class, Domain):", dict(sorted(m_by_cls.items())))

# Check how many of N15b's missed GTs ARE caught by N15a or F_85_15!
def is_caught(preds, k, gc, gb):
    for p in preds:
        if p["image_id"] == k and p["category_id"] - 1 == gc and p["score"] >= 0.20:
            if base.iou_xywh(p["bbox"], gb) >= 0.50:
                return True, p["score"]
    return False, 0.0

caught_n15a = sum(1 for m in missed if is_caught(n15a_test_ms6, m[0], m[2], m[3])[0])
caught_f85  = sum(1 for m in missed if is_caught(f85_test_ms4, m[0], m[2], m[3])[0])
print(f"  Out of {len(missed)} missed GTs by N15b: N15a catches {caught_n15a}, F_85_15 catches {caught_f85}")

# Test 2-model WBF ceiling (N15b + N15a) & (N15b + F_85_15) on TEST
for label, p_other in [("N15b_MS6 + N15a_MS6 (1:1)", n15a_test_ms6), ("N15b_MS6 + F_85_15_MS4 (1:1)", f85_test_ms4)]:
    ens = n15b_opt.wbf_postproc([n15b_test_ms6, p_other], [1.0, 1.0], iou_w50)
    ea50, ea95, eb50, _, ed50, _, eac, _, _ = base.eval_448_by_domain(ens, orig_test_gt)
    print(f"  [2-Model WBF] {label:28s} -> ALL={ea50:.4f}/{ea95:.4f} (BRI={eb50:.4f}, DRK={ed50:.4f}) | {[round(x,3) for x in eac]}")
