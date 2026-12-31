import json
from pathlib import Path
from collections import Counter, defaultdict
import sys

sys.path.insert(0, r"D:\NEW_EXPER\new_exper")
sys.path.insert(0, r"C:\Users\HG_TUYEN\.gemini\antigravity\brain\a16943c7-515e-4ae3-a632-a3240a12e501\scratch")
import eval_n8a_n10_fine_tta as base
import eval_val_fine_tta as val_base
import optimize_n15b_single_to_090 as n15b_opt
from tide_audit import tide_error_breakdown

data_root = Path(r"D:\NEW_EXPER\drill_yolo_score_side")
_, orig_val_gt = val_base.prepare_val_roi_cache(data_root)

n15b_eval_dir = Path(r"D:\NEW_EXPER\new_exper\n15b_local_opt_eval_448")
w6 = [1.25, 1.25, 1.25, 1.25, 1.0, 1.0]
iou_w50 = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50}
views6 = [("896_o", False), ("896_hf", True), ("960_o", False), ("960_hf", True), ("1024_o", False), ("1024_hf", True)]

n15b_val_o2m = [base.map_roi_preds_to_448(json.loads((n15b_eval_dir / f"val_N15b_100_{vn}" / "predictions.json").read_text()), unflip_x=hf) for vn, hf in views6]
n15b_val_ms6 = n15b_opt.wbf_postproc(n15b_val_o2m, w6, iou_w50)

print("=== TIDE ERROR AUDIT ON TRUE-VAL (384 IMGS) FOR N15b MS6 ===")
res_v = tide_error_breakdown(n15b_val_ms6, orig_val_gt)
a50, a95, b50, d50, ac50 = res_v["base"]
print(f"Baseline True-Val: ALL={a50:.4f} (BRI={b50:.4f}, DRK={d50:.4f}) | {[round(x, 4) for x in ac50]}")
print("Oracle Gains True-Val:", {k: f"+{v*100:.2f}%" for k, v in res_v["oracle"].items()})
for c in range(5):
    print(f"  {base.CLASS_NAMES[c]:12s} (score>=0.15): {dict(res_v['err_by_cls'][c])}")

# Inspect localization & background FP failure modes on True-Val!
print("\n=== INSPECTING LOC & BKGD_FP GEOMETRY ON TRUE-VAL ===")
by_img_pr = defaultdict(list)
for p in n15b_val_ms6:
    by_img_pr[p["image_id"]].append(p)

loc_ratios = defaultdict(list)  # (pred_area/gt_area, pred_h/gt_h, pred_w/gt_w)
split_cases = Counter()
bg_in_bg_img = Counter()
bg_in_pos_img = Counter()
bg_high_score_cids = Counter()

for k, gbs in orig_val_gt.items():
    plist = sorted(by_img_pr.get(k, []), key=lambda x: -x["score"])
    matched = [False] * len(gbs)
    for p in plist:
        pc = p["category_id"] - 1
        pb = p["bbox"]
        best_sc_iou, best_sc_j = -1.0, -1
        best_any_iou = -1.0
        for j, (gc, gb) in enumerate(gbs):
            iv = base.iou_xywh(pb, gb)
            best_any_iou = max(best_any_iou, iv)
            if gc == pc and iv > best_sc_iou:
                best_sc_iou, best_sc_j = iv, j
        if best_sc_iou >= 0.50:
            if not matched[best_sc_j]:
                matched[best_sc_j] = True
        elif best_sc_iou >= 0.10 and p["score"] >= 0.15:
            gb = gbs[best_sc_j][1]
            # Check intersection over pred area (if pred is smaller fragment inside GT -> split box!)
            xa, ya = max(pb[0], gb[0]), max(pb[1], gb[1])
            xb, yb = min(pb[0] + pb[2], gb[0] + gb[2]), min(pb[1] + pb[3], gb[1] + gb[3])
            inter = max(0.0, xb - xa) * max(0.0, yb - ya)
            iop = inter / max(pb[2] * pb[3], 1e-6)
            iog = inter / max(gb[2] * gb[3], 1e-6)
            loc_ratios[pc].append((best_sc_iou, iop, iog, pb[2]/max(gb[2],1e-6), pb[3]/max(gb[3],1e-6)))
            if matched[best_sc_j]:
                split_cases[base.CLASS_NAMES[pc]] += 1
        elif best_any_iou < 0.10 and p["score"] >= 0.15:
            if len(gbs) == 0:
                bg_in_bg_img[base.CLASS_NAMES[pc]] += 1
            else:
                bg_in_pos_img[base.CLASS_NAMES[pc]] += 1
            if p["score"] >= 0.30:
                bg_high_score_cids[base.CLASS_NAMES[pc]] += 1

for pc, items in sorted(loc_ratios.items()):
    avg_iop = sum(x[1] for x in items)/len(items)
    avg_iog = sum(x[2] for x in items)/len(items)
    avg_hr  = sum(x[4] for x in items)/len(items)
    print(f"  LOC {base.CLASS_NAMES[pc]:12s} (n={len(items)}): already_matched_GT(split)={split_cases[base.CLASS_NAMES[pc]]} | avg_IoP={avg_iop:.2f}, avg_IoG={avg_iog:.2f}, avg_h_ratio={avg_hr:.2f}")

print("Bkgd_FP (score>=0.15) on EMPTY bg images:", dict(bg_in_bg_img))
print("Bkgd_FP (score>=0.15) on DEFECT images  :", dict(bg_in_pos_img))
print("Bkgd_FP with HIGH score>=0.30           :", dict(bg_high_score_cids))
