import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(r"D:\NEW_EXPER")
DATA_ROOT = ROOT / "drill_yolo_score_side"
OUT_DIR = ROOT / "improved_roadmap" / "eda_visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAIR_STATS_PATH = ROOT / "new_exper" / "eval_outputs" / "local_audit_out" / "specimen_and_pair_stats.json"

CLS_NAMES = ["Broken", "Chipped", "Scratched", "Severe_Rust", "Tip_Wear"]
CLS_COLORS = {
    0: "#EF4444",  # Broken
    1: "#F59E0B",  # Chipped
    2: "#22C55E",  # Scratched
    3: "#38BDF8",  # Severe_Rust
    4: "#A855F7",  # Tip_Wear
}
ORIG_W, ORIG_H = 448, 448
ROI_X1, ROI_X2 = 128, 320


def parse_ids(fname: str):
    stem = Path(fname).stem
    m = re.match(r"^(S[^_]+).*?_(bright|dark)_(\d+)_crop_(\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1), m.group(2).lower(), m.group(3), m.group(4)
    dom = "dark" if "_dark_" in stem.lower() else "bright"
    return stem.split("_")[0], dom, "0", "0"


def build_exact_n8a_split(pool_records):
    by_sid_cap = defaultdict(list)
    group_cls = defaultdict(Counter)
    total_cls = Counter()
    for rec in pool_records:
        by_sid_cap[(rec["sid"], rec["cap"])].append(rec)
        for b in rec["boxes"]:
            group_cls[(rec["sid"], rec["cap"])][b["cid"]] += 1
            total_cls[b["cid"]] += 1

    all_sids = sorted(set(k[0] for k in by_sid_cap))
    best_val_keys, best_score = None, 1e9
    for try_seed in range(200, 260):
        rng = random.Random(try_seed)
        sids = list(all_sids)
        rng.shuffle(sids)
        val_keys = set()
        unseen_target = int(len(pool_records) * 0.04)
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
        seen_target = int(len(pool_records) * 0.04)
        cur_seen = 0
        rem_keys = [k for k in by_sid_cap if k[0] not in unseen_sids]
        rng.shuffle(rem_keys)
        for k in rem_keys:
            if cur_seen + len(by_sid_cap[k]) <= seen_target + 24:
                val_keys.add(k)
                cur_seen += len(by_sid_cap[k])
            if cur_seen >= seen_target:
                break
        val_cls = Counter()
        for k in val_keys:
            val_cls.update(group_cls[k])
        val_n = sum(len(by_sid_cap[k]) for k in val_keys)
        if not (340 <= val_n <= 420):
            continue
        ratio = val_n / len(pool_records)
        err = sum(abs(val_cls[c] / max(total_cls[c], 1) - ratio) for c in range(5))
        if err < best_score:
            best_score = err
            best_val_keys = val_keys

    tr = [r for k, rs in by_sid_cap.items() if k not in best_val_keys for r in rs]
    va = [r for k, rs in by_sid_cap.items() if k in best_val_keys for r in rs]
    return tr, va


def compute_dhash64(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def main():
    print("Scanning drill_yolo_score_side...", flush=True)
    records_by_split = {}
    all_records = []
    stray_cls = Counter()
    dims_set = Counter()

    for sp in ("train", "val", "test"):
        img_dir = DATA_ROOT / "images" / sp
        lbl_dir = DATA_ROOT / "labels" / sp
        imgs = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        recs = []
        for idx, ip in enumerate(imgs):
            sid, dom, cap, crop = parse_ids(ip.name)
            lp = lbl_dir / f"{ip.stem}.txt"
            boxes = []
            if lp.exists():
                for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    ps = ln.strip().split()
                    if len(ps) >= 5:
                        cid = int(ps[0])
                        if cid not in range(5):
                            stray_cls[cid] += 1
                            continue
                        xc, yc, bw, bh = map(float, ps[1:5])
                        x1 = (xc - bw / 2.0) * ORIG_W
                        y1 = (yc - bh / 2.0) * ORIG_H
                        w_px = bw * ORIG_W
                        h_px = bh * ORIG_H
                        boxes.append({
                            "cid": cid, "xc_n": xc, "yc_n": yc, "w_n": bw, "h_n": bh,
                            "x1": x1, "y1": y1, "x2": x1 + w_px, "y2": y1 + h_px,
                            "w": w_px, "h": h_px, "area_px": w_px * h_px,
                            "area_pct": 100.0 * (w_px * h_px) / (ORIG_W * ORIG_H),
                        })

            im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            h_img, w_img = im.shape[:2]
            dims_set[(w_img, h_img)] += 1
            mean_g = float(im.mean())
            std_g = float(im.std())
            lap_var = float(cv2.Laplacian(im, cv2.CV_64F).var())
            roi_mean = float(im[:, ROI_X1:ROI_X2].mean())
            side_pixels = np.concatenate([im[:, :ROI_X1], im[:, ROI_X2:]], axis=1)
            side_mean = float(side_pixels.mean())
            side_max = int(side_pixels.max())
            dh = compute_dhash64(im[:, ROI_X1:ROI_X2])

            # Contrast delta for each box vs local outer ring (8px)
            for b in boxes:
                ix1 = max(0, int(round(b["x1"])))
                iy1 = max(0, int(round(b["y1"])))
                ix2 = min(w_img, int(round(b["x2"])))
                iy2 = min(h_img, int(round(b["y2"])))
                if ix2 > ix1 and iy2 > iy1:
                    inner = im[iy1:iy2, ix1:ix2]
                    ox1, oy1 = max(0, ix1 - 10), max(0, iy1 - 10)
                    ox2, oy2 = min(w_img, ix2 + 10), min(h_img, iy2 + 10)
                    outer_patch = im[oy1:oy2, ox1:ox2].astype(np.float32)
                    mask_in = np.zeros_like(outer_patch, dtype=bool)
                    mask_in[iy1 - oy1:iy2 - oy1, ix1 - ox1:ix2 - ox1] = True
                    ring = outer_patch[~mask_in]
                    delta = float(inner.mean() - (ring.mean() if ring.size > 0 else mean_g))
                else:
                    delta = 0.0
                b["delta"] = delta
                b["touch_edge"] = (b["x1"] <= 2.0 or b["y1"] <= 2.0 or b["x2"] >= w_img - 2.0 or b["y2"] >= h_img - 2.0)
                b["in_active_roi"] = (b["x1"] >= ROI_X1 - 2.0 and b["x2"] <= ROI_X2 + 2.0)

            rec = {
                "split_orig": sp, "path": str(ip), "name": ip.name, "stem": ip.stem,
                "sid": sid, "dom": dom, "cap": cap, "crop": crop, "boxes": boxes,
                "mean_g": mean_g, "std_g": std_g, "lap_var": lap_var,
                "roi_mean": roi_mean, "side_mean": side_mean, "side_max": side_max,
                "dhash": dh, "file_bytes": ip.stat().st_size,
            }
            recs.append(rec)
            all_records.append(rec)
        records_by_split[sp] = recs
        print(f"  Loaded {sp}: {len(recs)} images", flush=True)

    pool_recs = records_by_split["train"] + records_by_split["val"]
    n8a_train, n8a_val = build_exact_n8a_split(pool_recs)
    test_recs = records_by_split["test"]

    def summarize_split(recs, label):
        bri = sum(1 for r in recs if r["dom"] == "bright")
        drk = sum(1 for r in recs if r["dom"] == "dark")
        pos = sum(1 for r in recs if len(r["boxes"]) > 0)
        neg = len(recs) - pos
        sids = {r["sid"] for r in recs}
        caps = {(r["sid"], r["cap"]) for r in recs}
        cls_cnt = Counter(b["cid"] for r in recs for b in r["boxes"])
        cls_bri = Counter(b["cid"] for r in recs if r["dom"] == "bright" for b in r["boxes"])
        cls_drk = Counter(b["cid"] for r in recs if r["dom"] == "dark" for b in r["boxes"])
        return {
            "label": label, "n_imgs": len(recs), "bri": bri, "drk": drk,
            "pos": pos, "neg": neg, "n_sids": len(sids), "n_caps": len(caps),
            "n_boxes": sum(cls_cnt.values()),
            "cls_cnt": {CLS_NAMES[k]: cls_cnt[k] for k in range(5)},
            "cls_bri": {CLS_NAMES[k]: cls_bri[k] for k in range(5)},
            "cls_drk": {CLS_NAMES[k]: cls_drk[k] for k in range(5)},
        }

    splits_summary = {
        "orig_train": summarize_split(records_by_split["train"], "Original Train"),
        "orig_val": summarize_split(records_by_split["val"], "Original Val"),
        "orig_test": summarize_split(records_by_split["test"], "Original Test"),
        "true_train": summarize_split(n8a_train, "True-Train (GĐ2–GĐ5)"),
        "true_val": summarize_split(n8a_val, "True-Val (Unseen+Cap)"),
        "total_all": summarize_split(all_records, "All Combined"),
    }

    # Leakage checks
    orig_tr_sids = {r["sid"] for r in records_by_split["train"]}
    orig_va_sids = {r["sid"] for r in records_by_split["val"]}
    orig_te_sids = {r["sid"] for r in test_recs}
    orig_tr_caps = {(r["sid"], r["cap"]) for r in records_by_split["train"]}
    orig_va_caps = {(r["sid"], r["cap"]) for r in records_by_split["val"]}
    orig_te_caps = {(r["sid"], r["cap"]) for r in test_recs}

    tt_sids = {r["sid"] for r in n8a_train}
    tv_sids = {r["sid"] for r in n8a_val}
    tt_caps = {(r["sid"], r["cap"]) for r in n8a_train}
    tv_caps = {(r["sid"], r["cap"]) for r in n8a_val}

    # dHash nearest Hamming distance (out of 64 bits) for Orig Val->Train vs True-Val->Train vs Test->Pool
    def min_dhash_dists(query_recs, ref_recs):
        if not query_recs or not ref_recs:
            return []
        q_mat = np.stack([r["dhash"] for r in query_recs])
        r_mat = np.stack([r["dhash"] for r in ref_recs])
        # pairwise XOR via uint8 matmul or chunked sum
        dists = []
        for i in range(len(q_mat)):
            d = np.count_nonzero(r_mat != q_mat[i], axis=1)
            dists.append(int(d.min()))
        return dists

    dh_orig_val = min_dhash_dists(records_by_split["val"], records_by_split["train"])
    dh_true_val = min_dhash_dists(n8a_val, n8a_train)
    dh_test_pool = min_dhash_dists(test_recs, pool_recs)

    leakage_stats = {
        "orig_train_val_sid_overlap": len(orig_tr_sids & orig_va_sids),
        "orig_train_val_cap_overlap": len(orig_tr_caps & orig_va_caps),
        "orig_train_test_sid_overlap": len(orig_tr_sids & orig_te_sids),
        "orig_val_test_sid_overlap": len(orig_va_sids & orig_te_sids),
        "true_train_val_cap_overlap": len(tt_caps & tv_caps),
        "true_val_unseen_sids": len(tv_sids - tt_sids),
        "true_val_seen_sids_diff_cap": len(tv_sids & tt_sids),
        "test_sids_shared_with_pool_cap_isolated": len(orig_te_sids & (orig_tr_sids | orig_va_sids)),
        "test_cap_overlap_with_pool": len(orig_te_caps & (orig_tr_caps | orig_va_caps)),
        "dhash64_orig_val_median": float(np.median(dh_orig_val)),
        "dhash64_orig_val_le8_pct": round(100.0 * np.mean(np.array(dh_orig_val) <= 8), 2),
        "dhash64_true_val_median": float(np.median(dh_true_val)),
        "dhash64_true_val_le8_pct": round(100.0 * np.mean(np.array(dh_true_val) <= 8), 2),
        "dhash64_test_median": float(np.median(dh_test_pool)),
        "dhash64_test_le8_pct": round(100.0 * np.mean(np.array(dh_test_pool) <= 8), 2),
    }

    # Image stats Bright vs Dark
    img_stats = {}
    for dom in ("bright", "dark"):
        sub = [r for r in all_records if r["dom"] == dom]
        sub_pos = [r for r in sub if r["boxes"]]
        sub_neg = [r for r in sub if not r["boxes"]]
        img_stats[dom] = {
            "count": len(sub),
            "mean_g_med": round(float(np.median([r["mean_g"] for r in sub])), 2),
            "std_g_med": round(float(np.median([r["std_g"] for r in sub])), 2),
            "lap_med": round(float(np.median([r["lap_var"] for r in sub])), 2),
            "roi_mean_med": round(float(np.median([r["roi_mean"] for r in sub])), 2),
            "side_mean_med": round(float(np.median([r["side_mean"] for r in sub])), 2),
            "pos_mean_g_med": round(float(np.median([r["mean_g"] for r in sub_pos])), 2),
            "neg_mean_g_med": round(float(np.median([r["mean_g"] for r in sub_neg])), 2),
        }

    # BBox features per class across ALL 5,488 images
    all_boxes = [b for r in all_records for b in r["boxes"]]
    bbox_stats = {}
    for cid, cname in enumerate(CLS_NAMES):
        bs = [b for b in all_boxes if b["cid"] == cid]
        n_imgs_cls = sum(1 for r in all_records if any(b["cid"] == cid for b in r["boxes"]))
        ws = np.array([b["w"] for b in bs])
        hs = np.array([b["h"] for b in bs])
        apcts = np.array([b["area_pct"] for b in bs])
        ars = ws / np.maximum(hs, 1e-6)
        deltas = np.array([b["delta"] for b in bs])
        bbox_stats[cname] = {
            "n_boxes": len(bs),
            "n_imgs": n_imgs_cls,
            "med_w": round(float(np.median(ws)), 1),
            "med_h": round(float(np.median(hs)), 1),
            "area_pct_med": round(float(np.median(apcts)), 2),
            "area_pct_p10": round(float(np.percentile(apcts, 10)), 2),
            "area_pct_p90": round(float(np.percentile(apcts, 90)), 2),
            "ar_med": round(float(np.median(ars)), 2),
            "ar_p10": round(float(np.percentile(ars, 10)), 2),
            "ar_p90": round(float(np.percentile(ars, 90)), 2),
            "delta_med": round(float(np.median(deltas)), 1),
            "low_contrast_pct": round(100.0 * float(np.mean(np.abs(deltas) < 10.0)), 1),
            "touch_edge_pct": round(100.0 * float(np.mean([b["touch_edge"] for b in bs])), 1),
            "in_active_roi_pct": round(100.0 * float(np.mean([b["in_active_roi"] for b in bs])), 1),
        }

    # Scale comparison across input configs
    # Orig 448x448 -> Letterbox 640 (s=640/448=1.4286) -> Active-ROI 384x960 (s=2.0 on 192x480) -> N24/30 896x352 (s=896/480=1.8667) -> 1152x448 (s=1152/480=2.40)
    scale_configs = [
        ("Orig 448×448", 1.0, 448 * 448, 0.0),
        ("N3/N5.1 LB 640×640", 640.0 / 448.0, 640 * 640, round(100.0 * (1.0 - 192.0 / 448.0), 1)),
        ("Active-ROI 384×960", 2.0, 384 * 960, 6.7),  # top/bot 16px pad on 480 = 32/480 = 6.7%
        ("Deploy 896×352", 896.0 / 480.0, 896 * 352, 6.7),
        ("Deploy 1152×448", 1152.0 / 480.0, 1152 * 448, 6.7),
    ]
    scale_summary = []
    for sname, factor, tot_area, pad_pct in scale_configs:
        areas = np.array([(b["w"] * factor) * (b["h"] * factor) for b in all_boxes])
        min_sides = np.array([min(b["w"], b["h"]) * factor for b in all_boxes])
        scale_summary.append({
            "config": sname,
            "scale_factor": round(factor, 3),
            "pad_waste_pct": pad_pct,
            "small_pct": round(100.0 * float(np.mean(areas < 32**2)), 1),
            "medium_pct": round(100.0 * float(np.mean((areas >= 32**2) & (areas <= 96**2))), 1),
            "large_pct": round(100.0 * float(np.mean(areas > 96**2)), 1),
            "short_lt16_pct": round(100.0 * float(np.mean(min_sides < 16.0)), 1),
            "short_lt8_pct": round(100.0 * float(np.mean(min_sides < 8.0)), 1),
        })

    # Active-ROI global coverage
    roi_cov = round(100.0 * float(np.mean([b["in_active_roi"] for b in all_boxes])), 2)
    pair_stats = json.loads(PAIR_STATS_PATH.read_text(encoding="utf-8")) if PAIR_STATS_PATH.exists() else {}

    eda_json = {
        "dims_set": {f"{k[0]}x{k[1]}": v for k, v in dims_set.items()},
        "stray_classes_ignored": dict(stray_cls),
        "total_bboxes_valid": len(all_boxes),
        "all_boxes_in_active_roi_pct": roi_cov,
        "splits": splits_summary,
        "leakage": leakage_stats,
        "image_stats": img_stats,
        "bbox_stats": bbox_stats,
        "scale_summary": scale_summary,
        "pair_stats": pair_stats,
    }
    (OUT_DIR / "eda_stats_summary.json").write_text(json.dumps(eda_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved JSON stats:", OUT_DIR / "eda_stats_summary.json", flush=True)

    # ==========================================================================
    # PLOTTING 5 CRISP VISUALIZATION FIGURES FOR SECTIONS I & II
    # ==========================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.9})

    # FIG II.1: Visual Sample Pairs (Bright vs Dark across 5 classes + Negative)
    fig, axes = plt.subplots(2, 6, figsize=(15.5, 6.0), dpi=160)
    plt.subplots_adjust(wspace=0.06, hspace=0.12, top=0.84, bottom=0.04, left=0.04, right=0.99)
    fig.suptitle(
        "Cặp ảnh đồng bộ Bright-Field (trên) & Dark-Field (dưới) của 5 lớp khuyết tật + Mẫu sạch (Active-ROI x ∈ [128, 320])",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    pair_lookup = defaultdict(dict)
    for r in all_records:
        pair_lookup[(r["sid"], r["cap"], r["crop"])][r["dom"]] = r

    sample_cols = []
    used_sample_sids = set()
    for cid, cname in enumerate(CLS_NAMES):
        best_p = None
        for prefer_single in (True, False):
            for key, dpair in pair_lookup.items():
                if "bright" in dpair and "dark" in dpair and key[0] not in used_sample_sids:
                    rb, rd = dpair["bright"], dpair["dark"]
                    if prefer_single and not (any(b["cid"] == cid for b in rb["boxes"]) and len(rb["boxes"]) == 1 and any(b["cid"] == cid for b in rd["boxes"])):
                        continue
                    if any(b["cid"] == cid for b in rb["boxes"]) and any(b["cid"] == cid for b in rd["boxes"]):
                        best_p = (cname, rb, rd)
                        used_sample_sids.add(key[0])
                        break
            if best_p is not None:
                break
        if best_p is None:
            for key, dpair in pair_lookup.items():
                if "bright" in dpair and "dark" in dpair:
                    rb, rd = dpair["bright"], dpair["dark"]
                    if any(b["cid"] == cid for b in rb["boxes"] + rd["boxes"]):
                        best_p = (cname, rb, rd)
                        used_sample_sids.add(key[0])
                        break
        sample_cols.append(best_p)
    # 6th col: Negative clean pair
    for key, dpair in pair_lookup.items():
        if "bright" in dpair and "dark" in dpair and key[0] not in used_sample_sids:
            rb, rd = dpair["bright"], dpair["dark"]
            if not rb["boxes"] and not rd["boxes"]:
                sample_cols.append(("Clean (Negative)", rb, rd))
                break

    for c_i, (cname, rb, rd) in enumerate(sample_cols):
        for r_i, rec in enumerate((rb, rd)):
            ax = axes[r_i, c_i]
            im_rgb = cv2.cvtColor(cv2.imread(rec["path"]), cv2.COLOR_BGR2RGB)
            ax.imshow(im_rgb)
            ax.axvline(ROI_X1, color="#FDE047", linestyle="--", linewidth=0.9, alpha=0.8)
            ax.axvline(ROI_X2, color="#FDE047", linestyle="--", linewidth=0.9, alpha=0.8)
            for b in rec["boxes"]:
                col = CLS_COLORS[b["cid"]]
                ax.add_patch(patches.Rectangle((b["x1"], b["y1"]), b["w"], b["h"], linewidth=1.6, edgecolor=col, facecolor="none"))
                ax.text(max(2, b["x1"]), max(12, b["y1"] - 3), CLS_NAMES[b["cid"]][:4],
                        color="white", fontsize=7.0, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.1", facecolor=col, edgecolor="none", alpha=0.85))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"{cname}\n({rb['sid']})", fontsize=9.5, fontweight="bold", pad=5)
            if c_i == 0:
                ax.set_ylabel("Bright-Field" if r_i == 0 else "Dark-Field", fontsize=10, fontweight="bold")
    fig.savefig(str(OUT_DIR / "fig_ii_1_samples_grid.png"), dpi=160)
    plt.close(fig)

    # FIG II.2: Class BBox counts, Split Pos/Neg, and One-Sided Label Asymmetry
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    plt.subplots_adjust(wspace=0.28, top=0.84, bottom=0.16, left=0.05, right=0.98)
    fig.suptitle("Phân bố lớp Bounding Box theo Miền sáng/tối, Tỷ lệ Positive/Negative và Độ lệch nhãn 1 phía (One-Sided)", fontsize=12, fontweight="bold")

    x = np.arange(len(CLS_NAMES))
    w = 0.36
    tot_b = [splits_summary["total_all"]["cls_bri"][c] for c in CLS_NAMES]
    tot_d = [splits_summary["total_all"]["cls_drk"][c] for c in CLS_NAMES]
    axes[0].bar(x - w / 2, tot_b, w, label="Bright-Field", color="#F59E0B")
    axes[0].bar(x + w / 2, tot_d, w, label="Dark-Field", color="#1E3A8A")
    for i, (vb, vd) in enumerate(zip(tot_b, tot_d)):
        axes[0].text(i - w / 2, vb + 25, str(vb), ha="center", fontsize=7.5, fontweight="bold")
        axes[0].text(i + w / 2, vd + 25, str(vd), ha="center", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(CLS_NAMES, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Số Bounding Box")
    axes[0].set_title("A. Số lượng BBox theo lớp & miền (5.488 ảnh)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    sp_labels = ["Orig Train\n(4.304)", "Orig Val\n(480)", "True-Train\n(4.400)", "True-Val\n(384)", "TEST\n(704)"]
    sp_keys = ["orig_train", "orig_val", "true_train", "true_val", "orig_test"]
    pos_vals = [splits_summary[k]["pos"] for k in sp_keys]
    neg_vals = [splits_summary[k]["neg"] for k in sp_keys]
    xs = np.arange(len(sp_labels))
    axes[1].bar(xs, pos_vals, 0.55, label="Ảnh có lỗi (Pos)", color="#2563EB")
    axes[1].bar(xs, neg_vals, 0.55, bottom=pos_vals, label="Ảnh nền sạch (Neg)", color="#94A3B8")
    for i, (pv, nv) in enumerate(zip(pos_vals, neg_vals)):
        axes[1].text(i, pv / 2, f"{pv}\n({100*pv/(pv+nv):.0f}%)", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if nv > 220:
            axes[1].text(i, pv + nv / 2, f"{nv}", ha="center", va="center", color="#0F172A", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(sp_labels, fontsize=8.2)
    axes[1].set_ylabel("Số ảnh")
    axes[1].set_title("B. Tỷ lệ Ảnh có lỗi vs Ảnh sạch theo phép chia")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    if pair_stats:
        os_tr = pair_stats["TRAIN"]["one_sided_by_class"]
        os_te = pair_stats["TEST"]["one_sided_by_class"]
        tr_vals = [os_tr.get(c, 0) for c in CLS_NAMES]
        te_vals = [os_te.get(c, 0) for c in CLS_NAMES]
        axes[2].bar(x - w / 2, tr_vals, w, label="Train (912/2.200 cặp = 41,5%)", color="#DC2626")
        axes[2].bar(x + w / 2, te_vals, w, label="TEST (138/352 cặp = 39,2%)", color="#FB923C")
        for i, (v1, v2) in enumerate(zip(tr_vals, te_vals)):
            axes[2].text(i - w / 2, v1 + 8, str(v1), ha="center", fontsize=7.5, fontweight="bold")
            axes[2].text(i + w / 2, v2 + 8, str(v2), ha="center", fontsize=7.5, fontweight="bold")
        axes[2].set_xticks(x); axes[2].set_xticklabels(CLS_NAMES, rotation=20, ha="right", fontsize=8.5)
        axes[2].set_ylabel("Số cặp chỉ có nhãn 1 phía")
        axes[2].set_title("C. Bất đối xứng nhãn Bright ↔ Dark (One-Sided)")
        axes[2].legend(fontsize=7.8)
        axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    fig.savefig(str(OUT_DIR / "fig_ii_2_class_split_dist.png"), dpi=160)
    plt.close(fig)

    # FIG II.3: Image Intensity, Sharpness, & Active-ROI vs Side Background Energy
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=160)
    plt.subplots_adjust(wspace=0.25, top=0.84, bottom=0.15, left=0.05, right=0.98)
    fig.suptitle("Đặc trưng mức ảnh: Phân bố Mức xám, Độ sắc nét Laplacian và Mật độ tín hiệu trong Active-ROI [128, 320]", fontsize=12, fontweight="bold")

    b_recs = [r for r in all_records if r["dom"] == "bright"]
    d_recs = [r for r in all_records if r["dom"] == "dark"]
    axes[0].hist([r["mean_g"] for r in b_recs], bins=35, density=True, alpha=0.65, color="#F59E0B", label=f"Bright (med={img_stats['bright']['mean_g_med']})")
    axes[0].hist([r["mean_g"] for r in d_recs], bins=35, density=True, alpha=0.65, color="#1E3A8A", label=f"Dark (med={img_stats['dark']['mean_g_med']})")
    axes[0].set_xlabel("Mức xám trung bình (0–255)"); axes[0].set_ylabel("Mật độ")
    axes[0].set_title("A. Phân bố độ sáng toàn ảnh")
    axes[0].legend(fontsize=8); axes[0].grid(linestyle=":", alpha=0.5)

    axes[1].hist(np.clip([r["lap_var"] for r in b_recs], 0, 1500), bins=35, density=True, alpha=0.65, color="#F59E0B", label=f"Bright (med={img_stats['bright']['lap_med']})")
    axes[1].hist(np.clip([r["lap_var"] for r in d_recs], 0, 1500), bins=35, density=True, alpha=0.65, color="#1E3A8A", label=f"Dark (med={img_stats['dark']['lap_med']})")
    axes[1].set_xlabel("Phương sai Laplacian (clip 1.500)"); axes[1].set_ylabel("Mật độ")
    axes[1].set_title("B. Độ nét biên & nhiễu hạt phản xạ")
    axes[1].legend(fontsize=8); axes[1].grid(linestyle=":", alpha=0.5)

    # Mean horizontal brightness profile across X=0..448
    prof_b = np.mean([cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE).mean(axis=0) for r in b_recs[:300]], axis=0)
    prof_d = np.mean([cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE).mean(axis=0) for r in d_recs[:300]], axis=0)
    axes[2].plot(prof_b, color="#F59E0B", lw=2.0, label="Bright-Field")
    axes[2].plot(prof_d, color="#1E3A8A", lw=2.0, label="Dark-Field")
    axes[2].axvspan(0, ROI_X1, color="#94A3B8", alpha=0.22, label="Nền thừa hai bên (57,1%)")
    axes[2].axvspan(ROI_X2, ORIG_W, color="#94A3B8", alpha=0.22)
    axes[2].axvline(ROI_X1, color="#DC2626", ls="--", lw=1.2)
    axes[2].axvline(ROI_X2, color="#DC2626", ls="--", lw=1.2)
    axes[2].set_xlabel("Tọa độ ngang X (0–448 px)"); axes[2].set_ylabel("Cường độ xám TB theo cột")
    axes[2].set_title("C. Hồ sơ cường độ ngang — Cô lập Active-ROI [128, 320]")
    axes[2].legend(fontsize=7.5); axes[2].grid(linestyle=":", alpha=0.5)

    fig.savefig(str(OUT_DIR / "fig_ii_3_image_stats_bright_dark.png"), dpi=160)
    plt.close(fig)

    # FIG II.4: BBox Geometry (log W vs log H, Spatial Center Heatmap, Contrast Delta)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=160)
    plt.subplots_adjust(wspace=0.26, top=0.84, bottom=0.15, left=0.05, right=0.98)
    fig.suptitle(f"Đặc trưng Bounding Box ở pixel gốc (448×448 px): Kích thước, Vị trí trong Active-ROI ({roi_cov:.2f}%) & Độ tương phản", fontsize=11.5, fontweight="bold")

    for cid, cname in enumerate(CLS_NAMES):
        bs = [b for b in all_boxes if b["cid"] == cid]
        axes[0].scatter([b["w"] for b in bs], [b["h"] for b in bs], s=8, alpha=0.45, color=CLS_COLORS[cid], label=cname)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Rộng W (px, log)"); axes[0].set_ylabel("Cao H (px, log)")
    axes[0].set_title("A. Phân tán Rộng × Cao (5 lớp)")
    axes[0].legend(fontsize=7.5, markerscale=1.8); axes[0].grid(True, which="both", ls=":", alpha=0.4)

    for cid, cname in enumerate(CLS_NAMES):
        bs = [b for b in all_boxes if b["cid"] == cid]
        axes[1].scatter([b["xc_n"] * ORIG_W for b in bs], [b["yc_n"] * ORIG_H for b in bs], s=6, alpha=0.35, color=CLS_COLORS[cid], label=cname)
    axes[1].axvline(ROI_X1, color="#DC2626", ls="--", lw=1.4, label="Biên Active-ROI [128, 320]")
    axes[1].axvline(ROI_X2, color="#DC2626", ls="--", lw=1.4)
    axes[1].set_xlim(0, ORIG_W); axes[1].set_ylim(ORIG_H, 0)
    axes[1].set_xlabel("Tâm X (0–448 px)"); axes[1].set_ylabel("Tâm Y (0–448 px)")
    axes[1].set_title(f"B. Vị trí tâm BBox ({roi_cov:.1f}% gọn trong ROI)")
    axes[1].legend(fontsize=7.2, loc="upper right"); axes[1].grid(ls=":", alpha=0.4)

    delta_data = [[b["delta"] for b in all_boxes if b["cid"] == cid] for cid in range(5)]
    bp = axes[2].boxplot(delta_data, tick_labels=CLS_NAMES, patch_artist=True, showfliers=False)
    for patch, cid in zip(bp["boxes"], range(5)):
        patch.set_facecolor(CLS_COLORS[cid]); patch.set_alpha(0.65)
    axes[2].axhline(0, color="#0F172A", lw=1.0, ls="--")
    axes[2].axhspan(-10, 10, color="#94A3B8", alpha=0.2, label="|Δ| < 10 (tương phản thấp)")
    axes[2].set_xticklabels(CLS_NAMES, rotation=20, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Δ cường độ xám (Box − Nền)")
    axes[2].set_title("C. Chênh lệch cường độ vùng lỗi vs nền")
    axes[2].legend(fontsize=7.5); axes[2].grid(axis="y", ls=":", alpha=0.4)

    fig.savefig(str(OUT_DIR / "fig_ii_4_bbox_geometry_contrast.png"), dpi=160)
    plt.close(fig)

    # FIG II.5: Scale Progression (Orig 448 vs LB 640 vs Active-ROI 384x960 vs 1152) + Split Leakage Check
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=160)
    plt.subplots_adjust(wspace=0.28, top=0.84, bottom=0.17, left=0.05, right=0.98)
    fig.suptitle("Thang kích thước theo cấu hình đầu vào (Letterbox vs Active-ROI) & Kiểm toán rò rỉ dữ liệu theo SID / dHash", fontsize=11.5, fontweight="bold")

    cfgs = [s["config"] for s in scale_summary]
    xc = np.arange(len(cfgs))
    sm = [s["small_pct"] for s in scale_summary]
    md = [s["medium_pct"] for s in scale_summary]
    lg = [s["large_pct"] for s in scale_summary]
    axes[0].bar(xc, sm, 0.55, label="Small (<32² px²)", color="#EF4444")
    axes[0].bar(xc, md, 0.55, bottom=sm, label="Medium (32²–96²)", color="#3B82F6")
    axes[0].bar(xc, lg, 0.55, bottom=np.array(sm) + np.array(md), label="Large (>96²)", color="#10B981")
    for i, (s_v, m_v, l_v) in enumerate(zip(sm, md, lg)):
        if s_v >= 3.0:
            axes[0].text(i, s_v / 2, f"{s_v:.0f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if m_v >= 5.0:
            axes[0].text(i, s_v + m_v / 2, f"{m_v:.0f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if l_v >= 8.0:
            axes[0].text(i, s_v + m_v + l_v / 2, f"{l_v:.0f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(cfgs, rotation=18, ha="right", fontsize=7.8)
    axes[0].set_ylabel("Tỷ lệ BBox (%)"); axes[0].set_title("A. Phân bố kích thước COCO theo đầu vào")
    axes[0].legend(fontsize=7.3); axes[0].grid(axis="y", ls=":", alpha=0.4)

    # Panel B: Short-side < 16px vs Wasted Padding %
    w_bar = 0.36
    axes[1].bar(xc - w_bar / 2, [s["short_lt16_pct"] for s in scale_summary], w_bar, label="Cạnh ngắn < 16 px (%)", color="#F97316")
    axes[1].bar(xc + w_bar / 2, [s["pad_waste_pct"] for s in scale_summary], w_bar, label="Nền đen / Padding lãng phí (%)", color="#64748B")
    for i, s in enumerate(scale_summary):
        axes[1].text(i - w_bar / 2, s["short_lt16_pct"] + 1.2, f"{s['short_lt16_pct']:.1f}%", ha="center", fontsize=7.0, fontweight="bold")
        axes[1].text(i + w_bar / 2, s["pad_waste_pct"] + 1.2, f"{s['pad_waste_pct']:.1f}%", ha="center", fontsize=7.0, fontweight="bold")
    axes[1].set_xticks(xc); axes[1].set_xticklabels(cfgs, rotation=18, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Tỷ lệ (%)"); axes[1].set_title("B. BBox nhỏ (<16 px) vs Nền lãng phí (%)")
    axes[1].legend(fontsize=7.5); axes[1].grid(axis="y", ls=":", alpha=0.4)

    # Panel C: dHash-64 distance distribution (Orig Val->Train vs True-Val->Train vs Test->Pool)
    axes[2].hist(dh_orig_val, bins=25, density=True, alpha=0.60, color="#DC2626",
                 label=f"Val gốc → Train (med={leakage_stats['dhash64_orig_val_median']:.0f} bit, trùng SID={leakage_stats['orig_train_val_sid_overlap']})")
    axes[2].hist(dh_true_val, bins=25, density=True, alpha=0.60, color="#2563EB",
                 label=f"True-Val → Train (med={leakage_stats['dhash64_true_val_median']:.0f} bit, trùng cap=0)")
    axes[2].hist(dh_test_pool, bins=25, density=True, alpha=0.50, color="#16A34A",
                 label=f"TEST → Pool (med={leakage_stats['dhash64_test_median']:.0f} bit, trùng cap=0)")
    axes[2].axvline(8, color="#0F172A", ls="--", lw=1.0, label="Ngưỡng 8/64 bit gần trùng")
    axes[2].set_xlabel("Khoảng cách dHash-64 trên Active-ROI (nhỏ = giống)")
    axes[2].set_ylabel("Mật độ")
    axes[2].set_title("C. Kiểm chứng rò rỉ bề mặt ROI (dHash-64)")
    axes[2].legend(fontsize=7.0); axes[2].grid(ls=":", alpha=0.4)

    fig.savefig(str(OUT_DIR / "fig_ii_5_scale_leakage_audit.png"), dpi=160)
    plt.close(fig)
    print("Saved all 4 EDA summary charts in:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
