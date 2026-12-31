import re
import random
from pathlib import Path
from collections import defaultdict, Counter

DATA_ROOT = Path(r"D:\NEW_EXPER\drill_yolo_score_side")

def parse_ids(fname: str):
    stem = Path(fname).stem
    m = re.match(r"^(S\d+)_.*_(bright|dark)_(\d+)_crop_(\d+)", stem)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    return stem.split("_")[0], ("dark" if "_dark_" in stem.lower() else "bright"), "0", "0"

pool_items = []
for sp in ["train", "val"]:
    img_d = DATA_ROOT / "images" / sp
    lbl_d = DATA_ROOT / "labels" / sp
    for p in sorted(list(img_d.glob("*.jpg")) + list(img_d.glob("*.png"))):
        pool_items.append((sp, p, lbl_d / f"{p.stem}.txt"))

by_sid_cap = defaultdict(list)
group_cls = defaultdict(Counter)
total_cls = Counter()
for sp, img_p, lbl_p in pool_items:
    sid, dom, cap, crop = parse_ids(img_p.name)
    by_sid_cap[(sid, cap)].append((sp, img_p, lbl_p))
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

train_items, val_items = [], []
for k, items in by_sid_cap.items():
    if k in best_val_keys:
        val_items.extend(items)
    else:
        train_items.extend(items)

from_sp_val = Counter(sp for sp, _, _ in val_items)
from_sp_tr = Counter(sp for sp, _, _ in train_items)
print(f"Reconstructed N8a/N10 split:")
print(f"  train_items: {len(train_items)} (from orig train={from_sp_tr['train']}, from orig val={from_sp_tr['val']})")
print(f"  val_items  : {len(val_items)} (from orig train={from_sp_val['train']}, from orig val={from_sp_val['val']})")
