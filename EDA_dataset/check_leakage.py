from pathlib import Path
import re
from collections import Counter

root = Path(r"D:\NEW_EXPER\drill_yolo_score_side")
split_sids = {}
for split in ["train", "val", "valid", "test"]:
    d1 = root / "images" / split
    d2 = root / split / "images"
    d = d1 if d1.exists() else (d2 if d2.exists() else None)
    if d is None:
        continue
    imgs = list(d.glob("*.jpg")) + list(d.glob("*.png"))
    sids = Counter()
    doms = Counter()
    for p in imgs:
        m = re.match(r"^(S\d+)_.*_(bright|dark)_", p.name, re.I)
        if m:
            sids[m.group(1)] += 1
            doms[m.group(2).lower()] += 1
        else:
            doms["dark" if "_dark_" in p.name.lower() else "bright"] += 1
    split_sids[split] = set(sids.keys())
    print(f"{split:6s}: {len(imgs):4d} imgs | unique S-IDs: {len(sids):3d} | bright={doms['bright']}, dark={doms['dark']}")

for a in split_sids:
    for b in split_sids:
        if a < b:
            ov = split_sids[a] & split_sids[b]
            print(f"Overlap S-IDs ({a} & {b}): {len(ov)}")

print("\n--- EVAL SCRIPTS ---")
for p in sorted(Path(r"D:\NEW_EXPER\new_exper").glob("eval_*.py")):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    has_val = ('"val"' in txt) or ("'val'" in txt) or ("images/val" in txt) or ("images/valid" in txt)
    has_test = ('"test"' in txt) or ("'test'" in txt) or ("images/test" in txt)
    print(f"{p.name:30s} | uses_val={str(has_val):5s} | uses_test={str(has_test):5s}")
