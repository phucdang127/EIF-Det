from pathlib import Path
import re
from collections import defaultdict

root = Path(r"D:\NEW_EXPER\drill_yolo_score_side")
split_files = {}
for split in ["train", "val", "test"]:
    d = root / "images" / split
    imgs = sorted(list(d.glob("*.jpg")) + list(d.glob("*.png")))
    by_sid = defaultdict(list)
    for p in imgs:
        m = re.match(r"^(S\d+)_", p.name, re.I)
        if m:
            by_sid[m.group(1)].append(p.name)
    split_files[split] = by_sid

ov_tt = sorted(set(split_files["train"].keys()) & set(split_files["test"].keys()))
print(f"Train-Test overlapping S-IDs ({len(ov_tt)}): {ov_tt}")
for sid in ov_tt[:3]:
    print(f"  {sid}: train={len(split_files['train'][sid])} imgs (ex: {split_files['train'][sid][0]}), test={len(split_files['test'][sid])} imgs (ex: {split_files['test'][sid][0]})")

print("\n--- ACTUAL SPLIT EVALUATED IN eval_*.py ---")
for p in sorted(Path(r"D:\NEW_EXPER\new_exper").glob("eval_*.py")):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    splits_called = re.findall(r'resolve_split_dirs\([^,]+,\s*["\']([^"\']+)["\']\)', txt)
    val_splits = re.findall(r'split\s*=\s*["\']([^"\']+)["\']', txt)
    print(f"{p.name:30s} | resolve_split_dirs={splits_called} | m.val split={val_splits}")
