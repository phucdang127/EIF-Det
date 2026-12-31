import glob
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def find_data_root() -> Path:
    base_dir = Path(__file__).resolve().parent.parent.parent
    cands = [
        base_dir / "drill_yolo_score_side",
        Path("D:/NEW_EXPER/drill_yolo_score_side"),
        Path("/kaggle/input/datasets/hoangtuyen205/drill-yolo-score"),
        Path("/kaggle/input/drill-yolo-score"),
    ]
    for c in cands:
        if c.is_dir():
            return c

    # Fallback tìm kiếm glob
    glob_cands = glob.glob("/kaggle/input/**/drill-yolo-score*", recursive=True)
    if glob_cands:
        return Path(glob_cands[0])

    raise FileNotFoundError(
        "Không tìm thấy dataset drill-yolo-score tại D:/NEW_EXPER/drill_yolo_score_side "
        "hoặc trong /kaggle/input. Hãy kiểm tra lại biến DATA_ROOT."
    )


def parse_pair_key(fname: str):
    # Ví dụ: S111_Image__2025-09-22__14-52-58_bright_2_crop_1_jpg.rf.xxx.jpg
    m = re.match(r"^([^_]+)_Image__.*?_(bright|dark)_(\d+)_crop_(\d+)", fname)
    if m:
        drill_id, light, session_id, crop_idx = m.groups()
        return (drill_id, session_id, crop_idx), light
    m2 = re.match(r"^([^_]+)_.*?_(bright|dark).*?_crop_(\d+)", fname)
    if m2:
        drill_id, light, crop_idx = m2.groups()
        return (drill_id, "0", crop_idx), light
    return None, None


def grad_edge_map(img_bgr: np.ndarray, is_dark: bool) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Chuẩn hóa về [0, 1] và giảm nhiễu nền yếu
    m_max = np.percentile(mag, 99.5)
    if m_max > 1e-6:
        mag = np.clip(mag / m_max, 0.0, 1.0)
    return mag.astype(np.float32)


def read_yolo_boxes(lbl_path: Path):
    if not lbl_path.exists():
        return []
    boxes = []
    try:
        content = lbl_path.read_text(encoding="utf-8").strip()
    except Exception:
        return []
    if not content:
        return []
    for line in content.splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            c = int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append((c, xc, yc, w, h))
    return boxes


def recommend_window(p95_px: float, p99_px: float, stride: int, imgsz: int = 640, native_sz: int = 448) -> tuple:
    scale = imgsz / float(native_sz)
    r95_cells = int(np.ceil((p95_px * scale) / stride))
    r99_cells = int(np.ceil((p99_px * scale) / stride))
    # window_size = 2 * radius + 1 (luôn là số lẻ)
    w95 = 2 * max(1, r95_cells) + 1
    w99 = 2 * max(1, r99_cells) + 1
    return w95, w99


def main():
    data_root = find_data_root()
    print(f"[INPUT] DATA_ROOT: {data_root.resolve()}")

    if Path("/kaggle/working").exists():
        out_dir = Path("/kaggle/working")
    else:
        out_dir = Path(__file__).resolve().parent.parent / "eval_outputs" / "offset_analysis_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[OUTPUT] Thư mục lưu kết quả: {out_dir.resolve()}")

    splits = ["train", "val", "test"]
    pairs = defaultdict(dict)
    for sp in splits:
        img_dir = data_root / "images" / sp
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*.jpg")):
            key, light = parse_pair_key(img_p.name)
            if key is not None:
                pairs[(sp, *key)][light] = img_p

    matched = [(k, v["bright"], v["dark"]) for k, v in pairs.items() if "bright" in v and "dark" in v]
    print(f"Tổng số cặp BF-DF khớp 1-1: {len(matched)}")
    if not matched:
        print("⚠️ Không tìm thấy cặp ảnh BF-DF nào khớp.")
        return

    # Tạo Hanning window theo kích thước ảnh đầu tiên
    sample_img = cv2.imread(str(matched[0][1]))
    if sample_img is None:
        raise ValueError(f"Không thể đọc ảnh mẫu: {matched[0][1]}")
    h_img, w_img = sample_img.shape[:2]
    hann = cv2.createHanningWindow((w_img, h_img), cv2.CV_32F)
    print(f"Kích thước ảnh gốc: {w_img}x{h_img}")

    edge_shifts = []      # (dx, dy, dist, resp, sp, key, b_path, d_path)
    gt_box_shifts = []    # (dx, dy, dist) cho các cặp cùng 1 box cùng class

    print(f"\nBắt đầu tính toán độ lệch vi mô PhaseCorrelate trên {len(matched)} cặp ảnh...")
    for idx, ((sp, drill_id, sess_id, crop_idx), b_path, d_path) in enumerate(matched, 1):
        if idx % 500 == 0 or idx == len(matched):
            print(f"  -> Đã xử lý {idx}/{len(matched)} cặp...")

        img_b = cv2.imread(str(b_path))
        img_d = cv2.imread(str(d_path))
        if img_b is None or img_d is None:
            continue
        if img_b.shape[:2] != (h_img, w_img):
            img_b = cv2.resize(img_b, (w_img, h_img))
        if img_d.shape[:2] != (h_img, w_img):
            img_d = cv2.resize(img_d, (w_img, h_img))

        eb = grad_edge_map(img_b, is_dark=False)
        ed = grad_edge_map(img_d, is_dark=True)
        (dx, dy), resp = cv2.phaseCorrelate(eb, ed, window=hann)
        dist = float(np.hypot(dx, dy))
        edge_shifts.append((dx, dy, dist, resp, sp, f"{drill_id}_{sess_id}_c{crop_idx}", b_path, d_path))

        # Kiểm tra chéo qua GT box (sửa đường dẫn tương thích tuyệt đối cả Windows và Linux)
        lbl_b = data_root / "labels" / b_path.parent.name / f"{b_path.stem}.txt"
        lbl_d = data_root / "labels" / d_path.parent.name / f"{d_path.stem}.txt"
        bb = read_yolo_boxes(lbl_b)
        bd = read_yolo_boxes(lbl_d)
        if len(bb) == 1 and len(bd) == 1 and bb[0][0] == bd[0][0]:
            gx = (bb[0][1] - bd[0][1]) * w_img
            gy = (bb[0][2] - bd[0][2]) * h_img
            gt_box_shifts.append((abs(gx), abs(gy), float(np.hypot(gx, gy))))

    # Lọc các cặp phaseCorrelate đủ tin cậy (response >= 0.12)
    valid = [x for x in edge_shifts if x[3] >= 0.12]
    print(f"\nSố cặp PhaseCorrelate tin cậy (resp >= 0.12): {len(valid)}/{len(edge_shifts)}")

    if not valid:
        print("⚠️ Không có cặp nào đạt ngưỡng tin cậy.")
        return

    arr_dx = np.array([abs(x[0]) for x in valid])
    arr_dy = np.array([abs(x[1]) for x in valid])
    arr_dist = np.array([x[2] for x in valid])

    print("\n=== ĐỘ LỆCH PIXEL EDGE-BASED (ảnh gốc 448px) ===")
    for name, arr in [("|dx| (ngang/xoay)", arr_dx), ("|dy| (dọc trục)", arr_dy), ("Euclidean dist", arr_dist)]:
        print(
            f"{name:18s}: median={np.percentile(arr, 50):5.2f}px | "
            f"p75={np.percentile(arr, 75):5.2f}px | "
            f"p90={np.percentile(arr, 90):5.2f}px | "
            f"p95={np.percentile(arr, 95):5.2f}px | "
            f"p99={np.percentile(arr, 99):5.2f}px | "
            f"max={np.max(arr):5.2f}px"
        )

    if gt_box_shifts:
        g_dx = np.array([x[0] for x in gt_box_shifts])
        g_dy = np.array([x[1] for x in gt_box_shifts])
        g_dist = np.array([x[2] for x in gt_box_shifts])
        print(f"\n=== ĐỐI CHIẾU TÂM GT BOX ({len(gt_box_shifts)} cặp 1-box cùng class) ===")
        for name, arr in [("|dx| GT", g_dx), ("|dy| GT", g_dy), ("Dist GT", g_dist)]:
            print(
                f"{name:18s}: median={np.percentile(arr, 50):5.2f}px | "
                f"p90={np.percentile(arr, 90):5.2f}px | "
                f"p95={np.percentile(arr, 95):5.2f}px | "
                f"p99={np.percentile(arr, 99):5.2f}px | "
                f"max={np.max(arr):5.2f}px"
            )

    p95_x, p99_x = float(np.percentile(arr_dx, 95)), float(np.percentile(arr_dx, 99))
    p95_y, p99_y = float(np.percentile(arr_dy, 95)), float(np.percentile(arr_dy, 99))
    p95_r, p99_r = float(np.percentile(arr_dist, 95)), float(np.percentile(arr_dist, 99))

    print("\n=== GỢI Ý WINDOW_SIZE CHO CROSS-ATTENTION / DCIF (tại imgsz=640) ===")
    for lvl, stride in [("P2", 4), ("P3", 8), ("P4", 16), ("P5", 32)]:
        wx95, wx99 = recommend_window(p95_x, p99_x, stride, imgsz=640, native_sz=w_img)
        wy95, wy99 = recommend_window(p95_y, p99_y, stride, imgsz=640, native_sz=h_img)
        wr95, wr99 = recommend_window(p95_r, p99_r, stride, imgsz=640, native_sz=w_img)
        print(
            f"  {lvl} (stride {stride:2d}): "
            f"p95 -> ({wy95}x{wx95}) hoặc vuông {wr95}x{wr95} | "
            f"p99 -> ({wy99}x{wx99}) hoặc vuông {wr99}x{wr99}"
        )

    # Lưu ảnh trực quan Top-5 cặp lệch lớn nhất để kiểm tra bằng mắt
    top5 = sorted(valid, key=lambda x: -x[2])[:5]
    rows_vis = []
    for dx, dy, dist, resp, sp, tag, bp, dp in top5:
        ib = cv2.imread(str(bp))
        id_ = cv2.imread(str(dp))
        if ib is None or id_ is None:
            continue
        # Overlay biên Bright (xanh lá) lên Dark (đỏ) để thấy rõ độ lệch
        eb = (grad_edge_map(ib, False) * 255).astype(np.uint8)
        ed = (grad_edge_map(id_, True) * 255).astype(np.uint8)
        overlay = np.zeros_like(ib)
        overlay[:, :, 1] = eb
        overlay[:, :, 2] = ed
        panel = np.hstack([ib, id_, overlay])
        cv2.putText(
            panel,
            f"{sp}:{tag} dx={dx:+.1f} dy={dy:+.1f} dist={dist:.1f}px (r={resp:.2f})",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        rows_vis.append(panel)

    if rows_vis:
        out_img = str(out_dir / "bf_df_offset_top5.jpg")
        cv2.imwrite(out_img, np.vstack(rows_vis))
        print(f"\nĐã lưu ảnh đối chiếu Top-5 cặp lệch lớn nhất tại:\n  -> {out_img}")


if __name__ == "__main__":
    main()
