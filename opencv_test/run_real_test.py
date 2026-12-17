"""Bộ công cụ kiểm thử tự động thuật toán OpenCV trên Video thực tế.

Chức năng:
1. Đọc video quay thực tế (từ điện thoại hoặc camera robot).
2. Áp dụng cấu hình `Params` (từ file json được lưu bởi `tune_gui.py`).
3. Xuất video kết quả có visual HUD chi tiết.
4. Tự động tính toán & sinh báo cáo đánh giá chất lượng bám vạch:
   - Tỷ lệ bám vạch thành công (Tracking Success Rate %)
   - Số khung hình bị mất dấu (Lost Frames count & segments)
   - Độ ổn định sai số (Mean Absolute Error & Độ lệch chuẩn)
   - Tốc độ xử lý FPS trung bình
   - Xuất file báo cáo Markdown và file CSV.

Cách sử dụng:
    python opencv_test/run_real_test.py --input data/my_real_video.mp4 --config config_real.json
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Thêm thư mục gốc vào sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import Params
from detector import LineDetector
from debug import draw_overlay, stack_views


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy kiểm thử video thực tế với OpenCV Line Follower.")
    parser.add_argument("--input", "-i", type=str, default="data/sample_track.mp4",
                        help="Đường dẫn file video thực tế cần test (mặc định: data/sample_track.mp4)")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Đường dẫn file JSON cấu hình đã tune (ví dụ: config_real.json)")
    parser.add_argument("--out-dir", "-o", type=str, default="out/real_test",
                        help="Thư mục xuất kết quả video và báo cáo (mặc định: out/real_test)")
    parser.add_argument("--stack-debug", action="store_true",
                        help="Xuất video dạng lưới 4 góc nhìn (Grid Debug View: Full, ROI, Gray, Mask)")
    parser.add_argument("--display", "-d", action="store_true",
                        help="Hiển thị cửa sổ trực tiếp trong lúc chạy (nhấn 'q' để dừng)")
    parser.add_argument("--max-frames", "-n", type=int, default=None,
                        help="Số frame tối đa cần chạy test (để test nhanh)")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Nạp cấu hình
    if args.config and os.path.exists(args.config):
        params = Params.load_json(args.config)
        print(f"[INFO] Nạp cấu hình thành công từ: {args.config}")
    else:
        params = Params()
        print("[INFO] Sử dụng cấu hình mặc định (Params default).")

    # 2. Kiểm tra file video
    if not os.path.exists(args.input):
        print(f"\n❌ [LỖI] Không tìm thấy file video: '{args.input}'", file=sys.stderr)
        print("👉 Hãy chép video thực tế của bạn vào thư mục 'data/' rồi chạy lại.", file=sys.stderr)
        print("👉 Ví dụ: python opencv_test/run_real_test.py --input data/video_cua_ban.mp4\n", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"❌ [LỖI] Không thể mở video: {args.input}", file=sys.stderr)
        sys.exit(1)

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Chuẩn bị thư mục xuất
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_name = Path(args.input).stem

    out_video_path = out_dir / f"{video_name}_annotated.mp4"
    out_csv_path = out_dir / f"{video_name}_metrics.csv"
    out_report_path = out_dir / f"{video_name}_report.md"

    # Chuẩn bị VideoWriter (Khởi tạo lười theo kích thước thực tế của frame)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None

    detector = LineDetector(params)

    records = []
    lost_segments = []
    current_lost_start = None

    print("\n" + "=" * 65)
    print(f"  BẮT ĐẦU KIỂM THỬ THỰC TẾ: {Path(args.input).name}")
    print(f"  Độ phân giải: {video_w}x{video_h} | FPS gốc: {video_fps:.1f} | Tổng frames: {total_video_frames}")
    print(f"  Phương pháp phân đoạn: {params.segment_method.upper()}")
    print("=" * 65)

    frame_idx = 0
    start_total_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if args.max_frames and frame_idx > args.max_frames:
            break

        # Chạy pipeline phát hiện
        res = detector.process(frame)

        # Ghi nhận trạng thái lost line
        if not res.detected:
            if current_lost_start is None:
                current_lost_start = frame_idx
        else:
            if current_lost_start is not None:
                lost_segments.append((current_lost_start, frame_idx - 1))
                current_lost_start = None

        # Lưu dữ liệu metrics
        records.append({
            "frame": frame_idx,
            "detected": 1 if res.detected else 0,
            "cx": res.cx if res.cx is not None else "",
            "cy": res.cy if res.cy is not None else "",
            "error": res.error if res.error is not None else "",
            "fps": round(res.fps, 1),
        })

        # Vẽ visual overlay
        overlay = draw_overlay(frame, res, params)
        if args.stack_debug:
            final_frame = stack_views(res, overlay, layout="2x2")
        else:
            final_frame = overlay

        if writer is None:
            fh, fw = final_frame.shape[:2]
            writer = cv2.VideoWriter(str(out_video_path), fourcc, video_fps, (fw, fh))

        writer.write(final_frame)

        if args.display:
            cv2.imshow("Real Video Testing", final_frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                print("\n[INFO] Người dùng bấm dừng test giữa chừng.")
                break

        # Progress log mỗi 50 frames
        if frame_idx % 50 == 0 or frame_idx == total_video_frames:
            pct = (frame_idx / total_video_frames) * 100 if total_video_frames > 0 else 0
            print(f"  -> Đang xử lý: frame {frame_idx}/{total_video_frames} ({pct:.1f}%) | FPS pipeline: {res.fps:.1f}")

    if current_lost_start is not None:
        lost_segments.append((current_lost_start, frame_idx))

    cap.release()
    writer.release()
    if args.display:
        cv2.destroyAllWindows()

    total_proc_time = time.perf_counter() - start_total_time

    # 3. Ghi file CSV
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame", "detected", "cx", "cy", "error", "fps"]
        cw = csv.DictWriter(f, fieldnames=fieldnames)
        cw.writeheader()
        cw.writerows(records)

    # 4. Thống kê số liệu đánh giá
    total_processed = len(records)
    detected_count = sum(r["detected"] for r in records)
    lost_count = total_processed - detected_count
    tracking_rate = (detected_count / total_processed * 100.0) if total_processed > 0 else 0.0

    errors = [float(r["error"]) for r in records if r["error"] != ""]
    if errors:
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        std_error = float(np.std(errors))
        max_error = float(np.max(np.abs(errors)))
    else:
        mae, rmse, std_error, max_error = 0.0, 0.0, 0.0, 0.0

    fps_list = [r["fps"] for r in records if r["fps"] > 0]
    avg_fps = float(np.mean(fps_list)) if fps_list else 0.0

    # 5. Viết báo cáo Markdown chi tiết
    report_md = f"""# Báo Cáo Kiểm Thử Video Thực Tế (OpenCV Line Follower)

* **Tệp video kiểm thử:** `{args.input}`
* **Thời gian thực thi:** {time.strftime('%Y-%m-%d %H:%M:%S')}
* **Tổng số frame đã xử lý:** {total_processed} khung hình
* **Tốc độ xử lý trung bình:** **{avg_fps:.1f} FPS** (Tổng thời gian: {total_proc_time:.2f}s)

---

## 1. Kết Quả Bám Vạch (Tracking Performance)

| Chỉ số đánh giá | Giá trị thực tế | Nhận xét chất lượng |
| :--- | :--- | :--- |
| **Tỷ lệ bám vạch thành công** | **{tracking_rate:.1f}%** ({detected_count}/{total_processed} frames) | {'Xuất sắc (Đạt chuẩn)' if tracking_rate >= 90 else 'Cần tinh chỉnh thêm (Dưới 90%)'} |
| **Số frame bị mất vạch (Lost)** | **{lost_count} frames** ({100 - tracking_rate:.1f}%) | {f'{len(lost_segments)} đoạn mất vạch' if lost_count > 0 else 'Hoàn hảo, không mất frame nào'} |
| **Sai số góc lái trung bình (MAE)** | **{mae:.2f} px** | Khoảng cách lệch trung bình so với tâm camera |
| **Độ lệch chuẩn sai số (Std Dev)** | **{std_error:.2f} px** | Độ mượt mà (càng nhỏ lái càng êm) |
| **Sai số lệch lớn nhất (Max Error)** | **{max_error:.2f} px** | Khúc cua gấp nhất hoặc lúc xe bị văng xa nhất |

---

## 2. Chi Tiết Các Đoạn Bị Mất Vạch (Nếu có)

{f"Phát hiện **{len(lost_segments)} đoạn** bị mất dấu vạch kẻ đường:" if lost_segments else "✅ Không có đoạn nào bị mất vạch kẻ đường!"}
"""

    if lost_segments:
        report_md += "\n| Đoạn | Khung hình bắt đầu | Khung hình kết thúc | Số frame mất | Khuyến nghị khắc phục |\n"
        report_md += "| :--- | :--- | :--- | :--- | :--- |\n"
        for i, (st, en) in enumerate(lost_segments, 1):
            dur = en - st + 1
            report_md += f"| {i} | Frame {st} | Frame {en} | {dur} frames | Kiểm tra lại bóng đổ hoặc góc cua gắt tại frame này |\n"

    report_md += f"""
---

## 3. Cấu Hình Tham Số Đã Sử Dụng

```json
{json.dumps(params.to_dict(), indent=4)}
```

---

## 4. Tệp Kết Quả Đã Xuất
* **Video kết quả có HUD:** [`{out_video_path.name}`]({out_video_path.name})
* **File nhật ký toạ độ & sai số:** [`{out_csv_path.name}`]({out_csv_path.name})
"""

    with open(out_report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n" + "=" * 65)
    print("                KẾT QUẢ KIỂM THỬ THỰC TẾ")
    print("=" * 65)
    print(f"  * Tỷ lệ bám vạch thành công : {tracking_rate:.1f}% ({detected_count}/{total_processed} frames)")
    print(f"  * Số frame bị mất line      : {lost_count} frames")
    print(f"  * Sai số trung bình (MAE)   : {mae:.2f} px")
    print(f"  * Tốc độ xử lý (FPS)        : {avg_fps:.1f} FPS")
    print(f"  * Video kết quả đã lưu tại  : {out_video_path}")
    print(f"  * Báo cáo Markdown chi tiết : {out_report_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
