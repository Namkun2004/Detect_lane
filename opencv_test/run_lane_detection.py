"""Chạy hệ thống nhận diện làn đường xe ô tô tự hành (Lane Detection & Drivable Corridor).

Cách sử dụng:
    # 1. Chạy trên video đường bộ thực tế (mặc định video Utah Byway):
    python opencv_test/run_lane_detection.py

    # 2. Xem trực tiếp trên màn hình máy tính:
    python opencv_test/run_lane_detection.py --display

    # 3. Hiển thị dạng lưới Debug (Full AR Lane + Binary Mask):
    python opencv_test/run_lane_detection.py --display --debug-view

    # 4. Chạy trên Webcam / Camera USB gắn trên xe:
    python opencv_test/run_lane_detection.py --camera 0
"""

import argparse
import csv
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

from opencv_test.advanced_lane_detector import AdvancedLaneDetector


def parse_args():
    default_video = "opencv_test/(68) 4K Scenic Byway 12 _ All American Road in Utah, USA - 5 Hour of Road Drive with Relaxing Music - YouTube - Google Chrome 2026-11-03 11-50-45.mp4"
    if not os.path.exists(default_video):
        default_video = "data/sample_track.mp4"

    parser = argparse.ArgumentParser(description="Autonomous Driving Lane Detection & Drivable Corridor.")
    parser.add_argument("--input", "-i", type=str, default=default_video,
                        help=f"Đường dẫn video đầu vào (mặc định: {default_video})")
    parser.add_argument("--camera", "-cam", type=int, default=None,
                        help="ID camera USB (ví dụ: 0, 1)")
    parser.add_argument("--out-video", "-ov", type=str, default="out/lane_detection_utah.mp4",
                        help="Đường dẫn lưu video kết quả (mặc định: out/lane_detection_utah.mp4)")
    parser.add_argument("--out-csv", "-oc", type=str, default="out/lane_telemetry.csv",
                        help="Đường dẫn lưu file nhật ký toạ độ & góc lái (mặc định: out/lane_telemetry.csv)")
    parser.add_argument("--display", "-d", action="store_true",
                        help="Hiển thị cửa sổ thời gian thực (nhấn 'q' để dừng, 'SPACE' để tạm dừng)")
    parser.add_argument("--debug-view", action="store_true",
                        help="Ghép hiển thị chế độ Debug (Ảnh AR Lane + Mặt nạ nhị phân)")
    parser.add_argument("--max-frames", "-n", type=int, default=None,
                        help="Số khung hình tối đa cần chạy")
    return parser.parse_args()


def main():
    args = parse_args()

    # Nguồn video
    source = args.camera if args.camera is not None else args.input
    if isinstance(source, str) and not os.path.exists(source):
        print(f"❌ [LỖI] Không tìm thấy file video: '{source}'", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ [LỖI] Không thể mở nguồn video: {source}", file=sys.stderr)
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Đảm bảo thư mục lưu tồn tại
    os.makedirs(os.path.dirname(os.path.abspath(args.out_video)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or ".", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None

    detector = AdvancedLaneDetector(history_len=5)

    print("\n" + "=" * 65)
    print("   HỆ THỐNG NHẬN DIỆN LÀN ĐƯỜNG XE Ô TÔ TỰ HÀNH (LANE DETECTION)")
    print("=" * 65)
    print(f"  * Nguồn video: {source}")
    print(f"  * Độ phân giải: {video_w}x{video_h} | FPS gốc: {video_fps:.1f} | Tổng frames: {total_frames}")
    print("  * Tính năng: Nhận diện vạch kép vàng + vạch trắng, phủ thảm xanh Drivable Corridor")
    print("=" * 65 + "\n")

    records = []
    processed_count = 0
    detected_count = 0
    last_time = time.perf_counter()
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            processed_count += 1
            if args.max_frames and processed_count > args.max_frames:
                break

            now = time.perf_counter()
            dt = now - last_time
            fps = 1.0 / dt if dt > 0 else 30.0
            last_time = now

            # Xử lý nhận diện làn đường
            res = detector.process(frame, fps=fps)

            if res.detected:
                detected_count += 1

            # Ghi nhận telemetry
            records.append({
                "frame": processed_count,
                "detected": 1 if res.detected else 0,
                "offset_px": f"{res.offset_px:.1f}" if res.offset_px is not None else "",
                "offset_meters": f"{res.offset_meters:.2f}" if res.offset_meters is not None else "",
                "curvature_m": f"{res.curvature_radius_m:.0f}" if res.curvature_radius_m is not None else "",
                "guidance": res.steering_guidance,
                "fps": f"{fps:.1f}"
            })

            # Chuẩn bị khung hình xuất ra
            final_frame = res.annotated_frame

            if args.debug_view and res.binary_mask is not None:
                # Ghép màn hình phụ hiển thị Binary Mask
                mask_bgr = cv2.cvtColor(res.binary_mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(mask_bgr, "COLOR & ROI MASK", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                disp_mask = cv2.resize(mask_bgr, (int(video_w * 0.4), int(video_h * 0.4)))
                # Chèn ảnh nhỏ vào góc trên bên phải của final_frame
                h_sm, w_sm = disp_mask.shape[:2]
                final_frame[20:20 + h_sm, video_w - w_sm - 20:video_w - 20] = disp_mask
                cv2.rectangle(final_frame, (video_w - w_sm - 20, 20), (video_w - 20, 20 + h_sm), (0, 255, 255), 2)

            # Ghi video
            if writer is None:
                fh, fw = final_frame.shape[:2]
                writer = cv2.VideoWriter(args.out_video, fourcc, video_fps, (fw, fh))

            writer.write(final_frame)

            # Log tiến độ
            if processed_count % 50 == 0 or processed_count == total_frames:
                pct = (processed_count / total_frames * 100.0) if total_frames > 0 else 0
                print(f"  -> Frame {processed_count}/{total_frames} ({pct:.1f}%) | "
                      f"FPS: {fps:.1f} | Lệch: {res.offset_meters:+.2f}m | Hướng: {res.steering_guidance}")

        if args.display:
            # Resize để vừa vặn màn hình hiển thị
            disp_h = 720
            scale = disp_h / video_h
            disp_w = int(video_w * scale)
            cv2.imshow("Autonomous Lane Detection", cv2.resize(final_frame, (disp_w, disp_h)))
            key = cv2.waitKey(1 if not paused else 30) & 0xFF
            if key in (ord('q'), 27):
                print("[INFO] Người dùng dừng chương trình.")
                break
            elif key == ord(' '):
                paused = not paused

    cap.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()

    # Lưu CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        fields = ["frame", "detected", "offset_px", "offset_meters", "curvature_m", "guidance", "fps"]
        writer_csv = csv.DictWriter(f, fieldnames=fields)
        writer_csv.writeheader()
        writer_csv.writerows(records)

    success_rate = (detected_count / processed_count * 100.0) if processed_count > 0 else 0
    print("\n" + "=" * 65)
    print("                KẾT QUẢ XỬ LÝ LÀN ĐƯỜNG")
    print("=" * 65)
    print(f"  * Tổng frame xử lý    : {processed_count} frames")
    print(f"  * Tỷ lệ nhận diện làn : {success_rate:.1f}% ({detected_count}/{processed_count})")
    print(f"  * Video kết quả đã lưu: {os.path.abspath(args.out_video)}")
    print(f"  * Bảng số liệu Telemetry: {os.path.abspath(args.out_csv)}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()

