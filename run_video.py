"""Main execution script: read video, run line detector, save video and CSV."""

import argparse
import csv
import os
import sys
import cv2
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from config import Params
from detector import LineDetector
from debug import draw_overlay, stack_views


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy Line Follower Detector trên video hoặc webcam.")
    parser.add_argument("--input", "-i", type=str, default="data/sample_track.mp4",
                        help="Đường dẫn file video đầu vào hoặc số nguyên ID camera (mặc định: data/sample_track.mp4)")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="File JSON cấu hình Params (tuỳ chọn)")
    parser.add_argument("--method", "-m", type=str, default="otsu", choices=["otsu", "adaptive", "hsv"],
                        help="Thuật toán phân đoạn: otsu, adaptive, hsv (mặc định: otsu)")
    parser.add_argument("--invert", action="store_true", default=True,
                        help="Phân đoạn line tối trên nền sáng (mặc định: True)")
    parser.add_argument("--no-invert", action="store_false", dest="invert",
                        help="Phân đoạn line sáng trên nền tối")
    parser.add_argument("--out-video", "-ov", type=str, default="out/output.mp4",
                        help="Đường dẫn lưu video kết quả (mặc định: out/output.mp4)")
    parser.add_argument("--out-csv", "-oc", type=str, default="out/metrics.csv",
                        help="Đường dẫn lưu file CSV chỉ số (mặc định: out/metrics.csv)")
    parser.add_argument("--stack-debug", action="store_true",
                        help="Ghi/hiển thị dạng ghép 4 góc nhìn (Grid debug view)")
    parser.add_argument("--display", "-d", action="store_true",
                        help="Hiển thị cửa sổ GUI thời gian thực (nhấn 'q' để thoát)")
    parser.add_argument("--max-frames", "-n", type=int, default=None,
                        help="Số lượng frame tối đa cần xử lý")
    return parser.parse_args()


def main():
    args = parse_args()

    # Tải hoặc tạo cấu hình Params
    if args.config and os.path.exists(args.config):
        params = Params.load_json(args.config)
        print(f"[INFO] Đã tải cấu hình từ {args.config}")
    else:
        params = Params()

    params.segment_method = args.method
    params.invert_binary = args.invert

    # Đảm bảo các thư mục đầu ra tồn tại
    os.makedirs(os.path.dirname(os.path.abspath(args.out_video)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)

    # Khởi tạo nguồn video
    source = args.input
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    elif isinstance(source, str):
        if not os.path.exists(source):
            print(f"[ERROR] Tệp video không tồn tại: '{source}'", file=sys.stderr)
            print("👉 Vui lòng kiểm tra lại tên file hoặc copy video vào thư mục data/.", file=sys.stderr)
            print(f"👉 Hiện tại trong thư mục data/ chỉ có sẵn: 'data/sample_track.mp4'", file=sys.stderr)
            sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không thể mở nguồn video: {args.input}", file=sys.stderr)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps_in <= 0 or np.isnan(fps_in):
        fps_in = 30.0

    print(f"[INFO] Bắt đầu xử lý video: {args.input} ({width}x{height} @ {fps_in:.1f} FPS)")
    print(f"[INFO] Thuật toán phân đoạn: {params.segment_method} | Invert: {params.invert_binary}")

    detector = LineDetector(params)

    # Khởi tạo VideoWriter (ưu tiên avc1/H.264 để xem trực tiếp trong IDE/Browser, fallback mp4v)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None

    # Khởi tạo CSV writer
    csv_file = open(args.out_csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame_idx", "timestamp_ms", "detected", "cx_roi", "cy_roi",
        "cx_global", "cy_global", "error", "fps"
    ])

    processed_frames = 0
    detected_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            result = detector.process(frame)
            processed_frames += 1
            if result.detected:
                detected_count += 1

            # Ghi thông tin vào CSV
            csv_writer.writerow([
                result.frame_idx,
                f"{result.timestamp_ms:.2f}",
                int(result.detected),
                f"{result.cx:.2f}" if result.cx is not None else "",
                f"{result.cy:.2f}" if result.cy is not None else "",
                f"{result.cx_global:.2f}" if result.cx_global is not None else "",
                f"{result.cy_global:.2f}" if result.cy_global is not None else "",
                f"{result.error:.2f}" if result.error is not None else "",
                f"{result.fps:.2f}",
            ])

            # Tạo khung hình kết quả
            overlay_frame = draw_overlay(frame, result, params)
            if args.stack_debug:
                final_vis = stack_views(result, overlay_frame, layout="grid")
            else:
                final_vis = overlay_frame

            # Thiết lập VideoWriter kích thước khung hình tương ứng
            if writer is None and args.out_video:
                vh, vw = final_vis.shape[:2]
                writer = cv2.VideoWriter(args.out_video, fourcc, fps_in, (vw, vh))
                if not writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.out_video, fourcc, fps_in, (vw, vh))

            if writer is not None:
                writer.write(final_vis)

            if args.display:
                cv2.imshow("Line Follow Tracking", final_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] Người dùng yêu cầu dừng xử lý.")
                    break

            if args.max_frames and processed_frames >= args.max_frames:
                print(f"[INFO] Đã đạt giới hạn {args.max_frames} khung hình.")
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        csv_file.close()
        if args.display:
            cv2.destroyAllWindows()

    det_rate = (detected_count / processed_frames * 100.0) if processed_frames > 0 else 0.0
    print("[SUCCESS] Hoàn thành xử lý:")
    print(f"  - Tổng số frame: {processed_frames}")
    print(f"  - Số frame phát hiện line: {detected_count} ({det_rate:.1f}%)")
    print(f"  - Video đầu ra: {args.out_video}")
    print(f"  - CSV chỉ số:   {args.out_csv}")


if __name__ == "__main__":
    main()

