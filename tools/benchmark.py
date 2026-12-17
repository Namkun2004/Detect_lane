"""Benchmark script to compare different segmentation methods."""

import argparse
import os
import sys
import time

# Đảm bảo import được các module từ thư mục gốc
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from config import Params
from detector import LineDetector


def run_benchmark(video_path: str, max_frames: int = 150):
    methods = ["otsu", "adaptive", "hsv"]
    results = {}

    print(f"\n🚀 Đang chạy Benchmark so sánh các giải thuật phân đoạn trên: {video_path}")
    print(f"Số lượng khung hình test: {max_frames} frames\n")

    for method in methods:
        p = Params()
        p.segment_method = method
        p.invert_binary = True

        detector = LineDetector(p)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"[ERROR] Không thể mở file video: {video_path}")
            return

        frame_count = 0
        detected_count = 0
        errors = []
        cx_history = []
        start_time = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            res = detector.process(frame)
            frame_count += 1

            if res.detected:
                detected_count += 1
                if res.error is not None:
                    errors.append(res.error)
                if res.cx is not None:
                    cx_history.append(res.cx)

            if max_frames and frame_count >= max_frames:
                break

        total_time = time.perf_counter() - start_time
        cap.release()

        # Tính toán chỉ số
        det_rate = (detected_count / frame_count * 100.0) if frame_count > 0 else 0.0
        avg_fps = frame_count / total_time if total_time > 0 else 0.0

        if errors:
            err_arr = np.array(errors)
            mae = float(np.mean(np.abs(err_arr)))
            rmse = float(np.sqrt(np.mean(err_arr ** 2)))
            std = float(np.std(err_arr))
        else:
            mae = rmse = std = 0.0

        # Độ rung giật tâm (Jitter = độ chênh lệch cx giữa 2 frame liên tiếp)
        if len(cx_history) > 1:
            diffs = np.abs(np.diff(cx_history))
            jitter = float(np.mean(diffs))
        else:
            jitter = 0.0

        results[method] = {
            "det_rate": det_rate,
            "mae": mae,
            "rmse": rmse,
            "std": std,
            "jitter": jitter,
            "fps": avg_fps,
        }

    # In bảng kết quả
    print("=" * 82)
    print(f"{'Phương pháp':<12} | {'Tỉ lệ bắt (%)':<14} | {'MAE (px)':<10} | {'RMSE (px)':<10} | {'Độ rung (px)':<12} | {'FPS':<8}")
    print("-" * 82)
    for m, r in results.items():
        print(f"{m:<12} | {r['det_rate']:>13.2f}% | {r['mae']:>10.2f} | {r['rmse']:>10.2f} | {r['jitter']:>12.2f} | {r['fps']:>8.1f}")
    print("=" * 82)

    # Đưa ra nhận xét khuyến nghị
    best_rate = max(results.items(), key=lambda x: x[1]["det_rate"])[0]
    best_speed = max(results.items(), key=lambda x: x[1]["fps"])[0]
    best_smooth = min(results.items(), key=lambda x: x[1]["jitter"])[0]

    print("\n💡 TỔNG KẾT & KHUYẾN NGHỊ:")
    print(f"  - Nhận diện bền bỉ nhất:  Phương pháp '{best_rate}' ({results[best_rate]['det_rate']:.1f}%)")
    print(f"  - Tốc độ xử lý nhanh nhất: Phương pháp '{best_speed}' ({results[best_speed]['fps']:.1f} FPS)")
    print(f"  - Đường đi mượt nhất:      Phương pháp '{best_smooth}' (Độ rung giật: {results[best_smooth]['jitter']:.2f}px)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy benchmark đối sánh các thuật toán phân đoạn.")
    parser.add_argument("--video", "-v", type=str, default="data/sample_track.mp4",
                        help="Video đầu vào để test")
    parser.add_argument("--frames", "-n", type=int, default=150,
                        help="Số frame test")
    args = parser.parse_args()
    run_benchmark(args.video, args.frames)
