"""Evaluation script: reads CSV metrics, calculates statistical indicators, and plots graphs."""

import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
# Use non-interactive backend for headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá chất lượng bám line từ file CSV.")
    parser.add_argument("--csv", "-i", type=str, default="out/metrics.csv",
                        help="Đường dẫn file CSV chứa số liệu (mặc định: out/metrics.csv)")
    parser.add_argument("--out-plot", "-o", type=str, default="out/evaluation_plot.png",
                        help="Đường dẫn lưu file ảnh đồ thị (mặc định: out/evaluation_plot.png)")
    return parser.parse_args()


def evaluate(csv_path: str, out_plot_path: str):
    if not os.path.exists(csv_path):
        print(f"[ERROR] Không tìm thấy file CSV: {csv_path}", file=sys.stderr)
        sys.exit(1)

    frame_indices = []
    timestamps = []
    detected_list = []
    errors = []
    fps_list = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_indices.append(int(row["frame_idx"]))
            timestamps.append(float(row["timestamp_ms"]) if row["timestamp_ms"] else 0.0)
            det = int(row["detected"])
            detected_list.append(det)

            err_str = row["error"]
            if det and err_str != "":
                errors.append(float(err_str))
            else:
                errors.append(np.nan)

            fps_val = float(row["fps"]) if row["fps"] else 0.0
            fps_list.append(fps_val)

    total_frames = len(frame_indices)
    if total_frames == 0:
        print("[WARNING] File CSV rỗng!", file=sys.stderr)
        return

    detected_arr = np.array(detected_list, dtype=int)
    detected_frames = int(np.sum(detected_arr))
    detection_rate = (detected_frames / total_frames) * 100.0 if total_frames > 0 else 0.0
    lost_frames = total_frames - detected_frames

    errors_arr = np.array(errors, dtype=float)
    valid_errors = errors_arr[~np.isnan(errors_arr)]

    if len(valid_errors) > 0:
        mae = float(np.mean(np.abs(valid_errors)))
        rmse = float(np.sqrt(np.mean(valid_errors ** 2)))
        std_err = float(np.std(valid_errors))
        max_err = float(np.max(np.abs(valid_errors)))
    else:
        mae = rmse = std_err = max_err = 0.0

    fps_arr = np.array(fps_list, dtype=float)
    avg_fps = float(np.mean(fps_arr)) if len(fps_arr) > 0 else 0.0

    print("=" * 50)
    print("           KẾT QUẢ ĐÁNH GIÁ LINE TRACKING         ")
    print("=" * 50)
    print(f" Tổng số frames       : {total_frames}")
    print(f" Frame bắt được line  : {detected_frames} ({detection_rate:.2f}%)")
    print(f" Frame mất line       : {lost_frames} ({100 - detection_rate:.2f}%)")
    print("-" * 50)
    print(f" Sai số tuyệt đối TB  (MAE)  : {mae:.2f} px")
    print(f" Sai số toàn phương TB (RMSE) : {rmse:.2f} px")
    print(f" Độ lệch chuẩn sai số (Std)  : {std_err:.2f} px")
    print(f" Độ lệch lớn nhất    (Max)   : {max_err:.2f} px")
    print(f" Tốc độ trung bình   (FPS)   : {avg_fps:.1f} FPS")
    print("=" * 50)

    # Vẽ đồ thị 3 biểu đồ
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=False)
    fig.suptitle("Line Follow Tracking - Performance Evaluation", fontsize=14, fontweight="bold")

    # 1. Đồ thị Sai số (Error) theo Frame
    ax1 = axes[0]
    ax1.plot(frame_indices, errors_arr, label="Tracking Error (px)", color="#1f77b4", linewidth=1.2)
    ax1.axhline(0, color="gray", linestyle="--", linewidth=1, label="Center Target (0 px)")

    # Đánh dấu vùng mất line
    lost_x = [f for f, d in zip(frame_indices, detected_list) if d == 0]
    if lost_x:
        ax1.scatter(lost_x, [0] * len(lost_x), color="red", marker="x", s=25, label="Lost Line", zorder=3)

    ax1.set_title("Steering Error vs Frame Index")
    ax1.set_ylabel("Error (px)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # 2. Phân bố sai số (Histogram)
    ax2 = axes[1]
    if len(valid_errors) > 0:
        ax2.hist(valid_errors, bins=min(30, max(5, len(valid_errors) // 2)),
                 color="#2ca02c", edgecolor="black", alpha=0.7)
        ax2.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Target (0 px)")
        ax2.axvline(float(np.mean(valid_errors)), color="orange", linestyle="-", linewidth=1.5,
                    label=f"Mean: {np.mean(valid_errors):.1f} px")
    ax2.set_title(f"Error Distribution (MAE: {mae:.2f} px, RMSE: {rmse:.2f} px)")
    ax2.set_xlabel("Error (px)")
    ax2.set_ylabel("Frequency")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    # 3. FPS theo Frame
    ax3 = axes[2]
    ax3.plot(frame_indices, fps_arr, color="#ff7f0e", linewidth=1.0, label="FPS")
    ax3.axhline(avg_fps, color="blue", linestyle="--", linewidth=1.2, label=f"Avg FPS: {avg_fps:.1f}")
    ax3.set_title("Processing Speed (FPS)")
    ax3.set_xlabel("Frame Index")
    ax3.set_ylabel("FPS")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_plot_path)), exist_ok=True)
    plt.savefig(out_plot_path, dpi=150)
    plt.close()
    print(f"[SUCCESS] Đã lưu biểu đồ đánh giá tại: {out_plot_path}")


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.csv, args.out_plot)
