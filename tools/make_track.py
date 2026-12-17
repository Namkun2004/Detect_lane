"""Tool to generate synthetic track image and line following test video."""

import argparse
import os
import sys
import math
import cv2
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sinh track bản đồ và video mô phỏng test line follow.")
    parser.add_argument("--video-out", "-vo", type=str, default="data/sample_track.mp4",
                        help="Đường dẫn lưu video mô phỏng (mặc định: data/sample_track.mp4)")
    parser.add_argument("--image-out", "-io", type=str, default="data/track_map.png",
                        help="Đường dẫn lưu ảnh bản đồ track (mặc định: data/track_map.png)")
    parser.add_argument("--num-frames", "-n", type=int, default=300,
                        help="Số lượng khung hình của video (mặc định: 300)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Tốc độ khung hình FPS (mặc định: 30)")
    parser.add_argument("--width", type=int, default=640,
                        help="Chiều rộng khung hình (mặc định: 640)")
    parser.add_argument("--height", type=int, default=480,
                        help="Chiều cao khung hình (mặc định: 480)")
    parser.add_argument("--line-width", type=int, default=18,
                        help="Độ dày của line (pixel, mặc định: 18)")
    return parser.parse_args()


def generate_synthetic_video(
    video_path: str,
    map_path: str,
    num_frames: int = 300,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    line_thickness: int = 18
):
    """Sinh video mô phỏng góc nhìn camera xe robot chạy theo vạch kẻ đường."""
    os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(map_path)), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    center_x = width // 2

    # Tham số chuyển động sin lượn sóng mô phỏng khúc cua và góc đánh lái
    for frame_idx in range(num_frames):
        # Nền sáng với sắc thái sàn nhẹ
        frame = np.full((height, width, 3), 240, dtype=np.uint8)

        # Thêm vân sàn hoặc nhiễu nhẹ
        noise = np.random.normal(0, 3, (height, width, 3)).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Tính toán quỹ đạo của vạch kẻ đường trong khung nhìn camera
        # y chạy từ 0 đến height
        points = []
        t = frame_idx * 0.05
        # Độ cong thay đổi theo thời gian mô phỏng rẽ trái, cua chữ S, rẽ phải
        curvature = 80.0 * math.sin(t * 0.7) + 50.0 * math.sin(t * 1.5)
        lateral_drift = 30.0 * math.cos(t * 0.3)

        for y in range(0, height, 10):
            # Hiệu ứng phối cảnh (perspective): càng về đáy ảnh (gần robot) càng rõ
            norm_y = (y / height)
            offset = curvature * (norm_y ** 1.8) + lateral_drift * norm_y
            x = int(center_x + offset)
            points.append((x, y))

        # Vẽ đường line đen
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=False, color=(30, 30, 30), thickness=line_thickness)

        # Làm mờ cạnh line một chút cho thực tế
        frame = cv2.GaussianBlur(frame, (3, 3), 0)

        out.write(frame)

    out.release()
    print(f"[SUCCESS] Đã tạo video mẫu test: {video_path} ({num_frames} frames @ {fps} FPS)")

    # Lưu một ảnh tĩnh làm bản đồ mẫu
    sample_map = np.full((600, 800, 3), 245, dtype=np.uint8)
    # Vẽ đường đua khép kín
    cv2.ellipse(sample_map, (400, 300), (320, 200), 0, 0, 360, (30, 30, 30), line_thickness)
    cv2.putText(sample_map, "SYNTHETIC TRACK MAP", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 50), 2)
    cv2.imwrite(map_path, sample_map)
    print(f"[SUCCESS] Đã tạo ảnh bản đồ mẫu: {map_path}")


if __name__ == "__main__":
    args = parse_args()
    generate_synthetic_video(
        video_path=args.video_out,
        map_path=args.image_out,
        num_frames=args.num_frames,
        fps=args.fps,
        width=args.width,
        height=args.height,
        line_thickness=args.line_width,
    )

