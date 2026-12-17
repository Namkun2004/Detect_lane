"""Công cụ quay và ghi video trực tiếp từ Webcam/USB Camera vào thư mục data/.

Cách sử dụng:
    python opencv_test/record_camera.py --camera 0 --out data/my_real_video.mp4

Phím tắt:
    SPACE : Bắt đầu ghi / Tạm dừng ghi
    'q' / ESC : Kết thúc và lưu video
"""

import argparse
import os
import sys
import time
from pathlib import Path
import cv2

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args():
    parser = argparse.ArgumentParser(description="Quay và lưu video từ Webcam / Camera USB.")
    parser.add_argument("--camera", "-c", type=int, default=0,
                        help="ID của camera (mặc định: 0)")
    parser.add_argument("--out", "-o", type=str, default="data/my_real_video.mp4",
                        help="Đường dẫn file video lưu lại (mặc định: data/my_real_video.mp4)")
    parser.add_argument("--width", "-w", type=int, default=640,
                        help="Chiều rộng khung hình (mặc định: 640)")
    parser.add_argument("--height", "-ht", type=int, default=480,
                        help="Chiều cao khung hình (mặc định: 480)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Tốc độ khung hình FPS (mặc định: 30)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"❌ [LỖI] Không thể mở camera ID {args.camera}. Vui lòng kiểm tra lại kết nối USB.", file=sys.stderr)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, args.fps, (args.width, args.height))

    print("\n" + "=" * 60)
    print("      QUAY VIDEO THỰC TẾ TỪ CAMERA / WEBCAM")
    print("=" * 60)
    print(f"  * Camera ID    : {args.camera}")
    print(f"  * File lưu     : {args.out}")
    print("  * [SPACE]      : Bắt đầu Ghi (REC) / Tạm dừng")
    print("  * [Q] / [ESC]  : Dừng và lưu file")
    print("=" * 60 + "\n")

    recording = False
    recorded_frames = 0
    start_rec_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Không nhận được tín hiệu từ camera.")
            break

        disp_frame = frame.copy()

        # Hiển thị trạng thái lên màn hình
        if recording:
            writer.write(frame)
            recorded_frames += 1
            dur = time.time() - start_rec_time
            # Chấm tròn đỏ nhấp nháy
            if int(dur * 2) % 2 == 0:
                cv2.circle(disp_frame, (30, 30), 10, (0, 0, 255), -1)
            cv2.putText(disp_frame, f"REC: {dur:.1f}s ({recorded_frames} frames)", (50, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(disp_frame, "STANDBY - Press [SPACE] to REC", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Camera Recorder", disp_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            recording = not recording
            if recording:
                start_rec_time = time.time()
                print("🔴 Bắt đầu ghi hình...")
            else:
                print("⏸️ Tạm dừng ghi hình.")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\n✅ Đã lưu video thành công: {os.path.abspath(args.out)}")
    print(f"👉 Tổng số frame đã ghi: {recorded_frames} frames.")


if __name__ == "__main__":
    main()
