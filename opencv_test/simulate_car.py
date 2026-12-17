"""Mô Phỏng Lái Xe Tự Hành Từ Camera Ảo (Autonomous Driving Simulation).

Chương trình kết nối với Camera Ảo (VirtualCamera) đọc file `opencv_test/test1.mp4`:
- Giả lập luồng camera thời gian thực 30 FPS (chạy lặp vô hạn như xe đang chạy thật).
- Phủ thảm xanh Drivable Corridor vào làn đường xe chạy.
- Mô phỏng VÔ LĂNG TỰ HÀNH ẢO (Virtual Steering Wheel) xoay theo góc đánh lái.
- Hiển thị bảng điều khiển tốc độ (Speedometer) và thông số lệch làn (Telemetry HUD).
- Cửa sổ nhỏ góc màn hình (PiP) theo dõi trực tiếp mặt nạ nhận diện vạch kẻ.

Cách chạy:
    python opencv_test/simulate_car.py
    python opencv_test/simulate_car.py --source opencv_test/test1.mp4

Phím tắt điều khiển:
    [SPACE]   : Tạm dừng (Pause) / Tiếp tục (Resume)
    [d]       : Bật / Tắt cửa sổ nhỏ góc màn hình (Debug PiP)
    [s]       : Chụp ảnh màn hình lưu vào thư mục out/
    [r]       : Tua lại từ đầu video
    [q] / ESC : Thoát chương trình
"""

import argparse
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

from opencv_test.virtual_camera import VirtualCamera
from opencv_test.advanced_lane_detector import AdvancedLaneDetector


def parse_args():
    default_source = "opencv_test/test1.mp4"
    parser = argparse.ArgumentParser(description="Autonomous Driving Simulation with Virtual Camera.")
    parser.add_argument("--source", "-s", type=str, default=default_source,
                        help=f"File video dùng làm camera ảo (mặc định: {default_source})")
    parser.add_argument("--save-video", "-sv", type=str, default="out/simulation_replay.mp4",
                        help="Đường dẫn lưu lại video mô phỏng (mặc định: out/simulation_replay.mp4)")
    parser.add_argument("--no-record", action="store_true",
                        help="Không ghi file video mô phỏng ra đĩa")
    return parser.parse_args()


def draw_virtual_steering_wheel(
    canvas: np.ndarray,
    steer_angle_deg: float,
    center: tuple = (1740, 930),
    radius: int = 75
):
    """Vẽ mô phỏng vô lăng xe tự hành xoay theo góc đánh lái."""
    cx, cy = center

    # 1. Vẽ nền bóng mờ của vô lăng
    overlay = canvas.copy()
    cv2.circle(overlay, (cx, cy), radius + 15, (15, 15, 15), -1)
    canvas[:] = cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0)

    # 2. Vành ngoài vô lăng
    cv2.circle(canvas, (cx, cy), radius, (50, 50, 50), 12, cv2.LINE_AA)
    # Viền neon trạng thái (Xanh lá khi thẳng, Cam/Đỏ khi rẽ)
    rim_color = (0, 235, 120) if abs(steer_angle_deg) < 5.0 else (0, 165, 255)
    cv2.circle(canvas, (cx, cy), radius, rim_color, 3, cv2.LINE_AA)

    # 3. Tính toán góc xoay của 3 nan hoa vô lăng
    rad = math.radians(steer_angle_deg)

    # Nan ngang bên trái và bên phải
    x_left = int(cx - (radius - 10) * math.cos(rad))
    y_left = int(cy - (radius - 10) * math.sin(rad))
    x_right = int(cx + (radius - 10) * math.cos(rad))
    y_right = int(cy + (radius - 10) * math.sin(rad))
    cv2.line(canvas, (x_left, y_left), (x_right, y_right), (230, 230, 230), 5, cv2.LINE_AA)

    # Nan dọc hướng xuống
    x_down = int(cx - (radius - 10) * math.sin(rad))
    y_down = int(cy + (radius - 10) * math.cos(rad))
    cv2.line(canvas, (cx, cy), (x_down, y_down), (230, 230, 230), 5, cv2.LINE_AA)

    # Tâm trục vô lăng
    cv2.circle(canvas, (cx, cy), 16, (30, 30, 30), -1)
    cv2.circle(canvas, (cx, cy), 16, rim_color, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 6, (255, 255, 255), -1)

    # 4. Hiển thị thông số góc lái bên dưới vô lăng
    angle_text = f"{steer_angle_deg:+.1f} deg"
    t_size = cv2.getTextSize(angle_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.putText(canvas, angle_text, (cx - t_size[0] // 2, cy + radius + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "STEERING WHEEL", (cx - 65, cy - radius - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 235, 120), 1, cv2.LINE_AA)


def draw_dashboard_telemetry(
    vis: np.ndarray,
    speed_kmh: float,
    offset_m: float,
    curv_m: float,
    guidance: str,
    fps: float,
    loop_num: int
):
    """Vẽ bảng đồng hồ tốc độ và trạng thái tự hành."""
    # Bảng tốc độ góc dưới bên trái
    panel_w, panel_h = 240, 110
    panel_bg = vis.copy()
    cv2.rectangle(panel_bg, (30, 930), (30 + panel_w, 930 + panel_h), (20, 20, 20), -1)
    vis[:] = cv2.addWeighted(panel_bg, 0.65, vis, 0.35, 0)
    cv2.rectangle(vis, (30, 930), (30 + panel_w, 930 + panel_h), (0, 200, 255), 2)

    cv2.putText(vis, f"{speed_kmh:.0f}", (55, 1005),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(vis, "KM/H", (160, 975),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, "CRUISE SPEED", (140, 1010),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Hiển thị thanh tiến trình tốc độ nhỏ
    bar_x, bar_y, bar_w, bar_h = 45, 1025, 210, 6
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
    fill_w = int((min(speed_kmh, 100.0) / 100.0) * bar_w)
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 235, 120), -1)

    # Tag Camera ảo ở đỉnh màn hình
    cv2.putText(vis, f"VIRTUAL CAMERA LIVE STREAM (Loop #{loop_num})", (1420, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def main():
    args = parse_args()

    # Khởi động Camera ảo
    try:
        vcam = VirtualCamera(args.source, loop=True)
    except Exception as e:
        print(f"❌ [LỖI] Không thể khởi tạo Camera Ảo: {e}", file=sys.stderr)
        sys.exit(1)

    detector = AdvancedLaneDetector(history_len=5)

    # Khởi tạo VideoWriter nếu bật ghi video
    writer = None
    if not args.no_record:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_video)) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, vcam.fps, (vcam.width, vcam.height))

    print("\n" + "=" * 65)
    print("      MÔ PHỎNG LÁI XE TỰ HÀNH - VIRTUAL CAMERA DASHBOARD")
    print("=" * 65)
    print(f"  * Nguồn Camera Ảo : {args.source}")
    print(f"  * Luồng dữ liệu   : {vcam.width}x{vcam.height} @ {vcam.fps:.1f} FPS (Real-time Stream)")
    print("  * Phím điều khiển :")
    print("      [SPACE]   : Tạm dừng (Pause) / Chạy tiếp")
    print("      [d]       : Ẩn/Hiện cửa sổ nhỏ Debug PiP")
    print("      [s]       : Chụp ảnh snapshot lưu vào thư mục out/")
    print("      [r]       : Tua lại từ đầu video")
    print("      [q] / ESC : Dừng mô phỏng")
    print("=" * 65 + "\n")

    window_name = "AUTONOMOUS DRIVING SIMULATOR - VIRTUAL CAMERA"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    paused = False
    show_pip = True
    smoothed_steer = 0.0
    current_speed = 48.0  # km/h cơ sở

    last_time = time.perf_counter()
    fps_calc = vcam.fps

    while True:
        if not paused:
            # 1. Đọc frame từ Camera ảo đồng bộ thời gian thực
            ret, frame = vcam.read(sync_realtime=True)
            if not ret or frame is None:
                break

            now = time.perf_counter()
            dt = now - last_time
            if dt > 0:
                fps_calc = 0.9 * fps_calc + 0.1 * (1.0 / dt)
            last_time = now

            # 2. Xử lý nhận diện làn đường tự hành
            res = detector.process(frame, fps=fps_calc)
            canvas = res.annotated_frame.copy()

            # 3. Tính toán góc đánh lái tự hành (Stanley / Pure Pursuit model)
            offset_m = res.offset_meters if res.offset_meters is not None else 0.0
            curv_m = res.curvature_radius_m if res.curvature_radius_m is not None else 9999.0

            # Công thức góc lái: tỉ lệ nghịch với độ lệch tâm (bù lệch) và tỉ lệ với độ cong cua
            target_steer = - float(offset_m) * 22.0
            # Giới hạn góc lái tối đa +/- 35 độ
            target_steer = float(np.clip(target_steer, -35.0, 35.0))
            # Bộ lọc quán tính vô lăng mượt mà
            smoothed_steer = 0.75 * smoothed_steer + 0.25 * target_steer

            # Tự động điều chỉnh tốc độ: vào cua gắt thì giảm tốc nhẹ, đường thẳng tăng tốc
            if curv_m < 800:
                target_speed = 42.0
            else:
                target_speed = 52.0
            current_speed = 0.9 * current_speed + 0.1 * target_speed

            # 4. Vẽ Vô lăng ảo & Đồng hồ tốc độ
            draw_virtual_steering_wheel(canvas, smoothed_steer, center=(1740, 930), radius=75)
            draw_dashboard_telemetry(
                canvas, current_speed, offset_m, curv_m,
                res.steering_guidance, fps_calc, vcam.loop_count
            )

            # 5. Cửa sổ con PiP (Picture in Picture) hiển thị Binary Mask
            if show_pip and res.binary_mask is not None:
                mask_bgr = cv2.cvtColor(res.binary_mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(mask_bgr, "PIPELINE COLOR MASK", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                pip_h, pip_w = int(canvas.shape[0] * 0.28), int(canvas.shape[1] * 0.28)
                disp_pip = cv2.resize(mask_bgr, (pip_w, pip_h))
                # Chèn góc trên bên phải
                top_y, left_x = 75, canvas.shape[1] - pip_w - 30
                canvas[top_y:top_y + pip_h, left_x:left_x + pip_w] = disp_pip
                cv2.rectangle(canvas, (left_x, top_y), (left_x + pip_w, top_y + pip_h), (0, 255, 255), 2)

            # 6. Ghi video mô phỏng
            if writer is not None:
                writer.write(canvas)

            # 7. Hiển thị cửa sổ mô phỏng
            cv2.imshow(window_name, canvas)

        # Xử lý phím tắt
        key = cv2.waitKey(1 if not paused else 30) & 0xFF

        if key in (ord('q'), 27):
            print("\n[INFO] Đã dừng mô phỏng.")
            break
        elif key == ord(' '):
            paused = not paused
            print(f"[INFO] Trạng thái: {'TẠM DỪNG (PAUSED)' if paused else 'TIẾP TỤC (RUNNING)'}")
        elif key == ord('d'):
            show_pip = not show_pip
            print(f"[INFO] Cửa sổ phụ Debug PiP: {'BẬT' if show_pip else 'TẮT'}")
        elif key == ord('s'):
            out_snap = f"out/simulation_snapshot_{int(time.time())}.jpg"
            cv2.imwrite(out_snap, canvas)
            print(f"📸 [SNAPSHOT] Đã chụp ảnh mô phỏng lưu tại: {out_snap}")
        elif key == ord('r'):
            vcam.set(cv2.CAP_PROP_POS_FRAMES, 0)
            detector.reset()
            print("[INFO] Đã tua lại từ đầu video.")

    vcam.release()
    if writer is not None:
        writer.release()
        print(f"🎬 Video mô phỏng đã lưu tại: {os.path.abspath(args.save_video)}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

