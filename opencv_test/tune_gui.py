"""Công cụ tương tác (GUI) căn chỉnh tham số OpenCV trực quan trên video/camera thực tế.

Cách sử dụng:
    python opencv_test/tune_gui.py --input data/sample_track.mp4
    python opencv_test/tune_gui.py --input data/my_real_video.mp4 --save config_real.json
    python opencv_test/tune_gui.py --camera 0

Phím tắt:
    SPACE : Tạm dừng / Tiếp tục chạy video
    'a' / 'd' : Lùi 1 frame / Tiến 1 frame (khi đang Pause)
    's' : Lưu cấu hình hiện tại vào file JSON
    'r' : Reset về tham số mặc định
    'q' / ESC : Thoát chương trình
"""

import argparse
import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Thêm thư mục gốc vào sys.path để import các module của dự án
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import Params
from preprocess import preprocess
from segment import SEGMENTERS, apply_morphology
from locate import find_line


def parse_args():
    parser = argparse.ArgumentParser(description="GUI Căn chỉnh tham số dò line OpenCV trực quan.")
    parser.add_argument("--input", "-i", type=str, default="data/sample_track.mp4",
                        help="Đường dẫn file video cần căn chỉnh (mặc định: data/sample_track.mp4)")
    parser.add_argument("--camera", "-cam", type=int, default=None,
                        help="ID camera/webcam kết nối qua USB (ví dụ: 0, 1)")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Nạp cấu hình JSON có sẵn (nếu có)")
    parser.add_argument("--save", "-s", type=str, default="config_real.json",
                        help="Đường dẫn lưu file JSON cấu hình (mặc định: config_real.json)")
    return parser.parse_args()


# Callback rỗng cho Trackbar của OpenCV
def nothing(x):
    pass


def main():
    args = parse_args()

    # 1. Khởi tạo tham số
    if args.config and os.path.exists(args.config):
        params = Params.load_json(args.config)
        print(f"[INFO] Đã nạp cấu hình từ: {args.config}")
    else:
        params = Params()

    # 2. Mở nguồn video hoặc camera
    source = args.camera if args.camera is not None else args.input
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Không thể mở nguồn video/camera: {source}", file=sys.stderr)
        print("👉 Vui lòng kiểm tra lại đường dẫn file hoặc quyền truy cập camera.", file=sys.stderr)
        sys.exit(1)

    window_ctrl = "1. Dieu khien tham so (Tuner)"
    window_view = "2. Truc quan hoa (Left: ROI + Tracking | Right: Binary Mask)"

    cv2.namedWindow(window_ctrl, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_ctrl, 500, 700)

    cv2.namedWindow(window_view, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_view, 1000, 480)

    # 3. Tạo Trackbars trên cửa sổ điều khiển
    # Phương pháp: 0: Otsu, 1: Adaptive, 2: HSV
    method_idx = {"otsu": 0, "adaptive": 1, "hsv": 2}.get(params.segment_method, 0)
    cv2.createTrackbar("Method (0:Otsu,1:Adp,2:HSV)", window_ctrl, method_idx, 2, nothing)
    cv2.createTrackbar("Invert Binary (0/1)", window_ctrl, 1 if params.invert_binary else 0, 1, nothing)

    # ROI (%)
    cv2.createTrackbar("ROI Top (%)", window_ctrl, int(params.roi_top * 100), 100, nothing)
    cv2.createTrackbar("ROI Bottom (%)", window_ctrl, int(params.roi_bottom * 100), 100, nothing)
    cv2.createTrackbar("ROI Left (%)", window_ctrl, int(params.roi_left * 100), 100, nothing)
    cv2.createTrackbar("ROI Right (%)", window_ctrl, int(params.roi_right * 100), 100, nothing)

    # Preprocess
    blur_levels = [1, 3, 5, 7, 9, 11]
    blur_idx = blur_levels.index(params.blur_ksize) if params.blur_ksize in blur_levels else 2
    cv2.createTrackbar("Blur Ksize (1..11)", window_ctrl, blur_idx, len(blur_levels) - 1, nothing)
    cv2.createTrackbar("CLAHE (0/1)", window_ctrl, 1 if params.clahe else 0, 1, nothing)

    # Adaptive params
    cv2.createTrackbar("Adp BlockSize", window_ctrl, max(3, params.adaptive_block_size), 99, nothing)
    cv2.createTrackbar("Adp C", window_ctrl, params.adaptive_c, 40, nothing)

    # HSV params
    cv2.createTrackbar("HSV H Min", window_ctrl, params.hsv_lower[0], 180, nothing)
    cv2.createTrackbar("HSV H Max", window_ctrl, params.hsv_upper[0], 180, nothing)
    cv2.createTrackbar("HSV S Min", window_ctrl, params.hsv_lower[1], 255, nothing)
    cv2.createTrackbar("HSV S Max", window_ctrl, params.hsv_upper[1], 255, nothing)
    cv2.createTrackbar("HSV V Min", window_ctrl, params.hsv_lower[2], 255, nothing)
    cv2.createTrackbar("HSV V Max", window_ctrl, params.hsv_upper[2], 255, nothing)

    # Contour Area Filter
    cv2.createTrackbar("Min Area / 10", window_ctrl, int(params.min_contour_area // 10), 500, nothing)

    print("\n" + "=" * 60)
    print("      OPENCV LINE TRACKER - REAL-TIME TUNER TOOL")
    print("=" * 60)
    print("  [SPACE]     : Tạm dừng (Pause) / Chạy tiếp (Play)")
    print("  [a] / [d]   : Lùi 1 frame / Tiến 1 frame (khi Pause)")
    print("  [s]         : LƯU CẤU HÌNH VÀO FILE JSON")
    print("  [q] / [ESC] : Thoát chương trình")
    print("=" * 60 + "\n")

    paused = False
    current_frame = None
    prev_cx = None
    methods = ["otsu", "adaptive", "hsv"]

    while True:
        if not paused or current_frame is None:
            ret, frame = cap.read()
            if not ret:
                # Nếu hết video, tua lại từ đầu
                if args.camera is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret:
                    break
            current_frame = frame.copy()

        # 4. Đọc giá trị từ Trackbars
        m_idx = cv2.getTrackbarPos("Method (0:Otsu,1:Adp,2:HSV)", window_ctrl)
        params.segment_method = methods[m_idx]
        params.invert_binary = bool(cv2.getTrackbarPos("Invert Binary (0/1)", window_ctrl))

        top = cv2.getTrackbarPos("ROI Top (%)", window_ctrl) / 100.0
        bottom = cv2.getTrackbarPos("ROI Bottom (%)", window_ctrl) / 100.0
        left = cv2.getTrackbarPos("ROI Left (%)", window_ctrl) / 100.0
        right = cv2.getTrackbarPos("ROI Right (%)", window_ctrl) / 100.0

        # Ràng buộc hợp lệ
        if bottom <= top:
            bottom = min(1.0, top + 0.05)
        if right <= left:
            right = min(1.0, left + 0.05)

        params.roi_top = top
        params.roi_bottom = bottom
        params.roi_left = left
        params.roi_right = right

        b_idx = cv2.getTrackbarPos("Blur Ksize (1..11)", window_ctrl)
        params.blur_ksize = blur_levels[b_idx]
        params.clahe = bool(cv2.getTrackbarPos("CLAHE (0/1)", window_ctrl))

        blk = cv2.getTrackbarPos("Adp BlockSize", window_ctrl)
        if blk % 2 == 0:
            blk += 1
        params.adaptive_block_size = max(3, blk)
        params.adaptive_c = cv2.getTrackbarPos("Adp C", window_ctrl)

        h_min = cv2.getTrackbarPos("HSV H Min", window_ctrl)
        h_max = cv2.getTrackbarPos("HSV H Max", window_ctrl)
        s_min = cv2.getTrackbarPos("HSV S Min", window_ctrl)
        s_max = cv2.getTrackbarPos("HSV S Max", window_ctrl)
        v_min = cv2.getTrackbarPos("HSV V Min", window_ctrl)
        v_max = cv2.getTrackbarPos("HSV V Max", window_ctrl)
        params.hsv_lower = (h_min, s_min, v_min)
        params.hsv_upper = (h_max, s_max, v_max)

        params.min_contour_area = float(cv2.getTrackbarPos("Min Area / 10", window_ctrl) * 10)

        # 5. Thực hiện Pipeline xử lý trên frame
        work_frame = current_frame.copy()
        roi_bgr, gray = preprocess(work_frame, params)

        segmenter = SEGMENTERS.get(params.segment_method, SEGMENTERS["otsu"])
        mask = segmenter(gray, roi_bgr, params)

        coords = find_line(mask, params, prev_cx)

        # 6. Vẽ trực quan hóa trên ROI và Mask
        roi_vis = roi_bgr.copy()
        h_roi, w_roi = roi_vis.shape[:2]
        target_x = int(w_roi / 2)

        # Vẽ vạch tâm mục tiêu (màu cam nhạt)
        cv2.line(roi_vis, (target_x, 0), (target_x, h_roi), (0, 165, 255), 1, cv2.LINE_AA)

        status_text = "LOST LINE"
        status_color = (0, 0, 255)

        if coords is not None:
            cx, cy = coords
            prev_cx = cx
            icx, icy = int(round(cx)), int(round(cy))
            status_text = f"TRACKING (cx={icx}, err={icx - target_x:+d})"
            status_color = (0, 255, 0)

            # Vẽ tâm phát hiện được
            cv2.circle(roi_vis, (icx, icy), 6, (0, 255, 0), -1)
            cv2.circle(roi_vis, (icx, icy), 10, (0, 0, 255), 2)
            cv2.line(roi_vis, (target_x, icy), (icx, icy), (0, 255, 255), 2)
        else:
            prev_cx = None

        # Ghi chú lên ROI view
        cv2.putText(roi_vis, f"Method: {params.segment_method.upper()}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(roi_vis, status_text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Tạo ảnh hiển thị cho Mask nhị phân (chuyển sang BGR để ghép)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.putText(mask_bgr, "BINARY MASK", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Resize cả hai về cùng chiều cao để ghép ngang
        disp_h = 360
        scale_roi = disp_h / h_roi
        disp_roi = cv2.resize(roi_vis, (int(w_roi * scale_roi), disp_h))
        disp_mask = cv2.resize(mask_bgr, (int(w_roi * scale_roi), disp_h))

        # Ghép 2 màn hình ngang
        combined_view = np.hstack([disp_roi, disp_mask])

        # Vẽ thanh hướng dẫn phím ở đáy
        hint_bar = np.zeros((40, combined_view.shape[1], 3), dtype=np.uint8)
        hint_msg = "[SPACE]: Pause | [S]: Save Config | [A/D]: Prev/Next Frame | [Q]: Quit"
        if paused:
            hint_msg = ">>> PAUSED <<< | " + hint_msg
        cv2.putText(hint_bar, hint_msg, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        final_view = np.vstack([combined_view, hint_bar])

        cv2.imshow(window_view, final_view)

        # 7. Xử lý phím bấm
        delay = 0 if paused else 30
        key = cv2.waitKey(delay) & 0xFF

        if key in (ord('q'), 27):  # 'q' hoặc ESC
            print("[INFO] Đã thoát chương trình.")
            break
        elif key == ord(' '):  # SPACE
            paused = not paused
            print(f"[INFO] Trạng thái: {'TẠM DỪNG (PAUSED)' if paused else 'ĐANG CHẠY (RUNNING)'}")
        elif key == ord('s'):  # Lưu cấu hình
            os.makedirs(os.path.dirname(os.path.abspath(args.save)) or ".", exist_ok=True)
            params.save_json(args.save)
            print(f"\n✅ [THÀNH CÔNG] Đã lưu bộ tham số vào: {os.path.abspath(args.save)}")
            print("👉 Bạn có thể dùng file này cho bài test: python opencv_test/run_real_test.py --config", args.save)
        elif key == ord('a') and paused:  # Lùi frame
            pos = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if ret:
                current_frame = frame.copy()
        elif key == ord('d') and paused:  # Tiến frame
            ret, frame = cap.read()
            if ret:
                current_frame = frame.copy()
        elif key == ord('r'):  # Reset
            params = Params()
            print("[INFO] Đã reset tham số về mặc định.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
