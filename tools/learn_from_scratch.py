"""Học bản chất thuật toán: Tự viết lại các thuật toán bằng NumPy thuần (Không dùng hàm có sẵn của OpenCV).

Mục tiêu: Giúp bạn hiểu chính xác từng phép toán bên trong:
1. Thuật toán Otsu Thresholding (Tự tìm ngưỡng tối ưu)
2. Thuật toán Moment tính trọng tâm (Centroid cx, cy)
"""

import numpy as np
import cv2


def otsu_from_scratch(gray: np.ndarray) -> int:
    """Tự hiện thực thuật toán Otsu bằng NumPy thuần.

    Bản chất toán học:
    Quét qua mọi ngưỡng T từ 0 đến 255. Ngưỡng tốt nhất là ngưỡng làm cho
    phương sai giữa 2 lớp (Between-Class Variance) đạt cực đại:
        sigma_B^2 = w0 * w1 * (mu0 - mu1)^2
    """
    # 1. Đếm biểu đồ tần suất mức xám (Histogram)
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total_pixels = gray.size

    # Chuẩn hóa về xác suất xuất hiện p(i)
    prob = hist / total_pixels

    best_thresh = 0
    max_variance = 0.0

    # Tính tổng giá trị xám trung bình toàn ảnh
    mu_total = np.sum(np.arange(256) * prob)

    # Quét qua tất cả các ngưỡng T có thể
    w0 = 0.0          # Trọng số nhóm nền (Background)
    sum0 = 0.0        # Tổng mức xám nhóm nền

    for t in range(256):
        w0 += prob[t]
        if w0 == 0:
            continue
        w1 = 1.0 - w0  # Trọng số nhóm vạch (Foreground)
        if w1 == 0:
            break

        sum0 += t * prob[t]
        mu0 = sum0 / w0                  # Trung bình xám nhóm nền
        mu1 = (mu_total - sum0) / w1     # Trung bình xám nhóm vạch

        # Công thức phương sai giữa 2 lớp của Otsu
        variance_between = w0 * w1 * ((mu0 - mu1) ** 2)

        if variance_between > max_variance:
            max_variance = variance_between
            best_thresh = t

    return best_thresh


def centroid_from_scratch(mask: np.ndarray):
    """Tự tính toạ độ trọng tâm cx, cy bằng công thức tích phân/tổng vật lý (Image Moments).

    Bản chất vật lý:
    Trọng tâm của một vật phẳng trong cơ học:
        cx = Tổng(x * khối_lượng) / Tổng(khối_lượng)
        cy = Tổng(y * khối_lượng) / Tổng(khối_lượng)
    Trong ảnh nhị phân: Khối lượng tại pixel (x, y) chính là giá trị 0 hoặc 1.
    """
    # Lấy toạ độ các pixel trắng (điểm thuộc vạch kẻ)
    # y_indices: hàng, x_indices: cột
    y_indices, x_indices = np.where(mask > 0)

    total_mass = len(x_indices)  # Tương đương M00 (diện tích / số pixel trắng)

    if total_mass == 0:
        return None

    # Tương đương M10 = sum(x) và M01 = sum(y)
    cx = float(np.sum(x_indices) / total_mass)
    cy = float(np.sum(y_indices) / total_mass)

    return cx, cy


def demo():
    print("=" * 65)
    print("      SO SÁNH THUẬT TOÁN TỰ VIẾT BẰNG TAY VS THƯ VIỆN OPENCV      ")
    print("=" * 65)

    # Tạo một ảnh mẫu giả lập có nền xám sáng (200) và một vạch tối (50)
    test_img = np.full((100, 100), 200, dtype=np.uint8)
    test_img[:, 40:60] = 50  # Vạch đen rộng 20px ở giữa x = 40..59

    # --- 1. SO SÁNH THUẬT TOÁN OTSU ---
    # Dùng hàm có sẵn của OpenCV
    cv_thresh, _ = cv2.threshold(test_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Dùng hàm tự viết từ bản chất toán
    my_thresh = otsu_from_scratch(test_img)

    print("\n[1] THUẬT TOÁN TÌM NGƯỠNG OTSU:")
    print(f"  * OpenCV cv2.threshold tìm được ngưỡng : {cv_thresh}")
    print(f"  * Thuật toán tự viết tìm được ngưỡng   : {my_thresh}")
    assert int(cv_thresh) == my_thresh, "Lỗi tính toán Otsu!"
    print("  => Kết quả TRÙNG KHỚP 100%! Bạn đã hiểu bản chất Otsu.")

    # --- 2. SO SÁNH TÍNH TRỌNG TÂM MOMENTS ---
    # Tạo mask nhị phân: vạch đen (<= ngưỡng) chuyển thành trắng (255)
    mask = (test_img <= my_thresh).astype(np.uint8) * 255

    # Dùng hàm có sẵn của OpenCV
    M = cv2.moments(mask)
    cv_cx = M["m10"] / M["m00"]
    cv_cy = M["m01"] / M["m00"]

    # Dùng hàm tự viết bằng công thức trọng tâm cơ học
    my_cx, my_cy = centroid_from_scratch(mask)

    print("\n[2] THUẬT TOÁN TÍNH TRỌNG TÂM VẠCH (CENTROID):")
    print(f"  * OpenCV cv2.moments:  cx = {cv_cx:.2f}, cy = {cv_cy:.2f}")
    print(f"  * Tự viết bằng NumPy:  cx = {my_cx:.2f}, cy = {my_cy:.2f}")
    assert abs(cv_cx - my_cx) < 1e-4, "Lỗi tính toán trọng tâm!"
    print("  => Kết quả TRÙNG KHỚP 100%! Trọng tâm vạch x nằm chính xác tại 49.5 (giữa 40 và 59).")
    print("=" * 65)


if __name__ == "__main__":
    demo()
