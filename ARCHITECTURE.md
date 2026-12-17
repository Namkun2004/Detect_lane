# Kiến Trúc Hệ Thống Line Follow

Tài liệu mô tả chi tiết kiến trúc mô-đun, luồng dữ liệu (data flow) và chức năng của từng thành phần trong hệ thống thị giác máy tính nhận diện và bám vạch kẻ đường (**Line Following Pipeline**).

---

## Sơ đồ luồng xử lý (Pipeline Architecture)

```mermaid
flowchart TD
    A["Camera / Video Frame"] --> B["preprocess.py<br/>(Cắt ROI, Gray, Blur, CLAHE)"]
    B --> C["segment.py<br/>(Otsu / Adaptive / HSV + Morphology)"]
    C --> D["locate.py<br/>(Contour Filtering & Moments)"]
    D --> E["detector.py<br/>(LineDetector: cx, cy, error, FPS)"]
    E --> F["debug.py<br/>(draw_overlay & stack_views)"]
    F --> G["run_video.py<br/>(Ghi Video MP4 & Ghi CSV)"]
    G --> H["evaluate.py<br/>(Thống kê MAE/RMSE & Vẽ biểu đồ)"]
```

---

## Chi tiết chức năng từng mô-đun

### 1. [config.py](file:///home/nam/Line_Follow/config.py)
* **Vai trò:** Quản lý tập trung toàn bộ siêu tham số (hyperparameters) của hệ thống.
* **Thành phần chính:**
  * **Dataclass `Params`:**
    * **ROI:** Tỷ lệ cắt vùng quan tâm (`roi_top`, `roi_bottom`, `roi_left`, `roi_right`).
    * **Tiền xử lý:** Kích thước kernel làm mịn (`blur_ksize`), bật/tắt cân bằng tương phản thích nghi (`clahe`), tùy chọn resize ảnh (`resize_width`, `resize_height`).
    * **Phân đoạn:** Thuật toán áp dụng (`segment_method`: `"otsu"`, `"adaptive"`, `"hsv"`), cờ đảo màu `invert_binary` (line sáng trên nền tối hoặc ngược lại), dải màu HSV và ngưỡng adaptive (`adaptive_block_size`, `adaptive_c`).
    * **Hình thái học:** Cấu hình phép toán Morphology (`morph_open`, `morph_close`, `morph_ksize`).
    * **Định vị & Theo vết:** Ngưỡng diện tích contour (`min_contour_area`, `max_contour_area`), độ dịch chuyển tối đa (`max_dx`) để tracking mượt mà.
  * Hỗ trợ lưu và nạp cấu hình qua file JSON (`save_json`, `load_json`).

---

### 2. [preprocess.py](file:///home/nam/Line_Follow/preprocess.py)
* **Vai trò:** Tiền xử lý dữ liệu ảnh thô trước khi đưa vào phân đoạn.
* **Hàm chính:** `preprocess(frame, p)`
* **Đầu vào:** `frame` (ảnh BGR gốc từ camera/video) và đối tượng tham số `p` (`Params`).
* **Nhiệm vụ:**
  * Cắt lấy vùng quan tâm (ROI) dựa trên tỷ lệ cấu hình, loại bỏ các vùng nhiễu bên ngoài (trần nhà, chướng ngại vật phía xa).
  * Chuyển đổi vùng ROI sang ảnh mức xám (Grayscale).
  * Áp dụng cân bằng sáng CLAHE (nếu bật) và Gaussian Blur để khử nhiễu hạt của camera.
* **Đầu ra:** Cặp ảnh `(roi_bgr, gray)`.

---

### 3. [segment.py](file:///home/nam/Line_Follow/segment.py)
* **Vai trò:** Phân tách vạch kẻ đường (line) ra khỏi nền để tạo ảnh nhị phân (Binary Mask).
* **Thành phần chính:**
  * `segment_otsu`: Phân đoạn tự động tìm ngưỡng tối ưu bằng thuật toán Otsu.
  * `segment_adaptive`: Phân đoạn ngưỡng thích nghi theo từng vùng cục bộ (rất tốt khi môi trường có độ sáng/bóng đổ không đồng đều).
  * `segment_hsv`: Phân đoạn lọc theo không gian màu HSV (phù hợp khi line có màu đặc trưng: đen, đỏ, vàng,...).
  * `apply_morphology`: Thực hiện mở (Open) để xóa chấm nhiễu nhỏ và đóng (Close) để liền mạch các lỗ khuyết trên line.
  * Từ điển tra cứu `SEGMENTERS` giúp chuyển đổi giải thuật linh hoạt lúc runtime.

---

### 4. [locate.py](file:///home/nam/Line_Follow/locate.py)
* **Vai trò:** Trích xuất toạ độ trọng tâm line từ ảnh nhị phân.
* **Hàm chính:** `find_line(mask, p, prev_cx)`
* **Đầu vào:** `mask` nhị phân của ROI, đối tượng cấu hình `p`, và vị trí tâm frame trước `prev_cx`.
* **Nhiệm vụ:**
  * Tìm tất cả các đường bao liên thông (`cv2.findContours`) và lọc theo diện tích hợp lệ (`min_contour_area` đến `max_contour_area`).
  * Tính toán trọng tâm $(c_x, c_y)$ thông qua mô-men không gian (`cv2.moments`).
  * Duy trì tính liên tục (temporal tracking continuity): Ưu tiên contour gần nhất với `prev_cx` (trong phạm vi `max_dx`), nếu không có lịch sử thì chọn contour lớn nhất.
* **Đầu ra:** Toạ độ `(cx, cy)` trong ROI, hoặc `None` nếu mất dấu vạch.

---

### 5. [detector.py](file:///home/nam/Line_Follow/detector.py)
* **Vai trò:** Trái tim của pipeline — điều phối toàn bộ chuỗi xử lý và đóng gói kết quả.
* **Thành phần chính:**
  * **Dataclass `Result`:** Lưu trạng thái từng frame (vị trí tâm local/global, độ lệch sai số `error`, `fps`, cờ `detected`, các layer ảnh trung gian).
  * **Lớp `LineDetector`:**
    * Phương thức `process(frame)`: Kết nối tuần tự **Preprocess** $\rightarrow$ **Segment** $\rightarrow$ **Locate**, sau đó tính sai số lái so với điểm mục tiêu:
      $$\text{error} = c_x - \text{target\_cx}$$
      và đo FPS thời gian thực.
    * Phương thức `reset()`: Xóa bộ nhớ tracking khi chuyển video hoặc reset xe.

---

### 6. [debug.py](file:///home/nam/Line_Follow/debug.py)
* **Vai trò:** Trực quan hóa và hỗ trợ gỡ lỗi trực tiếp bằng đồ họa.
* **Hàm chính:**
  * `draw_overlay(frame, result, p)`: Vẽ hộp giới hạn ROI, vạch chuẩn trung tâm, chấm tròn tâm line, mũi tên hiển thị hướng lệch sai số, và bảng HUD (FPS, Frame ID, trạng thái TRACKING/LOST LINE).
  * `stack_views(result, overlay, layout)`: Ghép 4 màn hình con thành lưới 2x2 gồm: Full Overlay, ROI BGR, Grayscale và Binary Mask kèm nhãn tên.

---

### 7. [run_video.py](file:///home/nam/Line_Follow/run_video.py)
* **Vai trò:** Điểm thực thi chính (CLI entrypoint) để chạy thử nghiệm trên tệp video hoặc webcam.
* **Nhiệm vụ:**
  * Đọc luồng video hoặc camera bằng OpenCV.
  * Gọi `LineDetector.process` theo từng frame.
  * Xuất video thành phẩm kèm overlay visual ra file MP4.
  * Ghi nhật ký từng frame ra file CSV (`metrics.csv`) gồm: toạ độ, cờ bắt line, độ lệch sai số và FPS để phân tích về sau.

---

### 8. [evaluate.py](file:///home/nam/Line_Follow/evaluate.py)
* **Vai trò:** Phân tích định lượng và đánh giá chất lượng thuật toán sau khi chạy.
* **Nhiệm vụ:**
  * Đọc dữ liệu từ file CSV tạo bởi `run_video.py`.
  * Tính toán các chỉ số thống kê điều khiển:
    * Tỷ lệ nhận diện line thành công (%) và số frame mất line.
    * Sai số tuyệt đối trung bình (MAE - Mean Absolute Error).
    * Căn bậc hai sai số toàn phương (RMSE - Root Mean Square Error).
    * Độ lệch chuẩn sai số và độ lệch cực đại.
    * Tốc độ xử lý khung hình trung bình (FPS).
  * Vẽ và xuất biểu đồ kỹ thuật (`out/evaluation_plot.png`) gồm: tiến trình sai số theo thời gian, phân bố histogram lỗi, và biểu đồ dao động FPS.

---

### 9. [tools/make_track.py](file:///home/nam/Line_Follow/tools/make_track.py)
* **Vai trò:** Tiện ích sinh dữ liệu giả lập (synthetic data generator) khi chưa có camera thực tế.
* **Nhiệm vụ:**
  * Vẽ track mẫu tổng quan dạng elip/khép kín lưu vào ảnh `data/track_map.png`.
  * Mô phỏng chuyển động của xe qua các đoạn đường thẳng, khúc cua chữ S, độ cong động và sinh video góc nhìn camera (`data/sample_track.mp4`) để test pipeline ngay lập tức.

---

### 10. Các thư mục phụ trợ & Test
* **`data/`**: Chứa video và hình ảnh đầu vào (như `sample_track.mp4`, `track_map.png`).
* **`out/`**: Lưu trữ toàn bộ kết quả xuất ra (video demo `output.mp4`, bảng dữ liệu `metrics.csv`, biểu đồ `evaluation_plot.png`).
* **`tests/`** (chứa [tests/test_pipeline.py](file:///home/nam/Line_Follow/tests/test_pipeline.py)): Chứa bộ unit test kiểm thử tự động toàn diện: serialize cấu hình, tiền xử lý, các giải thuật phân đoạn, định vị trọng tâm và các hàm vẽ overlay.
