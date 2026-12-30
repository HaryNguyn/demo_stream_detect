# Cài đặt và vận hành

Chạy lệnh từ thư mục chứa `app.py`. Cần Python 3.12 và trọng số trong `models/`. Với nguồn stream, cài FFmpeg vào `PATH`; nguồn trang web được hỗ trợ dùng yt-dlp và có thể cần Node.js.

## 1. Cài đặt và chạy web

PowerShell:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env  # Chỉ chạy nếu chưa có .env
```

Web tự tạo tệp SQLite `runtime/events.sqlite3`. Đổi vị trí bằng `VDTC_DB_PATH` trong `.env`; đường dẫn tương đối tính từ thư mục dự án. Ảnh bằng chứng vẫn lưu ở `runtime/images/` (đổi bằng `VDTC_IMAGE_ROOT`). Khi chuyển từ MariaDB, tệp SQLite mới bắt đầu rỗng; dữ liệu cũ không tự chuyển.

```powershell
.\.venv312\Scripts\python.exe app.py
```

Mở <http://127.0.0.1:8000>. Thêm `--port 8001` nếu cổng bị chiếm; tắt máy chủ bằng `Ctrl+C`. Trên Linux/macOS, dùng `python3.12` để tạo venv và `.venv312/bin/python` để chạy.

## 2. Nhận diện trên web

1. Chọn cấu hình phân tích trước khi nhập video MP4/AVI/MOV/MKV. Có thể chọn nhiều file; chọn file chưa chạy gì, bấm **Phân tích video** thì hệ thống mới tải lên rồi quét nền đến hết mỗi file. Có thể xem lại video sau khi quét.
2. Nếu dùng camera IP hoặc URL stream, bấm **Cấu hình camera** (trang `/camera`). Chọn **IP camera** để điền IP, tài khoản, mật khẩu, mẫu Hikvision/Dahua, kênh và luồng; hoặc chọn **URL stream** cho URL RTSP/HTTP hay trang được yt-dlp hỗ trợ. Camera IP phải dùng URL luồng video, không dùng trang quản trị HTML. Bấm **Lưu và mở trang nhận diện**: trang nhận diện video hiện khung **Nguồn camera** với camera đã chọn, kèm nút **Bỏ chọn camera**. Trang camera điền sẵn `IP_CAM_URL` hoặc các trường `IP_CAM_*` trong `.env` theo [mẫu](../.env.example). Mật khẩu chỉ nằm trong tab trình duyệt (sessionStorage), mất khi đóng tab và không ghi vào `.env`; không chia sẻ URL có chứa mật khẩu.
3. Giữ model mặc định hoặc chọn **Pipeline YAML** (ví dụ `configs/vietnam-ocr.yaml`), lúc đó các ô model thủ công không được dùng. Ngưỡng **detector biển** (`plate_confidence`, mặc định `0.5`) độc lập với ngưỡng detector xe (`detector_confidence`); giảm ngưỡng biển để giữ lại box có điểm thấp hơn, nhưng các ứng viên OCR có định dạng lạ vẫn cần xác nhận. Đường dẫn trọng số trong YAML tương đối với file YAML; đường dẫn nhập trên UI là đường dẫn của máy chủ, tương đối với thư mục chạy lệnh.
4. Nếu cần ROI, chọn trên giao diện hoặc cung cấp JSON như `{"points":[[0.1,0.2],[0.9,0.2],[0.9,0.8],[0.1,0.8]]}`. Tọa độ chuẩn hóa từ 0 đến 1; ROI chỉ định trên web ghi đè ROI trong YAML.
5. Bấm **Phân tích video** (cả với file lẫn URL/camera). Ô giới hạn chỉ hiện khi nhập nguồn URL/camera, mặc định 60 giây; `0` xử lý tới hết hoặc tới khi bấm **Stop**. Tốc độ mặc định là **Nhanh nhất**: với file lấy 1 trong mỗi 4 khung hình (detector 416 px); với thời gian thực/camera dùng cùng giới hạn tải theo CPU như **Tự động**. **Tự động** chọn theo CPU đo lúc khởi động (máy yếu cũng lấy 1/4 khung, máy trung bình 1/3). Sau khi tải video lên, đóng tab không dừng phiên. **Stop** chờ bước hiện tại kết thúc, chốt track đang có và bỏ qua các nguồn còn lại.

Trang chính hiển thị khung hình, tiến độ, thông tin OCR và lịch sử có ảnh bằng chứng. Box xe và biển số do trình duyệt vẽ. Với camera, máy chủ gửi khung hình sạch qua `/api/live` kèm box của lần phân tích AI mới nhất, trình duyệt dời box theo chuyển động của xe giữa hai lần phân tích. Với video tệp ở chế độ realtime, chỉ có một trình phát: video tự phát ngay, chậm hơn phần phân tích khoảng 2 giây, và có thể tạm dừng hoặc tua bất cứ lúc nào; nếu máy bận khiến phân tích chậm hơn video, trình phát tự chạy chậm lại (0,5–0,85x) khi sắp đuổi kịp, để luôn có box. Với camera và chế độ realtime, việc tìm biển, nhận hãng và OCR chạy ở luồng riêng, nên việc bám xe không phải chờ đọc biển (box cập nhật mỗi khung hình nguồn thay vì đứng yên 0,5–1,5 giây mỗi lần đọc biển); chế độ quét file vẫn xử lý tuần tự. Với video tệp, box của mọi khung đã phân tích được lưu lại (`/api/tracks`), nên khi phát lại hoặc tua, box hiện ngay mà không chạy lại model; box hiện cả khi đang phát lẫn khi tạm dừng. Đoạn chưa được phân tích (ví dụ khi phát vượt quá chỗ phân tích realtime đã tới) được trình duyệt gửi liên tục lên `/api/analyze-frame?format=boxes` trong lúc phát và lúc dừng, khoảng 3 khung/giây, và giữ lại để tua về. Trong lúc máy chủ còn đang phân tích tệp, khi đang phát trình duyệt chỉ hỏi cho đoạn đã tua vượt lên trước phần phân tích (khi tạm dừng thì vẫn hỏi ngay khung đang dừng), vì mỗi lần hỏi chạy model trên cùng CPU và làm phần phân tích bỏ thêm khung. Ở chế độ Tự động trên máy tầm trung/mạnh, detector xe luôn chạy 640 px: ở 416 px YOLO11n bỏ sót xe ở gần chiếm gần hết khung hình. Trước khi chạy realtime, detector được chạy thử một lần để vài giây đầu video không bị bỏ qua lúc nạp model. Khi box xe cắt ngang biển (biển chạm mép ảnh xe), hệ thống tìm lại biển trên ảnh xe cắt rộng hơn từ khung gốc; nếu vẫn bị cắt (ví dụ biển còn nằm ngoài khung hình lúc xe vừa vào), ảnh được giữ làm bằng chứng nhưng không đọc OCR, để biển 2 dòng không bị đọc thiếu dòng trên (ví dụ `29H94552` thành `94552`). Điểm chất lượng ảnh biển chấp nhận cả tỉ lệ khoảng 1,5 của biển 2 dòng. Ở chế độ Tự động trên máy tầm trung/mạnh, biển được thử đọc mỗi 0,4 giây để xe đi nhanh qua cổng vẫn đủ 2 lần đọc. Có thể tải tối đa 200 sự kiện gần nhất qua CSV. Các API chính: `/api/status`, `/api/frame`, `/api/stream`, `/api/live`, `/api/tracks`, `/api/events`, `/api/events.csv`; `/api/analyze` và `/api/stop` nhận `POST`.

Đồng hồ tính từ lúc máy chủ bắt đầu xử lý, sau khi tải file lên. Khi quét file, UI hiện tốc độ theo khung hình nguồn mỗi giây và thời gian còn lại ước tính cho file hiện tại. Số liệu từng file được nối vào `runtime/read_logs/video_scans.jsonl`; `effective_fps` tính cả đọc video và AI, còn `analyzed_frames` là số khung thật sự đưa vào AI.

Để thử ảnh, mở <http://127.0.0.1:8000/plate> và chọn ảnh hoặc thư mục (JPG/JPEG/PNG/BMP/WebP). Ảnh chạy lần lượt; dừng hàng đợi ảnh không ảnh hưởng phiên video. Nếu quét toàn cảnh bỏ sót biển, hệ thống thử quét bốn vùng ảnh chồng lấp ở độ phân giải cao hơn. Dự đoán từ lượt quét dự phòng hoặc OCR chưa đạt ngưỡng sẽ hiện ở bộ lọc **Cần xác nhận**; đối chiếu ảnh gốc rồi xác nhận/sửa biển hoặc đánh dấu không đọc được. Ảnh chưa xác nhận vẫn nằm trong tập ảnh tải xuống; kết quả thống kê chỉ cập nhật sau khi xử lý xác nhận.

Trang <http://127.0.0.1:8000/dashboard> thống kê tỉ lệ đọc, tỉ lệ chính xác, độ tin cậy và tốc độ đọc. Phần ảnh lấy một lượt chạy trong `runtime/read_logs/<run_id>.jsonl`; tải Excel có cột PLATE_NUMBER cùng FILENAME hoặc TICKET_ID (ảnh tên `<TICKET_ID>_....jpg`) để chấm, nhãn lưu cạnh log thành `<run_id>.truth.json`. Lượt chạy ảnh cũ không lưu chuỗi biển nên không chấm được. Phần video chọn theo nguồn; tải đáp án Excel (PLATE_NUMBER, tùy chọn TIME_STAMP_IN, ví dụ file xuất làn thu phí) để so danh sách biển: trùng là đúng, lệch tối đa 2 ký tự là đọc sai, còn lại là ngoài đáp án hoặc bị sót. Đáp án lưu ở `runtime/read_logs/video_truth.json`.

## 3. CLI và Docker

Ví dụ chạy với video có sẵn; thay `--source` bằng đường dẫn thật. Thư mục `--output` phải chưa tồn tại. Thêm `--roi-file` nếu cần ghi đè ROI trong YAML.

```powershell
.\.venv312\Scripts\python.exe -m vehicle_ai run `
  --config configs/vietnam-ocr.yaml --source data/raw/cam01.mp4 `
  --source-id video-001 --camera CAM-01 --output runtime/runs/demo-001
```

Docker CPU: chuẩn bị `.env`, rồi chạy `docker compose --profile ui up -d --build ui`. Service `ui` mount `models/`, `configs/` và `runtime/`; tệp SQLite và ảnh bằng chứng nằm trong `runtime/` trên máy chủ.

## 4. Xử lý lỗi nhanh

- **SQLite không mở được tệp:** kiểm tra `VDTC_DB_PATH` và quyền ghi thư mục chứa database.
- **Không mở được stream:** kiểm tra FFmpeg và thử URL luồng bằng trình phát; tránh URL trang quản trị.
- **Không thấy biển hoặc hãng:** kiểm tra trọng số, ROI, ngưỡng kích thước và phần chẩn đoán. Xe không đọc được biển không hiện trong danh sách mặc định.
- **Có sự kiện nhưng ảnh trả 404:** kiểm tra `VDTC_IMAGE_ROOT` và file trên đĩa. Xóa ảnh không xóa sự kiện trong database.
