# Vehicle AI

Nhận diện xe, loại xe, biển số và logo từ video/camera thử nghiệm.
Gồm pipeline theo dõi xe, UI nhận diện web và CLI train, đánh giá.

## Chạy

Python 3.12, PowerShell tại thư mục dự án:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -e .
.\.venv312\Scripts\python.exe app.py
```

- Nhận diện: **http://127.0.0.1:8000**, giao diện HTML/CSS/JavaScript và API Flask. Xem [hướng dẫn vận hành](docs/VAN_HANH.md).
- Swagger UI: **http://127.0.0.1:8000/docs**. Mở `GET /api/status`, chọn **Try it out → Execute** để xem trạng thái. Để thử OCR, mở `POST /api/plate/recognize` và chọn ảnh ở trường `image`.
- CLI train và đánh giá: `.\.venv312\Scripts\python.exe -m vehicle_ai --help`.

Máy đã có môi trường thì bỏ bước tạo venv. Linux/macOS dùng `python3.12` và
`.venv312/bin/python`. FFmpeg cần nằm trong PATH cho nguồn stream; yt-dlp/Node.js
chỉ phục vụ nguồn trang web được hỗ trợ.

## Model và dữ liệu

Tất cả trọng số nằm trong `models/`:

| File | Nhiệm vụ |
|---|---|
| `vehicle/yolo11n.pt` | Phát hiện xe/loại xe |
| `plate/best_stripped.onnx` | Phát hiện biển số (mặc định, chạy ở 640px) |
| `ocr/ocr_model.onnx` + YAML | OCR biển Việt Nam (mặc định) |
| `logo/logo.pt` | Nhận diện 26 hãng xe |

Web mặc định dùng `ocr_model.onnx` cùng cấu hình ký tự `ocr_model.yaml`, `best_stripped.onnx` và
`logo.pt` 26 hãng; UI không còn lựa chọn OCR CCT cũ. Chế độ YAML dùng `configs/vietnam-ocr.yaml`.
`configs/baseline.yaml` vẫn dùng được cho pipeline baseline. Giữ bộ nhãn đã duyệt và báo cáo
trong `data/`, `runtime/evaluation/`, `docs/`.
CRNN riêng có công cụ train/export; chưa được chọn làm OCR mặc định.

## Cấu hình

- Chép `.env.example` thành `.env` nếu chưa có; giữ `.env` riêng của máy.
- SQLite tích hợp sẵn trong Python. Web tự tạo `runtime/events.sqlite3`; đổi đường dẫn bằng `VDTC_DB_PATH`.
- Ảnh bằng chứng: `runtime/images/`, đổi bằng `VDTC_IMAGE_ROOT`.
- ROI là file JSON `{"points": [[x,y], ...]}` với tọa độ chuẩn hóa 0–1; chọn ở UI
  nhận diện hoặc truyền `--roi-file` cho CLI. Danh sách kết quả và CSV chỉ trả xe
  có chuỗi biển số; xe chưa đọc được vẫn có trong nhật ký chẩn đoán.

Ví dụ baseline:

```powershell
.\.venv312\Scripts\python.exe -m vehicle_ai run `
  --config configs/baseline.yaml --source data/raw/dataset1.mp4 `
  --source-id dataset1 --camera CAM-01 --output runtime/runs/new-baseline
```

Output phải là thư mục mới. CLI lưu JSONL/ảnh độc lập với database của UI.

## Cấu trúc

```text
app.py                 Web nhận diện Flask, cổng 8000
src/vehicle_ai/web.py   API, tác vụ nền, Stop, xuất CSV
src/vehicle_ai/web_static/ HTML/CSS/JavaScript
src/vehicle_ai/        Core, web, database và công cụ dữ liệu/train/evaluation
configs/              Cấu hình pipeline và lớp nhãn
models/               Trọng số và thông tin nguồn
data/                 Video, ảnh, nhãn đã duyệt, ROI
runtime/              Ảnh bằng chứng, báo cáo đánh giá và kết quả chạy (không nằm trong git)
scripts/, tests/      Công cụ kiểm tra và kiểm thử
docs/                 Hướng dẫn và báo cáo
```

Các checkout `third_party` và archive bên ngoài đã được xóa; thông tin nguồn
vẫn được lưu trong [tổng quan dự án](docs/TONG_QUAN.md#giới-hạn-và-nguồn-tham-khảo).

## Build bản Windows (.zip chứa .exe)

Sau khi tạo `.venv312` theo mục **Chạy**, chạy `.\build.ps1` từ PowerShell.
Giải nén **toàn bộ** `dist\VehicleAI.zip` vào một thư mục có quyền ghi, chạy
`VehicleAI\VehicleAI.exe` rồi mở http://127.0.0.1:8000. Giữ cửa sổ chương trình
mở khi sử dụng; nhấn `Ctrl+C` để dừng. Bản ZIP gồm thư viện Python, giao diện,
`models/` và `configs/`; máy chạy không cần cài Python. Nguồn stream vẫn cần
FFmpeg trong PATH. Có thể đặt `.env` riêng cạnh file `.exe`.

## Build gói Python

Từ PowerShell trên Windows, chạy `.\build.ps1 -Wheel`. Script dùng `.venv312` nếu
có, hoặc Python 3.12 qua `py -3.12`. Trên Linux/macOS, chạy
`python3.12 -m pip wheel --no-deps --wheel-dir dist .`.

Kết quả là file `.whl` trong `dist/`, chứa package `vehicle_ai`, giao diện
web và lệnh `vehicle-ai`. Model, cấu hình trong `configs/` và dữ liệu được
quản lý riêng; các thư viện phụ thuộc được pip cài khi cài wheel.

## Docker CPU

```powershell
docker compose build
docker compose --profile ui up -d ui
```

Model/config/data mount riêng; `.env` không đóng vào image.
Mở http://127.0.0.1:8000 sau khi container khởi động.
Tệp SQLite được lưu trên máy chủ qua thư mục `runtime/` đã mount.

## Kiểm tra

```powershell
.\.venv312\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv312\Scripts\python.exe -m ruff check .
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

Đo hàng loạt theo số lượng ảnh và ma trận độ phân giải video:
[hướng dẫn đo](docs/PHAT_TRIEN_VA_DANH_GIA.md#3-đo-hiệu-năng-và-kiểm-thử).

## Phạm vi hiện tại

Mỗi nguồn có tracker riêng; mặc định chốt event sau 2 giây mất dấu hoặc cuối
nguồn. Một xe có thể tạo nhiều track. ROI lọc theo tâm bbox; `crop_vehicle_roi`
cho phép detector chạy trên hộp bao ROI. Chưa triển khai trigger, webhook/outbox
và đồng bộ thời gian camera.

- [Tổng quan và kiến trúc](docs/TONG_QUAN.md)
- [Cài đặt và vận hành](docs/VAN_HANH.md)
- [Phát triển và đánh giá AI](docs/PHAT_TRIEN_VA_DANH_GIA.md)
