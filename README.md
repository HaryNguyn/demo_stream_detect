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
src/vehicle_ai/        Package chính, chia theo tầng (xem bên dưới)
configs/              Cấu hình pipeline và lớp nhãn
models/               Trọng số và thông tin nguồn
data/                 Video, ảnh, nhãn đã duyệt, ROI
runtime/              Ảnh bằng chứng, báo cáo đánh giá và kết quả chạy (không nằm trong git)
scripts/, tests/      Công cụ kiểm tra và kiểm thử
docs/                 Hướng dẫn và báo cáo
```

`src/vehicle_ai/` chia theo tầng. Tầng trên được import tầng dưới, không làm ngược lại:

```text
Tầng 4  web/           Flask: API, tác vụ nền, Stop, CSV (app.py) và giao diện static/
        cli/           Lệnh vehicle-ai (main.py)
Tầng 3  events/        Gộp track cùng biển (recorder.py), ghi ảnh bằng chứng (evidence_files.py)
        persistence/   SQLite cho web (sqlite.py), JSONL cho CLI (experiment.py)
Tầng 2  video/         Đọc nguồn và điều phối: capture, ip_camera, playback, session, pipeline
        image/         Nhận diện biển trên ảnh tĩnh cho trang /plate (plate_reader.py)
Tầng 1  recognition/   Model AI: inference, overlay, ocr, crnn, loader
Tầng 0  core/          Nghiệp vụ thuần: domain, consensus, aggregation, plate_format, roi, quality, evidence
        setting/       Cấu hình và môi trường: settings, config, hardware, read_log
Offline ml/            Dữ liệu, huấn luyện, đánh giá, đo đạc: datasets, training, evaluation, ...
```

Các checkout `third_party` và archive bên ngoài đã được xóa; thông tin nguồn
vẫn được lưu trong [tổng quan dự án](docs/TONG_QUAN.md#giới-hạn-và-nguồn-tham-khảo).

## Build và đóng gói

Chọn **ZIP** để chạy ứng dụng trên máy Windows không cài Python, **wheel** để cài vào môi trường Python, hoặc **Docker** để chạy web trong container CPU. Chạy các lệnh dưới đây từ thư mục chứa `build.ps1` và `compose.yaml`.

### Bản Windows: ZIP chứa `VehicleAI.exe`

Máy build cần Windows, PowerShell và Python 3.12. Kiểm tra `models/` có đủ trọng số ở mục **Model và dữ liệu** trước khi đóng gói: script sao chép các file hiện có vào bản ZIP.

```powershell
if (!(Test-Path .\.venv312\Scripts\python.exe)) { py -3.12 -m venv .venv312 }
.\build.ps1
```

Script cài các thư viện và PyInstaller vào `.venv312`. Khi thấy `Created dist\VehicleAI.zip`, dùng **`dist\VehicleAI.zip`** để chuyển sang máy đích.

Mỗi lần build, script chạy chính `VehicleAI.exe --check-build` trước khi tạo ZIP: kiểm tra phép toán `torchvision::nms` và xác nhận Windows đã áp dụng thiết lập không giảm tốc CPU cho tiến trình server. Bản `.exe` tự áp dụng thiết lập này mỗi lần khởi động; không cần đổi chế độ nguồn của máy. Để cập nhật, giải nén ZIP mới vào thư mục riêng; bản server đang chạy vẫn dùng mã cũ cho đến khi bạn khởi chạy bản mới.

1. Giải nén **toàn bộ ZIP** vào thư mục có quyền ghi. Giữ `VehicleAI.exe` cùng các thư mục thư viện, `models/` và `configs/` đi kèm.
2. Nếu cần cấu hình riêng, đặt `.env` cạnh `VehicleAI.exe`. Nếu dùng nguồn stream, cài FFmpeg trên máy đích và thêm vào `PATH`.
3. Chạy `VehicleAI\VehicleAI.exe`, giữ cửa sổ chương trình mở và truy cập <http://127.0.0.1:8000>. Kiểm tra trạng thái tại <http://127.0.0.1:8000/api/status>. Nhấn `Ctrl+C` trong cửa sổ chương trình để dừng.

### Bản Windows một file: `VehicleAI_Setup.exe`

```powershell
.\build.ps1 -Portable
```

Ngoài ZIP, script tạo **`dist\VehicleAI_Setup.exe`**: thư mục ứng dụng được nhúng vào một launcher nhỏ (`packaging\launcher.cs`, biên dịch bằng `csc.exe` có sẵn trong .NET Framework 4 của Windows; không cần cài thêm gì).

- Lần đầu bấm, launcher cài vào `%LOCALAPPDATA%\VehicleAI` (không cần quyền admin), tạo lối tắt **Vehicle AI** trên Desktop, rồi mở ứng dụng. Trình duyệt tự mở <http://127.0.0.1:8000> khi server sẵn sàng; cửa sổ console hiện log server trực tiếp như khi chạy `VehicleAI.exe`; đóng cửa sổ (hoặc `Ctrl+C`) là dừng ứng dụng.
- Những lần sau mở ngay. Bản Setup mới hơn tự cập nhật: giữ nguyên `runtime\` (database, ảnh bằng chứng, log) và `.env`. Hãy đóng Vehicle AI đang chạy trước khi cập nhật.
- Đặt `.env` riêng vào `%LOCALAPPDATA%\VehicleAI\.env`. Gỡ cài đặt: xóa thư mục đó và lối tắt (xóa cả dữ liệu).
- Bản chưa ký số: lần đầu Windows SmartScreen có thể cảnh báo, chọn **More info → Run anyway**.

### Gói Python: wheel (`.whl`)

Trên Windows, script dùng `.venv312` nếu có, nếu không sẽ gọi `py -3.12`:

```powershell
.\build.ps1 -Wheel
```

Trên Linux/macOS, chạy lệnh tương đương:

```sh
python3.12 -m pip wheel --no-deps --wheel-dir dist .
```

File `.whl` trong `dist/` chứa package `vehicle_ai`, giao diện web và lệnh `vehicle-ai`. Trong môi trường Python 3.12 đích, chạy `python -m pip install "<đường-dẫn-tới-file.whl>"` rồi kiểm tra bằng `vehicle-ai --help`. Pip cài các thư viện phụ thuộc; cần cung cấp `models/`, `configs/` và dữ liệu riêng khi chạy nhận diện.

### Docker CPU: build và chạy web

Cần Docker có lệnh `docker compose`. Trong PowerShell, tạo `.env` nếu chưa có, sau đó build image và khởi động dịch vụ `ui`:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
docker compose --profile ui up --build -d ui
docker compose --profile ui ps
```

Khi `ui` báo `healthy`, mở <http://127.0.0.1:8000>. Dịch vụ đọc `models/` và `configs/` từ máy chủ; SQLite và ảnh bằng chứng được ghi vào `runtime/`. Nếu dịch vụ không khởi động, xem log bằng `docker compose --profile ui logs ui`. Để dừng, chạy `docker compose --profile ui down`.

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
