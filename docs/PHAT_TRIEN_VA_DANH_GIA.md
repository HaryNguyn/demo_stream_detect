# Phát triển và đánh giá AI

Các lệnh PowerShell dưới đây chạy từ thư mục dự án sau khi [cài môi trường](VAN_HANH.md). Đổi các đường dẫn ví dụ theo dữ liệu thật; không dùng dữ liệu cá nhân chưa được phép. Dùng `& $python -m vehicle_ai <lệnh> --help` để xem đầy đủ tham số.

```powershell
$python = '.\.venv312\Scripts\python.exe'
```

## 1. Chuẩn bị dữ liệu và huấn luyện

1. Dùng `extract` để trích frame và tạo manifest chưa gán nhãn:
   ```powershell
   & $python -m vehicle_ai extract --video data/raw/cam01.mp4 `
     --group-id cam01_day01 --output data/annotation/cam01 --every-seconds 1
   ```
2. Gán nhãn bằng công cụ như CVAT/Label Studio và hoàn thiện CSV theo [mẫu manifest](../data/templates/manifest.csv). Với detector, gán box và lớp; với OCR, dùng crop biển và chuỗi ký tự đúng. Dùng `split --manifest ... --output ...` chia theo `group_id` (camera/clip/đợt quay), không chia các frame cùng nhóm vào các tập khác nhau. Giữ tập test riêng, không dùng để chọn ngưỡng hay model.
3. Chạy `validate-data --manifest ... --task detect --classes ...` hoặc `--task ocr` trước khi train. `build-yolo` chuyển manifest đã gán nhãn sang dataset YOLO nếu cần dùng riêng.

Ví dụ train detector xe từ manifest đã chia:

```powershell
& $python -m vehicle_ai train-detector --manifest data/vehicle/split.csv `
  --classes configs/classes_vehicle.yaml --weights models/vehicle/yolo11n.pt `
  --device cpu --output runtime/training/vehicle-001
```

Đổi manifest, lớp và trọng số khởi tạo để huấn luyện detector biển/logo. `train-ocr` huấn luyện CRNN riêng; đây không phải OCR mặc định. Dùng `export --engine detector` hoặc `--engine crnn` với `--weights` để xuất ONNX. Tạo bản cấu hình riêng từ `configs/candidate.example.yaml` để thử trọng số mới mà không thay baseline. Dùng `evaluate-detector` đo mAP trên dataset test và `evaluate-ocr` đo đọc ký tự; cả hai không thay cho đánh giá đầu cuối.

## 2. Gán nhãn chuẩn và đánh giá video

Mỗi dòng JSONL là một lượt xe vào/ra vùng đánh giá, kể cả xe khó hoặc không đọc được biển. Mẫu: [ground_truth.example.jsonl](../data/templates/ground_truth.example.jsonl).

```jsonl
{"event_id":"gt-001","source_id":"video-001","camera_id":"CAM-01","started_at_seconds":1.0,"ended_at_seconds":4.0,"plate":"30A12345","vehicle_type":"Ô tô con","brand":"toyota","tags":["day","car"]}
```

- `event_id` duy nhất; `source_id` và `camera_id` khớp với lệnh `run`. Mốc thời gian tính từ đầu video; dùng một quy tắc vào/ra ROI nhất quán. Xe đi khỏi vùng rồi quay lại là lượt mới.
- Biển viết hoa, bỏ dấu chấm, gạch và khoảng trắng; biển hai dòng đọc trên trước. Không đoán: dùng `null` nếu không đọc được. Lượt đó vẫn tính vào recall nhưng không tính độ đúng biển/CER. Loại xe dùng đúng tên lớp; ghi hãng thật ngay cả khi ngoài danh sách model. Dùng `tags` để tách ngày/đêm, xe máy hoặc trường hợp khó.

Chạy baseline và candidate trên cùng video, ROI, camera và thời lượng (lệnh mẫu trong [hướng dẫn vận hành](VAN_HANH.md#3-cli-và-docker)). Không dùng `--realtime` khi so ngưỡng vì việc bỏ frame phụ thuộc tải máy; chỉ bật ở lượt kiểm tra riêng để mô phỏng web. Mỗi lần chạy dùng một thư mục output mới:

- `events.jsonl`: track thô, phù hợp để tìm lỗi tách/trùng track.
- `events.merged.jsonl`: kết quả sau gộp, gần với kết quả web hơn; vẫn cần lưu ý lớp lọc hiển thị của web.
- `run.json` và `evidence/`: metadata của lần chạy (cấu hình, model, nguồn) và ảnh bằng chứng.

```powershell
& $python -m vehicle_ai evaluate-events --truth data/video-001.truth.jsonl `
  --baseline runtime/runs/baseline/events.merged.jsonl `
  --predictions runtime/runs/candidate/events.merged.jsonl `
  --output runtime/evaluation/compare-merged.json
```

Lặp lại với hai file thô để đo ảnh hưởng của tracking; không so raw của một lần với merged của lần khác. Bộ đánh giá ghép một-một theo nguồn, camera và IoU thời gian, không chọn cặp bằng chuỗi biển dự đoán. Đọc recall, số lượt sót/thừa/trùng, độ đúng biển và CER (tỷ lệ lỗi ký tự) cùng nhau. Nhóm `confirmed`, `low`, `unknown` và `tag_groups` giúp tìm chỗ sai; tăng tỷ lệ xác nhận không đồng nghĩa tăng độ chính xác. Báo cả số tuyệt đối, ví dụ `41/52`, và chỉ đổi một ngưỡng mỗi lần.

Khi điều tra xe bị sót, xem `rejection_reasons`/`rejection_detail` trong JSONL: kiểm tra ROI và kích thước xe trước, rồi detector biển, chất lượng ảnh, ngân sách OCR, cuối cùng là điều kiện xác nhận và bộ lọc hiển thị. Xe không thành track phải đối chiếu trực tiếp với video và nhãn chuẩn.

## 3. Phân tích log để chọn ngưỡng

`scripts/analyze_logs.py` đọc `events.jsonl`, `events.merged.jsonl` và `runtime/read_logs/video_scans.jsonl` mà không chạy lại model. Dùng trước khi đổi ngưỡng để biết vì sao xe không được chốt, thay vì đoán từ một vài ca.

```powershell
& $python scripts/analyze_logs.py `
  --events runtime/runs/baseline/events.merged.jsonl `
  --events runtime/runs/candidate/events.merged.jsonl `
  --scans runtime/read_logs/video_scans.jsonl `
  --output runtime/evaluation/log-analysis.json
```

Báo cáo gồm:

- **Trạng thái và lý do chưa chốt.** Đếm `confirmed`/`low`/`unknown`, `finalization_reason`, và các `unmet` của biển (`score`, `reads`, `mean`, `margin`, `image_quality`) kèm tổ hợp và cặp xuất hiện cùng nhau. Đây là số quyết định nên hạ `plate_confirm_score` hay xử lý quality trước.
- **Quality gate tách khỏi điểm tổng.** Với từng mẫu biển, tính lại các cổng rõ ràng (chiều rộng, detection, OCR, aspect) và so với `quality_score` nhân. `quality_blocked_despite_gates` là số mẫu đã qua các cổng thành phần nhưng vẫn trượt `min_image_quality` — dấu hiệu ngưỡng tích đang quá chặt. Phân vị `plate_width`, `sharpness`, `quality_score` được chia theo `confirmed:match`, `low:match`, `low:other` để chọn `quality_target_*` từ dữ liệu thật.
- **Track và trùng lặp.** Số track nguồn mỗi sự kiện, `merged_duplicate`, và các nhóm biển trùng trong cùng nguồn/camera — dùng để đánh giá tách ID hoặc gộp sai.
- **Hãng và loại xe.** Tỷ lệ chốt hãng, `unmet` của hãng và loại xe. Nếu hãng hiếm khi chốt, kiểm tra `share`/`reads` trước khi kết luận do 26 lớp.
- **Tốc độ quét.** `effective_fps`, `ai_fps`, `unprocessed_ratio` theo `speed_preset`, `logo_enabled`, `detector_frame_stride`, `frame_size` để so baseline/candidate trên cùng clip.

Khi truyền nhiều `--events`, công cụ in thêm bảng so sánh theo tên thư mục chạy (`baseline`, `candidate`, ...). Ngưỡng được đọc từ `run.json` cạnh mỗi file events; nếu không có mới dùng `--config`. Không sửa file log; mọi thay đổi ngưỡng vẫn phải chạy lại và đánh giá bằng `evaluate-events` trên cả `events.jsonl` và `events.merged.jsonl`.

`run.json` cũng ghi `realtime`, nên báo cáo hiện dòng `run: mode=scan|realtime`. Giữ baseline ở chế độ quét (`mode=scan`, không `--realtime`) để việc bỏ frame không phụ thuộc tải máy và các lần chạy so sánh được với nhau. Khi cần kiểm tra hành vi giống web, chạy `--realtime` vào một thư mục riêng và đọc riêng: chế độ này có thể bỏ frame, nên đừng so trực tiếp recall/CER với baseline quét. Cột `Chế độ` trong bảng so sánh giúp tránh gộp nhầm hai loại.

## 4. Đo hiệu năng và kiểm thử

- `scripts/measure_images.py`: đo thông lượng, độ trễ trung vị/p95 và độ chính xác theo các mức `--counts 50 500 5000 10000`. Cần thư mục `--images`, file `--truth` JSONL có `filename` tương đối và nhãn, `--config` và `--output`.
- `scripts/measure_video_matrix.py plan`: tạo manifest và lệnh chạy cho video đặt tên như `10min_144p.mp4`, kèm nhãn `10min_144p.truth.jsonl`. Chạy `commands.ps1` sinh ra, rồi dùng subcommand `report --manifest ... --output ...`. Kiểm tra độ phân giải thực tế và thử clip ngắn trước khi chạy cả ma trận.
- `scripts/benchmark_speed.py`: đo tốc độ pipeline; ghi rõ phần cứng, cấu hình và nguồn khi so sánh.
- Với ảnh tĩnh, quét tile full-resolution (`scene_tiles=true`) chỉ nên bật khi biết ảnh có biển rất nhỏ. Mặc định tắt: trên 500 ảnh thử nghiệm, bốn lượt gọi detector bổ sung mỗi ảnh không đọc thêm biển nào nhưng làm thông lượng giảm từ ~5.26 xuống ~4.33 ảnh/giây. So sánh baseline/candidate phải giữ cùng giá trị tùy chọn này.

```powershell
& $python -m pip install -e ".[dev]"
& $python -m ruff check .
& $python -m unittest discover -s tests -v
```
