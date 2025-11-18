# Hướng dẫn chạy dự án bằng Docker

## 1. Chuẩn bị
- Cài **Docker Desktop** (bao gồm Docker Engine + Compose V2).
- Clone repo về máy, đảm bảo thư mục `web/backend/src/model` chứa `saved_model.pb`, `variables/`, `scaler.pkl`.
- Nếu trước đó từng chạy `docker compose up`, nên xoá `web/backend/src/requests-cache.sqlite` để tránh cache lỗi.

## 2. Build & chạy
```powershell
cd D:\cothuy\multi-step-time-series-forecasting\web
docker compose up --build
```
- `Dockerfile.backend`: dựa trên `tensorflow/tensorflow:2.11.0`, cài requirements, copy mã Flask + model, mở port 5000.
- `Dockerfile.frontend`: dựa trên `node:18-alpine`, cài dependencies và chạy `npm run start-dev`.
- Compose publish:
  - Backend → `http://localhost:3001`
  - Frontend → `http://localhost:4200`
- Volume mapping giữ cho code host và container đồng bộ (hot reload).

## 3. Kiểm tra
1. Đợi log hiển thị:
   - Backend: `Running on http://0.0.0.0:5000`
   - Frontend: `Angular Live Development Server is listening on 0.0.0.0:4200`
2. Gọi thử API:
   ```powershell
   curl "http://localhost:3001/predictions?target_date=2025-11-17"
   ```
   Kỳ vọng nhận JSON gồm `predicted`/`actual`.
3. Mở dashboard:
   - Truy cập `http://localhost:4200/#/dashboard`
   - Chọn ngày bất kỳ (ví dụ 2025-11-10) để xem biểu đồ.

## 4. Lệnh quản lý hữu ích
- Chạy nền: `docker compose up -d`
- Dừng & xoá container: `docker compose down`
- Restart backend sau khi chỉnh `app.py`: `docker compose restart pred-backend`
- Xem log:
  ```powershell
  docker compose logs pred-backend --tail=100
  docker compose logs pred-frontend --tail=100
  ```

## 5. Tuỳ biến thêm
- **Thay API timezone/toạ độ**: sửa ở `web/backend/src/app.py` (các hằng `LATITUDE`, `LONGITUDE`, `TIMEZONE`), rebuild lại backend.
- **Đổi port publish**: chỉnh `web/docker-compose.yml` các dòng `- "3001:5000"` hoặc `- "4200:4200"`.
- **Cập nhật model mới**: thay file trong `web/backend/src/model`, sau đó `docker compose up --build pred-backend`.

Chỉ cần các bước trên, toàn bộ pipeline (backend + frontend) sẽ chạy hoàn toàn bằng Docker, không cần cài thêm Python hay Node trên máy host.***

