# Phần học máy của dự án

## Tổng quan

Dự án sử dụng **học máy** (machine learning) để dự báo thời tiết. Cụ thể, hệ thống có **2 mô hình riêng biệt**:
- Một mô hình để dự báo **nhiệt độ** cho 24 giờ tiếp theo
- Một mô hình để dự báo **lượng mưa** cho 72 giờ (3 ngày) tiếp theo

Cả hai mô hình đều được **huấn luyện** (training) từ dữ liệu lịch sử thời tiết thực tế tại Hà Nội, sau đó được lưu lại để sử dụng trong hệ thống dự báo.

---

## 1. Tại sao dùng học máy?

Dự báo thời tiết là một bài toán phức tạp vì:
- Thời tiết phụ thuộc vào nhiều yếu tố: nhiệt độ, độ ẩm, áp suất, gió, mây, v.v.
- Các yếu tố này có mối quan hệ phức tạp với nhau và thay đổi theo thời gian
- Con người khó có thể nhớ và phân tích hàng trăm ngàn giờ dữ liệu để đưa ra dự báo

Học máy giúp:
- **Tự động học** các mẫu và quy luật từ dữ liệu lịch sử
- **Nhớ** được các xu hướng dài hạn và ngắn hạn
- **Dự đoán** dựa trên những gì đã học được

---

## 2. Loại mô hình được sử dụng

### 2.1. Mô hình LSTM (Long Short-Term Memory)

**Vị trí code**: `training/src/Rainfall-Forecast.ipynb` và `training/src/MSML-602-Final-Project-Final-Version.ipynb`

Cả hai mô hình đều sử dụng **LSTM**, một loại mạng neural đặc biệt phù hợp với dữ liệu thời gian.

**Tại sao chọn LSTM?**
- LSTM có khả năng **nhớ** thông tin từ quá khứ xa (ví dụ: thời tiết 7 ngày trước)
- Có thể học được các **mẫu lặp lại** theo chu kỳ (ngày/đêm, mùa trong năm)
- Xử lý tốt dữ liệu **chuỗi thời gian** như thời tiết

**Cách hoạt động đơn giản**:
- Mô hình nhận vào dữ liệu thời tiết của **7 ngày qua** (168 giờ)
- Phân tích và tìm các mẫu, xu hướng trong dữ liệu này
- Dựa vào những gì đã học, đưa ra dự đoán cho các giờ tiếp theo

---

## 3. Mô hình dự báo nhiệt độ

### 3.1. Kiến trúc mô hình

**Vị trí code**: `training/src/MSML-602-Final-Project-Final-Version.ipynb` (dòng ~1116-1119)

Mô hình nhiệt độ có cấu trúc đơn giản:

```
Đầu vào: 168 giờ × 16 đặc trưng thời tiết
    ↓
LSTM (12 units) - Phân tích xu hướng
    ↓
Dense (24 units) - Tính toán 24 giá trị nhiệt độ
    ↓
Reshape - Sắp xếp thành 24 giờ
    ↓
Đầu ra: 24 giá trị nhiệt độ (°F)
```

**Giải thích**:
- **LSTM 12 units**: Có 12 "bộ nhớ" để lưu trữ và phân tích thông tin từ 7 ngày qua
- **Dense 24**: Tính toán 24 giá trị nhiệt độ tương ứng với 24 giờ tiếp theo
- **Reshape**: Sắp xếp lại kết quả để dễ sử dụng

### 3.2. Dữ liệu huấn luyện

**Vị trí code**: `training/src/MSML-602-Final-Project-Final-Version.ipynb`

- **Số lượng dữ liệu**: Hàng trăm ngàn giờ dữ liệu thời tiết lịch sử
- **Đặc trưng đầu vào**: 16 đặc trưng bao gồm:
  - Nhiệt độ, độ ẩm, điểm sương
  - Áp suất, tốc độ gió, hướng gió
  - Độ che phủ mây, tầm nhìn
  - Chỉ số nhiệt, chỉ số gió lạnh
  - Mã hóa thời gian (giờ trong ngày, ngày trong năm)
- **Đầu ra**: Nhiệt độ thực tế đã đo được

### 3.3. Quá trình huấn luyện

**Vị trí code**: `training/src/MSML-602-Final-Project-Final-Version.ipynb` (dòng ~1008-1013)

1. **Chia dữ liệu**:
   - 70% để huấn luyện (train)
   - 15% để kiểm tra trong quá trình huấn luyện (validation)
   - 15% để đánh giá cuối cùng (test)

2. **Chuẩn hóa dữ liệu**:
   - Tất cả các số liệu được điều chỉnh về cùng một thang đo
   - Lưu lại cách chuẩn hóa để áp dụng khi dự báo

3. **Huấn luyện**:
   - Mô hình học từ dữ liệu train
   - Sau mỗi lần học, kiểm tra trên dữ liệu validation
   - Dừng lại khi không còn cải thiện (early stopping)

4. **Đánh giá**:
   - Kiểm tra độ chính xác trên dữ liệu test (chưa từng thấy)
   - **Kết quả**: Sai số trung bình khoảng 1-2°F

### 3.4. Lưu mô hình

**Vị trí code**: `training/src/MSML-602-Final-Project-Final-Version.ipynb` (dòng ~1191)

Sau khi huấn luyện xong:
- Mô hình được lưu tại `/app/model`
- Bộ chuẩn hóa được lưu tại `./model/scaler.pkl`
- Backend sẽ tải các file này khi khởi động

---

## 4. Mô hình dự báo lượng mưa

### 4.1. Kiến trúc mô hình

**Vị trí code**: `training/src/Rainfall-Forecast.ipynb` (dòng ~575-593)

Mô hình lượng mưa phức tạp hơn mô hình nhiệt độ:

```
Đầu vào: 168 giờ × 30 đặc trưng thời tiết
    ↓
LSTM (256 units) - Phân tích xu hướng, trả về chuỗi
    ↓
Dropout (20%) - Giảm overfitting
    ↓
LSTM (128 units) - Phân tích sâu hơn
    ↓
Dense (256 units) - Tính toán trung gian
    ↓
Dropout (20%) - Giảm overfitting
    ↓
Dense (72 units) - Tính toán 72 giá trị lượng mưa
    ↓
Đầu ra: 72 giá trị lượng mưa (mm)
```

**Giải thích**:
- **LSTM 256 → LSTM 128**: Hai tầng LSTM để phân tích sâu hơn các mẫu mưa
- **Dropout**: Tắt ngẫu nhiên 20% các kết nối để tránh học "vẹt" dữ liệu
- **Dense 256**: Lớp tính toán trung gian để xử lý thông tin
- **Dense 72**: Tính toán 72 giá trị lượng mưa cho 72 giờ tiếp theo

**Tại sao phức tạp hơn?**
- Dự báo mưa khó hơn dự báo nhiệt độ (mưa thường xảy ra đột ngột)
- Cần nhiều thông tin hơn (lịch sử mưa, xác suất mưa, tích lũy mưa)
- Cần phân tích sâu hơn để nắm bắt các mẫu mưa

### 4.2. Dữ liệu huấn luyện

**Vị trí code**: `training/src/Rainfall-Forecast.ipynb` (dòng ~5-7)

- **Số lượng dữ liệu**: Hơn 226,000 mẫu (mỗi mẫu là 168 giờ đầu vào → 72 giờ đầu ra)
- **Đặc trưng đầu vào**: 30 đặc trưng bao gồm:
  - 16 đặc trưng cơ bản (giống mô hình nhiệt độ)
  - 14 đặc trưng về mưa:
    - Lượng mưa, mưa, tuyết, xác suất mưa
    - Tổng lượng mưa tích lũy trong 3h, 6h, 12h, 24h
    - Có mưa hay không (0 hoặc 1)
- **Đầu ra**: Lượng mưa thực tế đã đo được (mm)

### 4.3. Quá trình huấn luyện

**Vị trí code**: `training/src/Rainfall-Forecast.ipynb` (dòng ~645-669)

1. **Chuẩn bị dữ liệu**:
   - Tạo các chuỗi 168 giờ → 72 giờ từ dữ liệu lịch sử
   - Chia thành train (70%), validation (15%), test (15%)

2. **Chuẩn hóa dữ liệu**:
   - Tính trung bình và độ lệch chuẩn của từng đặc trưng
   - Áp dụng công thức: `(giá trị - trung bình) / độ lệch chuẩn`
   - Lưu lại các giá trị trung bình và độ lệch chuẩn

3. **Huấn luyện**:
   - Sử dụng thuật toán Adam với learning rate 0.001
   - Hàm mất mát: MAE (Mean Absolute Error)
   - Batch size: 32 (mỗi lần học 32 mẫu)
   - Early stopping: Dừng nếu không cải thiện sau 5 lần học
   - **Kết quả**: Dừng ở epoch 5-6, tổng số tham số: 542,536

4. **Đánh giá**:
   - **Kết quả trên test set**:
     - MAE: 0.267mm
     - RMSE: 1.13mm
   - **Sai số lớn nhất**: Khoảng 1.5mm

### 4.4. Lưu mô hình

**Vị trí code**: `training/src/Rainfall-Forecast.ipynb` (dòng ~712)

Sau khi huấn luyện xong:
- Mô hình được lưu tại `/app/model/rain/saved_model`
- Thông tin chuẩn hóa được lưu tại `./model/rain_scaler.pkl` (bao gồm trung bình, độ lệch chuẩn, danh sách đặc trưng)
- Backend sẽ tải các file này khi khởi động

---

## 5. So sánh hai mô hình

| Đặc điểm | Mô hình nhiệt độ | Mô hình lượng mưa |
|----------|------------------|-------------------|
| **Đầu vào** | 168 giờ × 16 đặc trưng | 168 giờ × 30 đặc trưng |
| **Đầu ra** | 24 giờ | 72 giờ (3 ngày) |
| **Kiến trúc** | Đơn giản (1 LSTM) | Phức tạp (2 LSTM) |
| **Số tham số** | ~Vài nghìn | 542,536 |
| **Độ chính xác** | RMSE ~1-2°F | RMSE ~1.13mm |
| **Thời gian huấn luyện** | Nhanh hơn | Chậm hơn (do phức tạp) |

---

## 6. Cách mô hình học được

### 6.1. Quá trình học

Khi huấn luyện, mô hình:

1. **Nhận dữ liệu đầu vào**: 168 giờ thời tiết trong quá khứ
2. **Đưa ra dự đoán**: Dự đoán nhiệt độ/mưa cho các giờ tiếp theo
3. **So sánh với thực tế**: Tính sai số giữa dự đoán và giá trị thực tế
4. **Điều chỉnh**: Thay đổi các tham số để giảm sai số
5. **Lặp lại**: Làm lại với hàng trăm ngàn mẫu khác nhau

Sau nhiều lần lặp lại, mô hình học được các mẫu và quy luật từ dữ liệu.

### 6.2. Ví dụ đơn giản

Giả sử mô hình thấy rằng:
- Khi nhiệt độ tăng đều trong 3 ngày → Nhiệt độ ngày tiếp theo thường cao hơn
- Khi độ ẩm > 80% và áp suất giảm → Thường có mưa trong 6-12 giờ tới
- Mưa thường xảy ra vào buổi chiều/tối hơn là buổi sáng

Mô hình sẽ nhớ những mẫu này và áp dụng khi dự báo.

---

## 7. Đánh giá và cải thiện

### 7.1. Các chỉ số đánh giá

**MAE (Mean Absolute Error)**:
- Sai số trung bình tuyệt đối
- Ví dụ: MAE = 1°F nghĩa là dự báo sai trung bình 1°F

**RMSE (Root Mean Squared Error)**:
- Căn bậc hai của sai số bình phương trung bình
- Nhạy cảm hơn với các sai số lớn
- Ví dụ: RMSE = 1.13mm nghĩa là sai số trung bình khoảng 1.13mm

### 7.2. Kết quả hiện tại

**Mô hình nhiệt độ**:
- ✅ Hoạt động tốt với sai số nhỏ (1-2°F)
- ✅ Đủ chính xác cho mục đích dự báo thời tiết hàng ngày

**Mô hình lượng mưa**:
- ✅ Hoạt động tốt với sai số trung bình ~1.1mm
- ⚠️ Có thể cải thiện thêm cho các trường hợp mưa lớn hoặc mưa đột ngột

### 7.3. Hướng cải thiện (nếu cần)

1. **Thu thập thêm dữ liệu**: Càng nhiều dữ liệu, mô hình học càng tốt
2. **Tinh chỉnh tham số**: Thử các giá trị khác cho learning rate, số units, v.v.
3. **Thử kiến trúc khác**: Có thể thử GRU, Transformer, hoặc các mô hình lai
4. **Mô hình hai giai đoạn**: 
   - Giai đoạn 1: Dự đoán có mưa hay không
   - Giai đoạn 2: Nếu có mưa, dự đoán lượng mưa bao nhiêu

---

## 8. Vị trí các file quan trọng

### 8.1. Code huấn luyện

- **Mô hình nhiệt độ**: `training/src/MSML-602-Final-Project-Final-Version.ipynb`
- **Mô hình lượng mưa**: `training/src/Rainfall-Forecast.ipynb`
- **Pipeline dữ liệu mưa**: `training/src/rain_data_pipeline.py`

### 8.2. Mô hình đã huấn luyện

- **Mô hình nhiệt độ**: `web/backend/src/model/`
- **Bộ chuẩn hóa nhiệt độ**: `web/backend/src/model/scaler.pkl`
- **Mô hình lượng mưa**: `web/backend/src/model/rain/saved_model/`
- **Bộ chuẩn hóa lượng mưa**: `web/backend/src/model/rain_scaler.pkl`

### 8.3. Code sử dụng mô hình

- **Backend**: `web/backend/src/app.py`
  - Hàm `predict()`: Dự báo nhiệt độ (dòng ~537-543)
  - Hàm `predict_rain()`: Dự báo lượng mưa (dòng ~545-566)

---

## 9. Lưu ý quan trọng

1. **Hai mô hình độc lập**: Mô hình nhiệt độ và lượng mưa hoàn toàn tách biệt, có thể cải thiện từng mô hình riêng biệt.

2. **Dữ liệu đầu vào phải giống khi huấn luyện**: Khi dự báo, dữ liệu đầu vào phải được xử lý và chuẩn hóa giống hệt như khi huấn luyện.

3. **Mô hình không thể dự đoán các sự kiện cực đoan**: Mô hình học từ dữ liệu lịch sử, nên khó dự đoán các sự kiện thời tiết cực đoan chưa từng xảy ra.

4. **Cần cập nhật định kỳ**: Thời tiết có thể thay đổi theo thời gian, nên nên huấn luyện lại mô hình định kỳ với dữ liệu mới nhất.

---

**Tóm lại**: Hệ thống sử dụng học máy để tự động học các mẫu thời tiết từ dữ liệu lịch sử, sau đó áp dụng những gì đã học để dự báo nhiệt độ và lượng mưa trong tương lai. Hai mô hình được huấn luyện riêng biệt để tối ưu cho từng loại dự báo.

