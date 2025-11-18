# Cách hệ thống dự báo nhiệt độ và lượng mưa

## Tổng quan
Hệ thống có thể dự báo **nhiệt độ cho 24 giờ tiếp theo** và **lượng mưa cho 3 ngày tiếp theo** (72 giờ) tại Hà Nội. Hai loại dự báo này hoạt động độc lập với nhau, mỗi loại có một mô hình riêng được huấn luyện từ dữ liệu lịch sử.

---

## 1. Lấy dữ liệu thời tiết từ internet

### Vị trí code: `web/backend/src/app.py` (dòng ~24-44, hàm `fetch_hourly_dataframe` và `fetch_forecast_dataframe`)

Khi người dùng chọn một ngày để xem dự báo, hệ thống sẽ:

1. **Xác định nguồn dữ liệu phù hợp**:
   - Nếu là ngày quá khứ (cách đây hơn 2 ngày): Lấy từ kho lưu trữ dữ liệu cũ
   - Nếu là ngày hôm qua, hôm nay hoặc tương lai: Lấy từ dịch vụ dự báo thời tiết (nhanh hơn)

2. **Thu thập dữ liệu 7 ngày trước đó**:
   - Hệ thống cần biết thời tiết trong 7 ngày qua để đưa ra dự báo chính xác
   - Các thông tin thu thập bao gồm:
     - Nhiệt độ, độ ẩm, điểm sương
     - Áp suất không khí, độ che phủ mây
     - Tốc độ và hướng gió
     - Tầm nhìn
     - Đối với dự báo mưa: thêm thông tin về lượng mưa, tuyết, xác suất mưa

3. **Chuyển đổi đơn vị**:
   - Tất cả các số liệu được chuyển về đơn vị chuẩn (áp suất sang inHg, tốc độ gió sang mph, v.v.)

---

## 2. Xử lý và làm sạch dữ liệu

### Vị trí code: `web/backend/src/app.py` (hàm `prepare_dataframe()` ở dòng ~176-289)

Sau khi lấy được dữ liệu thô từ internet, hệ thống cần xử lý để đảm bảo dữ liệu đầy đủ và chính xác:

1. **Đảm bảo đủ dữ liệu 7 ngày**:
   - Kiểm tra xem có đủ 168 giờ dữ liệu không (7 ngày × 24 giờ)
   - Nếu thiếu một vài giờ, hệ thống sẽ điền bằng giá trị của giờ gần nhất

2. **Sửa các số liệu bị thiếu hoặc sai**:
   - Nếu một số giờ không có dữ liệu nhiệt độ hoặc áp suất, hệ thống sẽ tính toán giá trị hợp lý dựa trên các giờ xung quanh
   - Nếu không có thông tin về tầm nhìn, mặc định là 10 dặm
   - Đảm bảo độ ẩm luôn trong khoảng 0-100%, tốc độ gió không bao giờ âm

3. **Tính toán thêm các chỉ số hữu ích**:
   - **Chỉ số nhiệt** (heat index): Cảm giác nóng khi kết hợp nhiệt độ và độ ẩm
   - **Chỉ số gió lạnh** (wind chill): Cảm giác lạnh khi có gió
   - **Mã hóa mây**: Chuyển từ phần trăm mây sang các mức độ (trời quang, ít mây, mây rải rác, mây nhiều, mây dày đặc)
   - **Mã hóa hướng gió**: Chuyển từ góc độ sang các hướng (Bắc, Đông Bắc, Đông, v.v.)
   - **Mã hóa thời gian**: Chuyển đổi giờ trong ngày và ngày trong năm thành các giá trị toán học để mô hình hiểu được chu kỳ thời gian

4. **Đối với dự báo mưa, tính thêm**:
   - Tổng lượng mưa trong 3 giờ, 6 giờ, 12 giờ, 24 giờ gần nhất
   - Có mưa hay không trong giờ đó
   - Xác suất mưa được chuẩn hóa về thang điểm 0-1

---

## 3. Đưa dữ liệu vào mô hình để dự báo

### 3.1. Dự báo nhiệt độ

**Vị trí code**: `web/backend/src/app.py` (hàm `predict()` ở dòng ~537-543, hàm `predict_for_date()` ở dòng ~691-716)

Quy trình dự báo nhiệt độ:

1. **Chuẩn hóa dữ liệu**:
   - Tất cả các số liệu được điều chỉnh về cùng một thang đo (ví dụ: áp suất có giá trị hàng nghìn, trong khi độ ẩm chỉ 0-100)
   - Việc này giúp mô hình học được tốt hơn

2. **Đưa vào mô hình**:
   - Mô hình đã được huấn luyện từ hàng nghìn ngày dữ liệu lịch sử
   - Mô hình phân tích xu hướng thời tiết trong 7 ngày qua và đưa ra dự đoán cho 24 giờ tiếp theo
   - File mô hình được lưu tại `/app/model`

3. **Nhận kết quả**:
   - Mô hình trả về 24 giá trị nhiệt độ (một giá trị cho mỗi giờ trong ngày tiếp theo)
   - Các giá trị được làm tròn xuống số nguyên (ví dụ: 75.8°F → 75°F)

### 3.2. Dự báo lượng mưa

**Vị trí code**: `web/backend/src/app.py` (hàm `predict_rain()` ở dòng ~545-566, hàm `predict_rain_for_date()` ở dòng ~718-747)

Quy trình dự báo lượng mưa tương tự như nhiệt độ, nhưng có một số khác biệt:

1. **Sử dụng mô hình riêng**:
   - Mô hình dự báo mưa hoàn toàn tách biệt với mô hình dự báo nhiệt độ
   - Mô hình này được huấn luyện đặc biệt để dự đoán lượng mưa
   - File mô hình được lưu tại `/app/model/rain/saved_model`

2. **Dữ liệu đầu vào phong phú hơn**:
   - Ngoài các thông tin thời tiết cơ bản, mô hình còn nhận thêm:
     - Lịch sử lượng mưa trong các giờ trước đó
     - Tổng lượng mưa tích lũy trong 3, 6, 12, 24 giờ gần nhất
     - Xác suất mưa

3. **Nhận kết quả**:
   - Mô hình trả về 72 giá trị lượng mưa (một giá trị cho mỗi giờ trong 3 ngày tiếp theo)
   - Các giá trị được đảm bảo không bao giờ âm (vì không thể có lượng mưa âm)

---

## 4. Gắn thời gian cho kết quả và lấy dữ liệu thực tế

### Vị trí code: `web/backend/src/app.py`
- Hàm `map_to_timestamp()` (dòng ~524-528): Gắn thời gian cho 24 giá trị nhiệt độ
- Hàm `map_to_timestamp_rain()` (dòng ~530-535): Gắn thời gian cho 72 giá trị lượng mưa
- Hàm `get_actual_temperatures()` (dòng ~928-983): Lấy nhiệt độ thực tế đã xảy ra
- Hàm `get_actual_rainfall()` (dòng ~985-1044): Lấy lượng mưa thực tế đã xảy ra
- Endpoint `/predictions` (dòng ~1046-1113): Trả về kết quả cho người dùng

### Gắn thời gian cho dự báo

Sau khi mô hình đưa ra các con số dự báo, hệ thống sẽ:

1. **Gắn thời gian cụ thể cho từng giá trị**:
   - Nhiệt độ: Mỗi giá trị được gắn với một giờ cụ thể, bắt đầu từ giờ tiếp theo sau ngày được chọn
   - Lượng mưa: Tương tự, nhưng cho 72 giờ (3 ngày) tiếp theo

2. **Lấy dữ liệu thực tế để so sánh** (nếu có):
   - Nếu ngày được chọn đã qua, hệ thống sẽ tìm xem nhiệt độ và lượng mưa thực tế là bao nhiêu
   - Điều này giúp người dùng so sánh dự báo với thực tế
   - Đối với ngày tương lai, không có dữ liệu thực tế nên sẽ hiển thị là "chưa có"

3. **Tối ưu tốc độ khi lấy dữ liệu thực tế**:
   - Đối với ngày gần đây (hôm qua, hôm nay), hệ thống sẽ lấy từ dịch vụ dự báo thay vì kho lưu trữ (nhanh hơn)
   - Hệ thống chỉ lấy đúng số ngày cần thiết, không lấy thừa
   - Các request giống nhau được lưu lại để không phải tải lại nhiều lần

### Kết quả trả về

Hệ thống trả về một danh sách các giờ với thông tin:
- Nhiệt độ dự báo và nhiệt độ thực tế (nếu có)
- Lượng mưa dự báo và lượng mưa thực tế (nếu có)

Ví dụ:
- 19/11/2025 01:00: Dự báo 75°F, thực tế 74°F; Dự báo 0.5mm mưa, thực tế 0.3mm
- 19/11/2025 02:00: Dự báo 74°F, thực tế 73°F; Dự báo 0.2mm mưa, thực tế 0.1mm
- ...

---

## 5. Tóm tắt quy trình hoàn chỉnh

Khi người dùng chọn một ngày để xem dự báo:

1. **Người dùng chọn ngày** → Gửi yêu cầu đến server

2. **Server xử lý**:
   - Xác định ngày đó là quá khứ, hiện tại hay tương lai
   - Chọn nguồn dữ liệu phù hợp (kho lưu trữ hoặc dịch vụ dự báo)
   - Lấy dữ liệu thời tiết 7 ngày trước đó
   - Xử lý và làm sạch dữ liệu
   - Tính toán các chỉ số bổ sung
   - Đưa vào mô hình để dự báo nhiệt độ (24 giờ) và lượng mưa (72 giờ)
   - Lấy dữ liệu thực tế đã xảy ra (nếu có) để so sánh
   - Gắn thời gian cụ thể cho từng giá trị dự báo
   - Trả về kết quả dưới dạng JSON

3. **Giao diện hiển thị**:
   - Hiển thị biểu đồ nhiệt độ hoặc lượng mưa
   - Hiển thị bảng so sánh dự báo với thực tế
   - Cho phép chuyển đổi giữa xem nhiệt độ và lượng mưa

---

## 6. Một số thông tin kỹ thuật

### Độ chính xác
- **Nhiệt độ**: Sai số trung bình khoảng 1-2°F
- **Lượng mưa**: Sai số trung bình khoảng 1.1mm, sai số lớn nhất khoảng 1.5mm

### Vị trí các file quan trọng
- **Code chính**: `web/backend/src/app.py`
- **Mô hình nhiệt độ**: `/app/model`
- **Mô hình lượng mưa**: `/app/model/rain/saved_model`
- **Bộ chuẩn hóa dữ liệu**: `./model/scaler.pkl` (nhiệt độ) và `./model/rain_scaler.pkl` (lượng mưa)

### Lưu ý
Hệ thống sử dụng dữ liệu thời tiết thực tế đã quan trắc được làm đầu vào, đảm bảo dự báo dựa trên thông tin chính xác. Hai mô hình dự báo nhiệt độ và lượng mưa hoạt động hoàn toàn độc lập, có thể cải thiện từng mô hình riêng biệt mà không ảnh hưởng đến mô hình kia.
