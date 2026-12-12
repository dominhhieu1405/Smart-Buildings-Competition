# Bộ điều khiển vật lý — giải thích để thuyết trình

File nộp: `policy.py` (nộp thẳng lên SB Runner, hoặc dán vào notebook Kaggle).
Không có mạng nơ-ron, không cần file `.pt`. Mọi thứ là **vật lý + tối ưu hóa + lọc Kalman**.

## 1. Bài toán nhìn từ hàm thưởng

Điểm mỗi bước (5 phút) = `0.6·comfort + 0.2·tiền điện/gas + 0.2·carbon` (càng nhỏ càng tốt).

- **Comfort chỉ tính khi có người**, theo trọng số số người: phòng lệch 1 K khỏi dải [294, 297] K
  thì mất 20% "năng suất" (tuyến tính tới 5 K, sau đó bình phương).
- Tiền điện và gas chia cho mức tối đa (80 kW điện + 205 kW gas mỗi AHU).
  Tính ra 1 kW gas chỉ "rẻ" khoảng **một nửa** 1 kW điện (gas rẻ tiền nhưng thải nhiều carbon).

=> Ý tưởng: lúc có người thì giữ phòng **vừa đủ** trong dải; lúc không có người thì gần như tắt hết.

## 2. Mô hình nhiệt của một phòng

Simulator là lưới sai phân hữu hạn (ô 20 cm), mỗi bước giải dạng ẩn. Rút gọn cho một phòng:

```
T_sau − T_trước = c − a·(T_sau − 295) + r·G·(T_cấp − T_sau)
```

| ký hiệu | ý nghĩa vật lý |
|---|---|
| `G` | lưu lượng gió × ρ·cp (kW/K) = damper × 2 m³/s × √(áp/2000) × 1.207 |
| `T_cấp` | nhiệt độ gió vào phòng = gió AHU + nhiệt từ van nước nóng (reheat) |
| `r` | ≈ 300 s / nhiệt dung không khí phòng: 1 kW nhiệt làm phòng tăng bao nhiêu K/bước |
| `a` | sàn, đồ đạc, tường "kéo" nhiệt độ phòng về phía chúng (độ ì nhiệt) |
| `c` | phần còn lại: người, máy móc, nhiệt qua tường ngoài… thay đổi chậm |

Vì `T_sau` nằm ở cả hai vế (giống simulator), công thức dự đoán là
`T_sau = (T + c + 295a + r·(G·T_gió + Q_sưởi)) / (1 + a + r·G)`.

**Học `c, a, r` bằng lọc Kalman** (mỗi phòng 3 số, cập nhật mỗi bước):
phương trình trên tuyến tính theo (c, a, r) nên mỗi quan sát là một phép đo tuyến tính.
`c` được phép trôi nhanh (và nhảy khi lịch/số người đổi), `a` và `r` gần như hằng.
Giá trị đầu của `r` lấy từ diện tích sàn trung bình mỗi phòng (đếm ô trên `floor_plan`).

## 3. Bù trễ cảm biến

Đã kiểm chứng: nhiệt độ phòng trong obs là của **đầu bước trước** (trễ 1 bước).
Nên trước khi ra quyết định, ta dùng mô hình + lệnh vừa gửi để dự đoán nhiệt độ **hiện tại**,
rồi mới chọn lệnh cho bước tới. Dữ liệu học Kalman cũng ghép đúng cặp (nhiệt độ, lệnh) theo độ trễ này.

## 4. Tối ưu mỗi AHU (MPC một bước)

Mỗi AHU thử khoảng 80 phương án: nhiệt độ gió cấp 285…305 K × tỉ lệ gió hồi {70%, 45%, 20%, 0%},
cộng phương án **TẮT**. Với mỗi phương án:

1. Gió trộn = r·T_hồi + (1−r)·T_ngoài; gió cấp = min(gió trộn, setpoint) (AHU chỉ làm lạnh được).
2. **Giải ngược mô hình** cho từng phòng:
   - quá nóng → lưu lượng tối thiểu để kéo xuống mép trên: `G = (…)/(r·(T_mép − T_gió))`;
   - quá lạnh → nhiệt sưởi tối thiểu `Q` (ưu tiên gió ít + nóng, vì gió nhiều = mang thêm gió lạnh vào);
   - trong dải → để lưu lượng tối thiểu (damper 10%), sưởi bù nếu gió quá lạnh.
3. Áp quạt = vừa đủ cho phòng cần nhiều gió nhất: `P = 2000·(f_max/2)²`, tối thiểu 200 Pa.
4. Chi phí y như hàm thưởng:
   - quạt = lưu lượng × áp / 0.9 (quạt cấp + quạt thải),
   - máy lạnh = lưu lượng × ρcp × (gió trộn − gió cấp) / 3.5,
   - gas = tổng nhiệt sưởi,
   - phạt comfort = 0.12/số phòng cho mỗi K lệch (chia đều vì không biết người ngồi phòng nào).

Chọn phương án rẻ nhất. Kết quả tự nhiên có: **economizer** (trời mát thì lấy gió ngoài làm mát miễn phí),
**tắt AHU** khi phòng tự nằm trong dải, **reset nhiệt độ gió cấp** theo tải.

## 5. Lớp giám sát (lịch)

- **Có người** → dải thật (đọc từ cảm biến setpoint của từng phòng), chừa lề 0.15 K.
- **Giờ làm việc nhưng chưa ai đến sau 7h30** → coi là ngày nghỉ, thả nổi (không có người thì không bị phạt).
- **Sau 13h mà hết người** → mọi người đã về, thả nổi.
- **Ban đêm/cuối tuần** → chỉ giữ phòng trong [280, 305] K (phạt mềm nhỏ), gần như tắt hết.
- **Trước giờ mở cửa** → dải mục tiêu dốc dần về [294, 297] với tốc độ 4 K/giờ,
  nên phòng càng lạnh thì càng khởi động sớm, và tòa nhà vào dải đúng lúc 6h.
- **Nước nóng**: đặt nhiệt độ vừa đủ cho van sưởi cần nhất (+4 K), hạ chậm vì bồn chỉ nóng lên 2.5 K/bước;
  làm nóng sẵn 335 K trước giờ mở cửa vào mùa sưởi.

## 6. Tham số chỉnh được

Đầu class `PhysicsPolicy`: `MARGIN, FLOOR_K, CEIL_K, RAMP_K_PER_H, UNOCC_W, HOLIDAY_HOUR,
LEAVE_HOUR, WATER_MARGIN, WATER_PREHEAT` và các nhiễu Kalman.

## 7. Kết quả (30 ngày, đúng cách tính leaderboard)

| Kịch bản | Vật lý | Baseline tốt nhất | pid_water |
|---|---|---|---|
| atlanta_2 (chạy trên Kaggle) | **0.0033** | 0.0241 | 0.0241 |
| atlanta_3 | **0.0031** | 0.0200 | 0.0200 |
| singapore_4 | **0.0057** | 0.0238 | 0.1085 |
| phoenix_4 | **0.0101** | 0.1580 | 0.1580 |
| fairbanks_1 | **0.0527** | 0.1475 | 0.2117 |

Fairbanks cao vì giữa mùa đông Alaska (−30 °C): mỗi lần sưởi, AHU bắt buộc hút ≥30% gió tươi,
nên gần nửa lượng gas chỉ để làm ấm gió tươi — đó là giới hạn vật lý của simulator.

Chỉnh tham số (mỗi cái thử riêng trên fairbanks_1 + phoenix_4): sàn đêm 285→280 K (−1.7%),
dốc làm ấm 2→4 K/giờ (−1.3%), lề 0.3→0.15 K (−1.2%), trần 302→305 K (−0.9%).
Gộp cả 4: trung bình 4 kịch bản 0.0188 → 0.0179.

**Đủ 30 kịch bản train × 30 ngày (bản v2): trung bình 0.00786**
(baseline pid_water 0.054; notebook public tốt nhất 0.0095 và top leaderboard 0.0084 là điểm trên bộ ẩn).
Phạt comfort chỉ 0.00045 — gần như luôn giữ được phòng trong dải khi có người.
Kịch bản tốt hơn mọi baseline ở cả 30/30. Nặng nhất: fairbanks_1 0.0527, fairbanks_8 0.0267, phoenix_5 0.0148.
