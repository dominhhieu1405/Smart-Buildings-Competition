# Smart Buildings — Toàn bộ hướng đi đến bản 0.00935 (VietPlusV8)

Nhóm INT3405E1_LGBT · NeurIPS 2026 Smart Buildings Challenge (Kaggle)

Tài liệu này giải thích, theo thứ tự:
- bài toán và cách chấm điểm;
- hành trình điểm số của nhóm;
- toàn bộ kiến trúc của bản nộp tốt nhất, VietPlusV8 (public LB **0.00935**), đi từng tầng và từng cơ chế, kèm lý do vật lý;
- phương pháp đánh giá;
- những gì đã thử mà không hiệu quả;
- bài học rút ra.

Phần mô tả simulator, observation và action đã có trong [STARTER_KIT_A_Z.md](STARTER_KIT_A_Z.md). Tài liệu này không lặp lại các phần đó.

---

## 0. Tóm tắt một trang

- **Bài toán:** điều khiển hệ thống HVAC (sưởi, thông gió, điều hòa) của tòa nhà chưa từng thấy, mỗi 5 phút một lần, trong 30 ngày.
  - Mục tiêu là giữ người trong nhà dễ chịu nhưng tốn ít điện, ít gas, ít CO₂.
  - Điểm = trung bình phần "thiệt hại" mỗi bước. **Càng thấp càng tốt.**
- **Kết quả:** bản V8 đạt **0.00935** trên public LB.
  - Bản baseline công khai mạnh nhất cùng họ (cpu_b) được 0.01062, tức V8 tốt hơn 12%.
  - Bản Viet1004 mà V8 xây lên được 0.00943, tức V8 tốt hơn 0,85%.
- **Bản chất của V8:** một bộ điều khiển **MPC (model predictive control) một bước, dựa trên vật lý**, chạy bằng NumPy trên CPU. Nó không dùng mạng, không dùng ID tòa nhà hay tên trạm thời tiết, và không khai thác lỗi tính tiền của simulator. V8 gồm 3 tầng:
  1. **cpu_b** (Daniel Wu): mô hình nhiệt từng phòng, có mạng nơ-ron nhỏ sửa sai, và tìm điểm vận hành rẻ nhất cho từng AHU.
  2. **Viet1004:**
     - tìm trên lưới mịn hơn;
     - mô hình hóa gió hồi đúng như simulator;
     - nước nóng theo nhu cầu;
     - luật ban đêm;
     - phát hiện ngày lễ;
     - **phát hiện phòng đã về hết người**, dùng mô hình cây (gate).
  3. **Phần nhóm phát triển (V5 → V8):**
     - thả nhiệt hoàn toàn ban đêm và cuối tuần;
     - nới giới hạn tụt nhiệt khi rét đậm;
     - sưởi trước buổi sáng theo độ lạnh thực tế của từng nhóm phòng;
     - **gate "whitened" mới**, train lại, với **2 bậc nhả làm mát**. Đây là bước đã đưa điểm từ 0.00940 xuống 0.00935.
- **Cách đánh giá:** mỗi bản được chạy đủ **46 kịch bản × 30 ngày** trên 6 VPS.
  - Chỉ số trung bình trên 30 kịch bản train (train30) nhân **≈ 1,415** cho ra điểm public LB, sai số khoảng ±0,2%. Hệ số này đo được qua 6 lần nộp.

---

## 1. Bài toán và cách chấm điểm

### 1.1. Mỗi bước 5 phút

Controller nhận một vector observation:
- nhiệt độ từng phòng, nhiệt độ ngoài trời;
- áp suất, lưu lượng, nhiệt độ nước nóng;
- số người trong tòa nhà;
- giờ, thứ trong tuần dạng sin/cos;
- cờ "đang giờ làm việc" và "sắp đến giờ làm việc".

Controller trả về action cho:
- mỗi **AHU** (Air Handling Unit): bật/tắt, áp suất quạt, nhiệt độ gió cấp, tỉ lệ gió hồi;
- mỗi **VAV** (hộp gió từng phòng): độ mở damper, độ mở van sưởi (reheat);
- **lò hơi**: nhiệt độ nước nóng.

### 1.2. Reward mỗi bước

```
r_t = 0.6 · comfort_regret_t  −  0.2 · energy_cost_t  −  0.2 · carbon_t      (luôn ≤ 0)
```

- **Comfort regret:**
  - chỉ tính khi có người, và có trọng số theo số người;
  - bằng 0 nếu nhiệt độ phòng nằm trong dải comfort (294–297 K, tức 20,85–23,85 °C);
  - lệch tới 5 K thì phạt tuyến tính, lệch hơn thì phạt bậc hai, không có giới hạn.
- **Energy cost:** tiền điện (quạt, chiller) cộng tiền gas (lò hơi). Có biểu giá theo giờ (TOU).
- **Carbon:** lượng CO₂ phát thải.

### 1.3. Điểm leaderboard

```
score = trung bình trên 30 kịch bản ẩn của  ( −tổng reward / 8640 )
```

- Bộ đề ẩn gồm **6 tòa lạ × 5 trạm thời tiết lạ** = 30 kịch bản.
- Simulator là tất định: cùng policy thì ra cùng điểm, đến từng bit. Không có yếu tố may rủi.
- Giới hạn của Kaggle: notebook CPU chạy tối đa **9 giờ**, không có internet.

### 1.4. Phần lớn điểm nằm ở đâu

Phân tích 46 bài thử cho thấy:
- **Comfort chỉ chiếm ≤ 4% điểm.** Gần như toàn bộ điểm là **tiền năng lượng và CO₂**.
- Một bài rét (`train_1/fairbanks_1`) chiếm **21%** tổng điểm train30, `fairbanks_8` chiếm khoảng 10%. Vùng lạnh nặng điểm, nhưng không phải nơi dễ cải thiện nhất (xem mục 7).
- Vì vậy chiến lược chung là: **tiêu ít nhất có thể khi không có người, và vẫn đủ ấm hoặc đủ mát đúng lúc người đến.**

---

## 2. Hành trình điểm số

| Thời điểm | Bản | Public LB | Ghi chú |
|---|---|---:|---|
| 08–09/12 | Physics v2 (nhóm tự viết) | 0.01118 | Controller vật lý tự viết |
| 09/12 | Physics v3B (nhóm tự viết) | 0.01113 | Train tốt hơn 1,3% nhưng trên LB chỉ tốt hơn 0,45% |
| — | cpu_b (public, Daniel Wu) | 0.01062 | Baseline công khai mạnh |
| — | CtrlX-F240 (public, tham khảo) | 0.00962 | |
| 10/12 | **Viet1004** (public, đóng gói lại) | 0.00943 | Nhóm nộp lại, ra đúng điểm của tác giả |
| 10/12 | **VietPlusV5** | 0.00940 | Viet1004 + thả nhiệt ban đêm + nới giới hạn tụt nhiệt + sưởi trước khi đêm lạnh sâu |
| 11/12 | **VietPlusV8** | **0.00935** | V5 + gate whitened + 2 bậc nhả làm mát + sưởi trước dạng dốc mượt |
| 11/12 | VietPlusV9 | 0.00939 | Quay về gate cũ, nên điểm kém đi (đây là bằng chứng gate whitened có tác dụng) |
| 11/12 | VietPlusV10 / V11 | 0.00937 | Nhiều cải tiến về sưởi và làm mát, nhưng không có gate whitened |
| — | HBD (public, nmindui / Nam Phan) | 0.00946 | Hướng "cân bằng nhiệt", khác hoàn toàn |

**Tại sao chuyển từ controller tự viết sang xây trên code công khai?**
- Bản vật lý tự viết (v3B) dừng ở 0.01113. Mỗi lần cải thiện trên train chỉ giữ được khoảng một phần ba khi lên LB.
- cpu_b và Viet1004 đã có những thứ mà tự viết lại trong vài ngày là không thực tế:
  - mô hình nhiệt được hiệu chỉnh trên dữ liệu nhiều tòa;
  - mạng sửa sai đã train sẵn;
  - mô hình phát hiện người về đã kiểm định;
  - bộ thông số tune bằng CMA-ES.
- Cả hai đều theo giấy phép Apache-2.0, nên được phép dùng lại nếu ghi nguồn. Nhóm chọn **đứng trên vai người khổng lồ**, tập trung vào những điểm yếu đo được của họ.

---

## 3. Kiến trúc V8: tầng A, cpu_b (nền vật lý)

Mỗi bước, với từng AHU, cpu_b làm 3 việc.

### A1. Mô hình nhiệt một bước cho từng phòng

Nhiệt độ bước sau của mỗi phòng được dự đoán bằng một mô hình tuyến tính 6 hệ số (`theta[:, 0..5]`):

| Hệ số | Ý nghĩa vật lý |
|---|---|
| bias | Nhiệt sinh ra nền (máy móc, ánh sáng) |
| envelope | Truyền nhiệt qua tường và kính ra ngoài trời (phụ thuộc diện tích vỏ ngoài) |
| group | Trao đổi nhiệt với các phòng cùng AHU |
| slow fabric | Khối nhiệt chậm (sàn, tường bê tông) tích nhiệt rồi nhả dần |
| sensor | Bù trễ cảm biến (simulator trả nhiệt độ trễ 1 bước) |
| actuator gain | Bao nhiêu độ thay đổi trên mỗi watt gió hoặc nước nóng đưa vào |

- Các hệ số được ước lượng từ **hình học tòa nhà** trong metadata: diện tích, vỏ ngoài, thể tích. Vì vậy mô hình áp dụng được cho tòa chưa từng thấy.
- `response_scale = 0.789` thu nhỏ actuator gain để controller không quá tự tin vào khả năng sưởi hay làm mát.

### A2. Bộ quan sát nhiễu và mạng nơ-ron sửa sai

- **Bộ quan sát nhiễu:** theo dõi phần nhiệt mà mô hình không giải thích được (người, nắng, lệch mô hình) bằng một trung bình động. Tốc độ cập nhật là `disturbance_rate = 0.655`.
- **Mạng sửa sai:** 2 mạng nhỏ MLP (trọng số nhúng trong file) dự đoán phần sai số còn lại. Mạng chỉ được dùng khi:
  - đầu vào nằm trong vùng dữ liệu đã thấy lúc train;
  - hai mạng đồng ý với nhau (lệch < 0,15 K);
  - phần sửa không vượt 0,25 K;
  - và kết quả chỉ được trộn với hệ số 0,75.

  Các điều kiện này để mạng nơ-ron **không bao giờ phá được** dự đoán vật lý.

### A3. Tìm điểm vận hành rẻ nhất

Với mỗi AHU:
1. Thử mọi tổ hợp (nhiệt độ gió cấp, tỉ lệ gió hồi).
2. **Đảo ngược** mô hình nhiệt để tìm lưu lượng nhỏ nhất và lượng sưởi nhỏ nhất đủ đưa mọi phòng vào dải mục tiêu. Đây là lời giải dạng đóng, không phải tối ưu lặp.
3. Tính chi phí = quạt + chiller + gas + phạt comfort dự đoán, rồi chọn tổ hợp rẻ nhất.
4. Thử cả phương án **tắt hẳn AHU**: nếu khối nhiệt của tòa nhà tự giữ được nhiệt độ thì tắt là rẻ nhất.

"Dải mục tiêu" của mỗi phòng thay đổi theo thời điểm: lúc có người, lúc trống, ban đêm, sắp mở cửa. Phần lớn cải tiến ở các tầng trên thực chất là **thay đổi dải mục tiêu** này một cách thông minh.

---

## 4. Kiến trúc V8: tầng B, Viet1004 (bản nộp 0.00943)

Viet1004 thêm các lớp sau lên cpu_b.

### B1. Lưới tìm kiếm mịn

- cpu_b chỉ thử 11 mức nhiệt độ gió cấp. Viet1004 thử theo **bước 0,5 K từ 285 đến 305 K**.
- Khi ngoài trời mát hơn gió hồi, nó thử thêm các mức gió hồi 0 / 0,2 / 0,4 / 0,55 để tận dụng "làm mát miễn phí" bằng gió ngoài.
- Simulator chặn tỉ lệ gió hồi tối đa ở 0,7, tức luôn có ít nhất 30% gió tươi.

### B2. Gió hồi trộn theo lưu lượng

- cpu_b giả định gió hồi trộn theo diện tích phòng. Simulator thật trộn **theo lưu lượng VAV** của từng phòng.
- Sửa cho đúng thì dự đoán nhiệt độ gió hồi chính xác hơn, và điểm vận hành được chọn sát hơn.

### B3. Nước nóng theo nhu cầu

- Lò hơi tốn gas để giữ bình nước nóng, và **càng nóng thì thất thoát càng lớn**.
- Mỗi bước, nhiệt độ nước được đặt ở **mức thấp nhất vẫn đủ** cấp lượng sưởi đang cần:
  - giữ khoảng 39% dư địa van (`water_headroom = 0.612`) và biên 3,29 K;
  - khi không cần sưởi thì hạ về 310 K;
  - khi van đã mở hết thì quay lại mức mục tiêu 349 K.

### B4. Luật ban đêm

- Lúc đóng cửa, controller so trung bình nhiệt độ ngoài trời 24 giờ qua với mép dưới dải comfort.
- Nếu lạnh hơn **23,7 K** *và* đêm dài hơn 24 giờ (tức trước cuối tuần) thì dùng phương án "đêm lạnh": sưởi trước sớm hơn. Ngược lại dùng phương án "đêm thường".
- Theo đo đạc của Viet1004, dùng phương án lạnh cho mọi đêm thường trong tuần thì tốn hơn.

### B5. Phát hiện ngày lễ

- Ngày lễ không xuất hiện trong observation. Nếu sau giờ mở cửa **không ai đến** trong một số bước nhất định thì cả tòa được thả về chế độ chờ.
- Số bước được tính để xác suất báo nhầm < 1/1000:
  `ceil( ln(0.001) / (số_phòng · ln(1 − 1/36)) )`, giới hạn trong 6–36 bước.
- Chỉ cần có người đến là comfort bật lại ngay.
- Một ngày lễ trị giá khoảng 3% điểm của cả tháng.

### B6. Phát hiện phòng đã về hết người (departure tracker)

Đây là ý tưởng hay nhất của Viet1004.
- **Mỗi người tỏa khoảng 70 W nhiệt.** Khi tổng số người trong tòa giảm 1, phòng vừa có người rời đi sẽ cho **một bước âm** trong sai số dự đoán một bước của mô hình nhiệt.
- Điểm của mỗi phòng ứng viên:
  `err[t+1] − trung_bình(err[t−1], err[t])`, chia cho độ nhiễu riêng của phòng đó.
- Phòng có điểm cao nhất, và cao hơn hẳn phòng thứ hai (`threshold = 2.0`, `gap = 0.5`), được coi là phòng có người vừa đi.
  - Trên dữ liệu train, cách này chọn đúng phòng **90%** số lần.
- Sau 13:00 không còn ai đến nữa, nên mọi lần số người giảm đều là người về. Mỗi phòng có `cap` người: phòng nào đã nhận đủ `cap` lần "rời đi" thì được coi là trống.

### B7. Gate: chỉ nhả khi đủ chắc chắn

- Nhả nhiệt một phòng trống thì tiết kiệm. Nhưng **nhả nhầm phòng còn người thì bị phạt comfort với trọng số 0,6**, rất đắt.
- Vì vậy mỗi lần tracker gắn cờ "phòng trống", một **mô hình boosted tree nhỏ** tính P(phòng thật sự trống) từ 24 đặc trưng:
  - độ mạnh và độ rõ của tín hiệu;
  - sai số, giờ, nhiệt độ ngoài trời;
  - lượng sưởi đang dùng;
  - số phòng cùng AHU đã bị gắn cờ;
  - tỉ lệ người còn lại;
  - và các đặc trưng khác.
- Trong Viet1004:
  - làm mát chỉ được nhả hẳn khi P ≥ 0.987;
  - sưởi chỉ được hạ 1 K khi P ≥ 0.93.

  Hai ngưỡng này là **điểm hòa vốn** tính từ chi phí, không phải con số tune bừa.

### B8. Tune chung bằng CMA-ES

15 thông số được tune cùng lúc trên 20 kịch bản, lợi khoảng 2,5%. Các giá trị dùng trong V8:

| Thông số | Giá trị | Ý nghĩa |
|---|---:|---|
| precondition_hours | 3.17 | Bắt đầu đưa nhiệt độ về dải eco bao lâu trước giờ mở cửa |
| recovery_steps | 2.21 | Kéo nhiệt độ về mục tiêu nhanh hay chậm (số bước) |
| response_scale | 0.789 | Thu nhỏ actuator gain |
| disturbance_rate | 0.655 | Tốc độ học nhiễu |
| comfort_cost | 20204 | Giá của 1 đơn vị vi phạm comfort trong hàm chi phí |
| comfort_margin | 0.053 K | Biên an toàn bên trong dải comfort |
| gas_cost_ratio | 0.378 | Quy đổi giá gas |
| hot_water_target | 349.2 K | Nhiệt độ nước khi cần sưởi mạnh |
| water_margin / headroom | 3.29 K / 0.612 | Nước nóng theo nhu cầu (B3) |
| cold_below | −23.7 K | Ngưỡng "đêm lạnh" (B4) |

---

## 5. Kiến trúc V8: tầng C, phần nhóm phát triển (V5 → V8)

Phần này gồm các thay đổi mà nhóm đo được là có lợi. Mỗi thay đổi đều có lý do vật lý.

### C1. Thả nhiệt hoàn toàn ban đêm và cuối tuần (từ V5)

- Viet1004 giữ "sàn" ban đêm 275 K và "trần" 308 K. Hậu quả: đêm mùa đông AHU thỉnh thoảng bật để giữ sàn, và **mỗi lần bật phải hút 30% gió tươi âm độ** rồi sưởi nóng nó lên.
- V5 hạ sàn về **240 K** và nâng trần lên **322 K**. Ý tưởng lấy từ phân tích `penalty_audit` (Ahmad Dweikat, MIT) và CtrlX (Semyon Morev).
- Thực tế tòa không bao giờ lạnh tới 240 K qua một đêm. Sàn thấp như vậy chỉ có nghĩa là **"đừng bật máy khi không cần"**, và việc sưởi lại được dồn hết cho giai đoạn sưởi trước buổi sáng.

### C2. Nới giới hạn tụt nhiệt phía lạnh từ −5 K lên −8 K mỗi bước (từ V5, ý tưởng của CtrlX)

- Mô hình dự đoán độ "tụt tự nhiên" của mỗi phòng nhưng giới hạn trong ±5 K mỗi bước.
- Ở −35 °C, phòng lớn có tường ngoài thật sự tụt 3,2–3,5 K do vỏ ngoài, cộng 2,5–3 K không mô hình hóa được. Giới hạn −5 K bị chạm, controller **xin thiếu khoảng 3 kW sưởi mỗi phòng**, và phòng nằm dưới dải comfort hàng giờ.
- Nới phía lạnh lên −8 K giải quyết việc này. Ở thời tiết ôn hòa thay đổi này không có tác dụng gì, vì giới hạn không bao giờ bị chạm.

### C3. Sưởi trước buổi sáng khi đêm lạnh sâu (V5, làm mượt ở V8)

**Vấn đề:** sau C1, đêm rét đậm có thể làm phòng tụt xa dưới dải comfort. Ví dụ ở `hard/train_7/fairbanks_1`, lúc 3h sáng phòng thường thấp hơn mép dưới comfort trung bình khoảng 10–12 K, có đêm tới 32 K.

Nếu chỉ sưởi theo lịch thường (bắt đầu ~1h trước giờ mở cửa) thì 6h sáng vẫn chưa đủ ấm. Nếu sưởi theo một bước nhảy lớn thì lò hơi bị dồn tải đột ngột.

**Cách làm của V8:**
1. **Lúc 3 giờ trước giờ mở cửa** (03:00), đo khoảng thiếu nhiệt `gap = comfort_lo − T_phòng` của từng **nhóm phòng cùng AHU**.
2. Chỉ những nhóm có `gap trung bình ≥ 8,5 K` hoặc `gap lớn nhất ≥ 15 K` mới bật chế độ sưởi sớm.
   - Ngưỡng này đến từ quan sát: đêm thường ở `train_1/fairbanks_1` có gap trung bình ≤ 6,5 K, còn đêm rét sâu ở `train_7/fairbanks_1` là 9,7–12,2 K. Hai nhóm tách nhau rõ ràng về mặt vật lý.
3. Mục tiêu nhiệt độ tăng **tuyến tính**:
   - điểm xuất phát là `min(0,4·T_03h + 0,6·eco_lo, eco_lo)`;
   - điểm đích là `comfort_lo + margin`;
   - hoàn thành lúc **05:24**, tức 36 phút trước giờ mở cửa;
   - nhịp kéo về mục tiêu là `recovery = 1,25` bước, nhanh hơn bình thường.
4. Trên 30 ngày, chế độ này bật 6/30 ngày ở `train_1/fairbanks_1` (chủ yếu sáng thứ Hai sau cuối tuần) và 21/30 ngày ở `train_7/fairbanks_1`.

### C4. Gate whitened và 2 bậc nhả làm mát (V8, đây là bước tạo ra 0.00935)

**Vấn đề với tracker cũ:** sai số dự đoán của mô hình nhiệt **có tự tương quan**. Nắng, khối nhiệt và gió làm sai số trôi chậm qua nhiều bước, nên bước âm do một người rời đi bị lẫn vào sự trôi này.

**Whitening AR(1):** thay vì dùng thẳng sai số `e_t`, tracker dùng phần "mới" của nó:

```
ẽ_t = e_t − φ · e_{t−1}        (φ ước lượng online cho từng phòng)
```

Phần trôi chậm bị loại bỏ, nên bước âm do người rời đi **nổi bật hẳn lên**. Cách làm giống "whitening" trong xử lý tín hiệu.

**Train lại gate cho tín hiệu mới:**
- Dữ liệu: **3.416 lần rời phòng** thu từ 12 kịch bản (6 tòa × 2 vùng khí hậu × 14 ngày), chạy với `whiten=True`.
- Mô hình: `HistGradientBoostingClassifier(max_depth=3, lr=0.05, 120 cây, min_samples_leaf=60, L2=5)`, chuyển sang NumPy thuần để chạy không cần sklearn.
- Kiểm định trung thực bằng **leave-one-building-out**: mỗi lần bỏ hẳn một tòa ra để thử.

  | Ngưỡng | Precision | Recall |
  |---:|---:|---:|
  | P ≥ 0.987 | 99,38% | 61,8% |
  | P ≥ 0.978 | 99,24% | 71,5% |
  | P ≥ 0.960 | 99,11% | 81,2% |

**Bậc thang nhả làm mát:** `cool = [[0.960, +2 K], [0.978, nhả hẳn]]`.
- P ≥ 0.960: trần nhiệt độ của phòng được nâng 2 K. Nếu đoán sai thì người trong phòng chỉ hơi ấm hơn, phạt nhỏ.
- P ≥ 0.978: phòng được nhả hẳn, không làm mát nữa.
- Phía sưởi giữ nguyên mức thận trọng: `heat = [[0.93, −1 K]]`.
  - Thử hạ 2 K thì `train_7/fairbanks_1` bị phạt comfort, nên đã bỏ.

**Phần "nhả cả tòa sau 13:00 khi 2 bước liên tiếp không còn ai"** cũng có trong V8. Nhưng ở V9, chạy đủ 30 ngày cho thấy bỏ phần này đi thì kết quả giống hệt đến từng bit. Tức là nó **không bao giờ có tác dụng**, vì luật ngày lễ và gate đã xử lý các trường hợp đó.

---

## 6. Một ngày làm việc của V8 (dùng để thuyết trình)

| Giờ | V8 đang làm gì |
|---|---|
| 19:00 | Hết giờ làm. Dải mục tiêu mở rộng thành 240–322 K. Hầu hết AHU **tắt**, nước nóng hạ về 310 K. |
| 19:00–03:00 | Tòa trôi tự do. Không ai ở đó nên không có phạt comfort. Chỉ trả tiền cho những gì thật sự phải bật. |
| 03:00 | Đo độ lạnh của từng nhóm phòng. Nhóm nào lạnh sâu thì bắt đầu sưởi trước theo dốc mượt. |
| ~02:50 → 06:00 | Các nhóm còn lại được đưa dần về dải eco rồi dải comfort (`precondition_hours = 3,17`, luật ban đêm). |
| 06:00 | Mở cửa. Phòng đã ở trong dải 294–297 K. Mỗi 5 phút MPC chọn điểm vận hành rẻ nhất cho từng AHU. |
| 06:00–... | Nếu không ai đến sau ngưỡng số bước, coi là **ngày lễ** và thả cả tòa. |
| Chiều | Mỗi lần số người giảm: tracker tìm phòng vừa có người rời đi, gate cho xác suất, rồi **nhả làm mát** (+2 K hoặc nhả hẳn) hoặc **hạ sưởi 1 K**. |
| 19:00 | Vòng lặp lại. Cuối tuần là một "đêm" dài 2 ngày. |

---

## 7. Phương pháp đánh giá

### 7.1. Bộ 46 bài thử

| Nhóm | Số bài | Nội dung |
|---|---:|---|
| train30 | 30 | 6 tòa train × 5 dải thời tiết, đúng bộ kịch bản của starter kit |
| hard16 | 16 | 10 tổ hợp khó (tòa đã biết × thời tiết rét hoặc khác) + **6 tòa lạ** do generator của starter kit tạo thêm (stress_1…6) |

- Mỗi bài chạy **đủ 30 ngày (8640 bước)**, đúng như cách chấm.
- Kết quả 7 ngày nhiều lần **không giữ được khi chạy 30 ngày**, ví dụ `phoenix_5` lợi 2,5% sau 7 ngày nhưng gần như không đổi sau 30 ngày. Vì vậy mọi kết luận cuối cùng đều dựa trên 30 ngày.
- Hạ tầng: 6 VPS chạy song song, mỗi bản mất khoảng 1–1,5 giờ cho cả 46 bài. Mỗi kịch bản 30 ngày mất 7–30 phút.
- Ngoài ra nhóm tự tạo **9 kịch bản "điều kiện lạ"** để kiểm tra độ bền:
  - thời tiết tháng 12 có Giáng sinh, ở Fairbanks, Minneapolis, Denver, Atlanta, Singapore;
  - kịch bản bắt đầu vào thứ Tư nửa đêm;
  - tòa lớn theo kích thước mặc định của generator (400–700 m).

  Không có bài nào bị vỡ, phạt comfort ≤ 4,1%.

### 7.2. Quy đổi điểm local sang điểm Kaggle

| Bản | Public LB | train30 local | LB / train30 |
|---|---:|---:|---:|
| V8 | 0.00935 | 0.006624 | 1,4115 |
| V10 | 0.00937 | 0.006612 | 1,4171 |
| V11 | 0.00937 | 0.006613 | 1,4169 |
| V9 | 0.00939 | 0.006633 | 1,4157 |
| V5 | 0.00940 | 0.006645 | 1,4145 |
| HBD | 0.00946 | 0.006657 | 1,4211 |

- **train30 dự đoán LB tốt nhất**: tương quan r = 0,86 qua 6 bản.
- Nhóm **hard16 và nhóm bài rét xếp hạng gần như ngược với LB**. HBD tốt nhất ở hard16 nhưng tệ nhất trên LB. Vậy đề ẩn không nặng về rét đậm.
- Kaggle làm tròn điểm tới 5 chữ số, nên chênh 0.00001–0.00002 (0,1–0,2%) có thể chỉ là sai số làm tròn.

### 7.3. Kết quả 30 ngày của V8 so với V5

| Nhóm | V8 | V5 | Chênh | V8 thắng |
|---|---:|---:|---:|---:|
| train30 | **0.006624** | 0.006646 | −0,32% | 18/30 |
| hard16 | **0.011935** | 0.012015 | −0,67% | 12/16 |
| 6 tòa lạ | **0.006027** | 0.006062 | −0,58% | 3/6 |
| all46 | **0.008471** | 0.008513 | −0,49% | 30/46 |

Thắng nhiều nhất:

| Bài | Chênh so với V5 | Ghi chú |
|---|---:|---|
| `phoenix_8` | −3,5% | |
| `stress_6/fairbanks_6` | −2,5% | |
| `fairbanks_4` | −2,4% | |
| `phoenix_3` | −2,2% | |
| `fairbanks_2` | −2,2% | comfort 0.00020 → 0.00008 |
| `stress_2/denver_1` | −1,7% | |

Thua nhiều nhất:

| Bài | Chênh so với V5 | Comfort, V5 → V8 |
|---|---:|---|
| `train_7/singapore_6` | +4,2% | 0.00005 → 0.00028 |
| `stress_5/atlanta_7` | +2,8% | 0.00005 → 0.00010 |
| `singapore_7` | +0,7% | |

Ở các bài thua, gate whitened nhả nhầm phòng còn người trong khí hậu nóng ẩm.

**Điểm đáng chú ý:**
- Trên local, gate whitened chỉ lợi khoảng 0,1–0,3% và còn gây phạt comfort ở singapore_6.
- Nhưng trên đề ẩn nó lợi **0,4%** so với V9, bản giống hệt V8 trừ phần gate.
- Giả thuyết: đề ẩn có nhiều giờ cần làm mát hơn, và ở đó việc nhả làm mát sớm, chính xác (bậc 0.960) có giá trị.

---

## 8. Những gì đã thử và **không** hiệu quả

Biết cái gì không được cũng quan trọng như biết cái gì được. Mỗi mục dưới đây đã được đo.

| Ý tưởng | Kết quả | Lý do |
|---|---|---|
| Làm mát trước đỉnh giá (10:30–12:00) ở Phoenix | Tệ hơn 4–10% | Nhiệt qua vỏ ngoài và 30% gió tươi nóng lớn hơn mức tăng giá TOU 11% |
| Làm mát bằng gió ngoài trời ban đêm ở vùng nóng | Hòa vốn | Tiền quạt ban đêm bằng đúng phần tiết kiệm chiller ban ngày |
| Hạ trần ban đêm từ 308 xuống 304 K | Tệ hơn 3,9% (phoenix_4) | Chiller làm mát tòa trống cả cuối tuần |
| Làm mát trước muộn hơn (05:00 → 05:27) | Tệ hơn | Khối nhiệt ấm hơn, bị phạt comfort lúc 06:00 |
| Gate nhiều bậc, ngưỡng thấp (0.94/0.945/0.95) | Tệ hơn | Nhả nhầm phòng còn người, bị phạt comfort ×0,6 |
| Hạ sưởi 2 K thay vì 1 K khi P ≥ 0.93 hoặc 0.985 | Tệ hơn 3% ở bài rét | Sưởi thiếu cho phòng còn người |
| Học online hệ số phòng bằng RLS vòng kín | Tệ gấp 2–3 lần | Nhiễu tương quan với điều khiển, ước lượng bị lệch |
| Lưới AHU mịn 1 K + thêm gió tươi | Tệ hơn ở bài rét | Thêm gió −25 °C |
| Kéo nhiệt về mục tiêu nhanh hơn (recovery 1,4) | Tệ hơn | Lưu lượng lớn hơn kéo thêm gió lạnh vào |
| "Đốt sưởi" theo kiểu bật tắt (+1,6 K) | Tệ hơn ở cả 4 bài | Nhiệt độ cao hơn thì thất thoát qua vỏ ngoài lớn hơn |
| Đổi riêng từng thông số tune (gas ratio, margin, hot water...) | ≈ 0 | Các thông số đã nằm trên một vùng phẳng |
| Tăng tỉ lệ gió hồi trên 0,7 | Không làm được | Simulator chặn ở 0,7 |
| Ghép HBD + V-series theo nhiệt độ lúc bắt đầu | Train30 không lợi | HBD chỉ mạnh ở rét, mà rét không quyết định LB |

**Không dùng:** khai thác lỗi tính tiền của bình nước nóng ("Hot Storage"). Có notebook công khai dùng cách này để đạt 0.00744, chính tác giả thừa nhận là khai thác lỗi. Điều này trái tinh thần cuộc thi, và ban tổ chức sẽ chạy lại các bài top.

---

## 9. Bài học rút ra

1. **Đánh giá đúng thước đo.** Chạy đủ 30 ngày, đủ 46 bài, và kiểm chứng bằng điểm Kaggle thật. Kết quả 7 ngày và bài lạnh khó đã nhiều lần đánh lừa.
2. **Điểm nằm ở năng lượng, không phải comfort.** Mọi cải tiến lớn đều là "đừng bật máy khi không cần": thả nhiệt ban đêm, nhả phòng trống, nước nóng theo nhu cầu.
3. **Comfort rất đắt khi sai.** Trọng số 0,6 nghĩa là mọi việc nhả nhiệt phải kèm xác suất được hiệu chỉnh và ngưỡng hòa vốn.
4. **Xử lý tín hiệu đơn giản có thể đáng giá hơn mô hình phức tạp.** Một phép whitening AR(1) một dòng cộng với train lại gate mang lại lợi ích lớn nhất trên LB.
5. **Mọi thay đổi phải có lý do vật lý,** ví dụ ngưỡng 8,5 K / 15 K đến từ việc tách đêm thường và đêm rét sâu. Như vậy kết quả mới tổng quát hóa được sang tòa lạ.

---

## 10. Sau V8 (đến ngày 11/12)

| Bản | Thay đổi | train30 | LB |
|---|---|---:|---:|
| V9 | V5 + dốc sưởi trước của V8, gate cũ | 0.006633 | 0.00939 |
| V10 | V9 + hệ số làm mát 0,85 + sưởi trước ngắn hơn khi lạnh vừa + sưởi nhẹ 1,5h trước giờ mở cửa | 0.006612 | 0.00937 |
| V11 | V10, chỉnh hệ số và ngưỡng | 0.006613 | 0.00937 |
| V13 | V11 + bậc làm mát (không whitened) + chặn hệ số làm mát sát mép trên | 0.006616 | chưa có điểm |
| V14 | **V13 + đúng gate whitened của V8** | 0.006615 | chưa có điểm (dự đoán 0.00934–0.00937) |

V14 là phép thử trực tiếp: lợi của gate V8 trên đề ẩn có cộng được với các cải tiến của V10–V13 không.

---

## 11. Nguồn và giấy phép

| Thành phần | Tác giả | Giấy phép |
|---|---|---|
| cpu_b: mô hình nhiệt, MLP sửa sai, MPC một bước | Daniel Wu | Apache-2.0 |
| Viet1004 "Read Between the Lines": lưới mịn, gió hồi, luật đêm, ngày lễ, tracker, gate, tune | Viet1004 | Apache-2.0 |
| CtrlX: giới hạn tụt nhiệt −8 K, phân tích thả nhiệt ban đêm | Semyon Morev | Apache-2.0 |
| penalty_audit: phân tích sàn 240 / trần 322 | Ahmad Dweikat | MIT |
| Thả nhiệt, sưởi trước theo độ lạnh, gate whitened + bậc thang (V5–V8) | Nhóm (cùng trợ lý AI) | — |

File nộp là một file Python duy nhất: NumPy cộng thư viện chuẩn, không internet, không ID kịch bản, không ngày tháng cứng. Trọng số mạng và gate được nhúng trong file và giải nén thẳng trong bộ nhớ.

---

## 12. Câu hỏi hay gặp khi thuyết trình

**Có dùng reinforcement learning không?**
Không train RL end-to-end. Controller là MPC dựa trên vật lý, có 2 thành phần học máy nhỏ: mạng MLP sửa sai mô hình, và cây boosted cho xác suất phòng trống. Cả hai đều có rào chắn an toàn. Lý do: chỉ có 30 kịch bản train, mà phải tổng quát hóa sang tòa lạ. Mô hình vật lý suy ra từ hình học tòa nhà tổng quát hóa tốt hơn.

**Làm sao biết phòng nào có người khi cảm biến chỉ đếm tổng số người?**
Dùng nhiệt: mỗi người tỏa khoảng 70 W. Khi tổng số người giảm, phòng vừa có người rời đi lạnh đi một chút so với dự đoán. Whitening làm tín hiệu này rõ hơn, và gate quyết định có đủ chắc chắn để nhả hay không.

**Tại sao không tune thêm để giảm điểm?**
Đã thử. Đổi riêng từng thông số chỉ thay đổi khoảng 0%, vì các thông số đã nằm trên vùng phẳng. Theo phân tích của penalty_audit, ngay cả khi biết trước hoàn hảo phòng nào có người cũng chỉ lợi khoảng 6,5%.

**Có chắc không overfit vào 30 kịch bản train không?**
- Gate được kiểm định bằng leave-one-building-out.
- Có 6 tòa lạ và 9 kịch bản điều kiện lạ để kiểm tra.
- Tỉ lệ LB/train30 ổn định ở 1,41–1,42 qua 6 bản.
