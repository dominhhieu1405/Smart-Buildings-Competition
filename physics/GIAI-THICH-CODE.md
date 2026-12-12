# Giải thích chi tiết `policy.py` — từ nhỏ đến lớn

Tài liệu đi theo thứ tự: **(A) bối cảnh vật lý** → **(B) từng dòng code từ trên xuống** →
**(C) ghép lại thành một bước điều khiển hoàn chỉnh, có ví dụ số** → **(D) câu hỏi hay gặp khi thuyết trình**.
Số dòng (`Lxx`) khớp với file `policy.py` bản v2 (515 dòng).

---

## A. Bối cảnh: điều khiển cái gì, bị chấm thế nào

### A1. Tòa nhà trong simulator

```
            gió ngoài (T_ngoài)
                 │ ≥30%
   gió hồi ──►[ TRỘN ]──►[ GIÀN LẠNH ]──►[ QUẠT ]──► ống gió chung của 1 AHU
   (≤70%)      T_trộn       T_cấp=min(T_trộn, setpoint)       │
                                                     ┌────────┼────────┐
                                                   [VAV 1]  [VAV 2] … [VAV n]   ← mỗi phòng 1 VAV
                                                   damper   damper     damper    (lưu lượng gió)
                                                   van sưởi van sưởi   van sưởi  (nước nóng từ nồi hơi)
                                                     │        │          │
                                                   phòng 1  phòng 2    phòng n
```

- **AHU** (Air Handling Unit): bật/tắt, nhiệt độ gió cấp (285–305 K), áp quạt (0–2000 Pa),
  tỉ lệ gió hồi (simulator kẹp tối đa 0.7). AHU **chỉ làm lạnh được**, không sưởi được:
  gió cấp = min(gió trộn, setpoint).
- **VAV** của từng phòng: damper (10–100%) quyết định lưu lượng; van nước nóng (0–100%)
  quyết định sưởi thêm (reheat) ngay trước khi gió vào phòng.
- **Hệ nước nóng**: nhiệt độ nước (310–350 K), chênh áp bơm (0–20 bar), bật/tắt.

Mỗi bước = 5 phút. Một tháng = 8640 bước.

### A2. Hàm thưởng (đọc từ code simulator)

Mỗi bước: `reward = −(0.6·comfort + 0.2·tiền + 0.2·carbon)`; điểm = trung bình `−reward`.

- **comfort**: chỉ tính khi **có người**, trung bình theo số người. Một phòng lệch `d` K khỏi dải
  [nhiệt sưởi, nhiệt làm mát] mất `d/5` năng suất (tuyến tính tới 5 K, sau đó `1 + ((d−5)/5)²`).
- **tiền**: (tiền điện + tiền gas) / (tiền nếu chạy tối đa 80 kW điện + 205 kW gas mỗi AHU).
- **carbon**: tương tự, chia cho carbon tối đa.

Hệ quả tính tay: 1 kW gas "đắt" bằng khoảng **một nửa** 1 kW điện (gas rẻ tiền nhưng nhiều carbon),
và **1 K lệch ở 1 phòng ≈ 5 kW điện** (với tòa 39 phòng, 4 AHU). Comfort quan trọng nhưng không vô hạn.

### A3. Phương trình nhiệt của một phòng

Simulator giải lưới sai phân hữu hạn dạng **ẩn** (implicit). Gộp cả phòng thành 1 nút:

```
C·(T_sau − T_trước)/Δt = K·(S − T_sau) + G·(T_cấp − T_sau) + Q_trong
```
- `C` nhiệt dung không khí phòng, `Δt = 300 s`
- `K·(S − T_sau)`: trao đổi với khối nhiệt (sàn, đồ đạc, tường) có nhiệt độ `S`
- `G·(T_cấp − T_sau)`: nhiệt gió mang vào; `G = lưu lượng × ρ·cp` (kW/K)
- `Q_trong`: người, máy, nắng…

Chia cho `C/Δt`, đặt `r = Δt/C`, `a = r·K`, gom phần chưa biết vào `c`:

```
T_sau − T_trước = c − a·(T_sau − 295) + r·G·(T_cấp − T_sau)          (★)
```
(Trừ 295 chỉ để số `c` nhỏ, dễ học.) Đây là **phương trình xương sống** của cả code.

---

## B. Từng dòng code

### B1. Docstring (L1–26)
Tóm tắt 4 việc làm mỗi bước. Không chạy gì.

### B2. Import và môi trường (L28–45)

| Dòng | Làm gì | Vì sao |
|---|---|---|
| L28–31 | `math, os, re, sys` | thư viện chuẩn |
| L33–34 | đặt `OMP_NUM_THREADS=1`… nếu chưa đặt | mỗi kịch bản chỉ nên dùng 1 nhân; numpy không tự mở nhiều luồng |
| L36 | `import numpy as np` | tính toán vector |
| L39–41 | tìm thư mục dữ liệu cuộc thi trong 2 đường dẫn Kaggle hay gặp; không có thì `None` | `next(..., None)` = lấy cái đầu tiên tồn tại |
| L42–43 | nếu có thì chèn vào **đầu** `sys.path` | để `import kaggle_evaluation` tìm được gói của cuộc thi |
| L45 | `from kaggle_evaluation import smart_buildings_inference_server` | lớp `Policy` gốc và server chấm bài |

Trên SB Runner, `kaggle_evaluation` là bản giả lập (shim) nên L43 không cần.

### B3. Hằng số vật lý (L47–57)

Tất cả lấy từ file cấu hình và code của simulator.

| Hằng | Giá trị | Ý nghĩa |
|---|---|---|
| `RHO_CP` | 1.2·1006/1000 = 1.2072 | kJ/(m³·K). Lưu lượng 1 m³/s gió mang `1.2072 kW` cho mỗi K chênh. Đổi m³/s → kW/K: nhân `RHO_CP` |
| `VAV_MAX_FLOW` | 2.0 m³/s | lưu lượng 1 VAV khi damper 100%, áp 2000 Pa |
| `AHU_MAX_FLOW` | 20 m³/s | trần tổng lưu lượng 1 AHU |
| `P_MAX, P_MIN` | 2000, 200 Pa | áp tĩnh; khi AHU chạy, simulator không cho xuống dưới 200 |
| `FAN_EFF` | 0.9 | hiệu suất quạt: điện quạt = lưu lượng·áp/0.9 |
| `COP` | 3.5 | máy lạnh: điện = nhiệt lấy đi / 3.5 |
| `DAMPER_MIN` | 0.1 | damper không đóng dưới 10% (thông gió bắt buộc) |
| `REC_MAX` | 0.7 | tối đa 70% gió hồi → luôn ≥30% gió tươi |
| `COIL_MAX_T` | 308.15 K | giàn sưởi không đẩy gió quá 35 °C |
| `WATER_KW_PER_K` | 4180·0.108/3600 = 0.1254 | van mở 100% cho `0.108·√dp` m³/**giờ** nước; nhân nhiệt dung nước → kW/K, còn thiếu thừa số `√dp` |

Công thức lưu lượng VAV trong simulator: `lưu lượng = damper · 2 · √(P/2000)`.

### B4. Giá và carbon (L59–64)

- `ELEC_PRICE_WEEKDAY`: 24 giá trị cent/kWh: 0–5h 16, 6–11h 18, 12–18h 20, 19–23h 16. Cuối tuần 16 cả ngày.
- `ELEC_CARBON`: 24 giá trị kg/MWh (copy bảng của simulator, làm tròn).
- `GAS_PRICE = 8/293.07`: giá gas ~8 $/nghìn ft³, 1 nghìn ft³ ≈ 293 kWh → ~0.027 $/kWh
  (giá thật đổi theo tháng 6.7–9.0; lấy trung bình vì policy không biết tháng).
- `GAS_CARBON = 53.12/293.07 ≈ 0.181` kg/kWh.

### B5. Tham số chỉnh được (L68–88)

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `MARGIN` | 0.15 K | nhắm vào trong dải, cách mép 0.15 K, phòng sai số mô hình |
| `FLOOR_K` | 280 K | không có người: không để phòng lạnh hơn 7 °C |
| `CEIL_K` | 305 K | không có người: không để nóng hơn 32 °C |
| `RAMP_K_PER_H` | 4 K/giờ | dốc làm ấm/mát trước giờ mở cửa |
| `UNOCC_W` | 0.3 | lúc vắng người, vượt sàn/trần bị phạt bằng 30% phạt thật |
| `HOLIDAY_HOUR` | 7.5 | 7h30 ngày làm việc mà chưa ai tới → coi là nghỉ |
| `LEAVE_HOUR` | 13 | sau 13h mà về hết → thả nổi |
| `WATER_MARGIN` | 4 K | đặt nước nóng hơn mức cần 4 K |
| `WATER_PREHEAT` | 335 K | đun sẵn nước trước giờ mở cửa (mùa sưởi) |
| `REC_OPTIONS` | 0.7, 0.45, 0.2, 0 | các tỉ lệ gió hồi được thử |
| `SP_STEP` | 1 K | bước lưới nhiệt độ gió cấp |
| `A0` | 0.5 | giá trị đầu của `a` |
| `KF_R` | 0.01 K² | phương sai nhiễu đo (độ lệch ~0.1 K) |
| `KF_QC` | 0.003 | mỗi bước `c` được phép trôi ~0.055 K |
| `KF_QC_JUMP` | 0.1 | khi lịch / có người đổi, `c` được phép nhảy ~0.3 K |
| `KF_QA, KF_QR` | 1e-6 | `a`, `r` gần như hằng số |
| `A_LIM, R_LIM` | (0, 2), (0.03, 5)×r0 | chặn trên/dưới để mô hình không "điên" |

Bốn tham số đã chỉnh bằng thử nghiệm (fairbanks_1 + phoenix_4, 30 ngày): sàn 285→280 (−1.7%), dốc 2→4 (−1.3%), lề 0.3→0.15 (−1.2%), trần 302→305 (−0.9%).

### B6. `__init__` — đọc thông tin tòa nhà (L90–191)

**L91–99** — lưu metadata:
- `names`: danh sách tên từng ô trong vector quan sát; `fidx`: tên → vị trí (tra nhanh).
- `n_cont`, `n_disc`: số lệnh liên tục / rời rạc phải trả về.
- `comfort`: dải comfort, vd (294, 297) K.
- `start_h`, `end_h`: 6h, 19h.

**L101–102** — nhiệt độ phòng trong obs đã **chuẩn hóa**: `(T − 295)/5`. Lưu mean=295, std=5 để đổi lại.

**L104–109** — vị trí các ô cần đọc:
- `hod_sin/cos_000`: giờ trong ngày dạng (sin, cos) của góc; `dow_sin/cos_000`: ngày trong tuần.
- `num_occupants`: tổng số người cả tòa (không biết từng phòng).
- `comfort_mode_now`: đang trong giờ comfort hay không.
- `i_tw`: nhiệt độ nước nóng thực tế (K, không chuẩn hóa).
- `oat_any`: một cảm biến nhiệt độ ngoài trời bất kỳ (dự phòng).

**L111–115** — vị trí các lệnh AHU: `temp_indices` (nhiệt gió cấp), `pressure_indices`
(áp của từng AHU, **phần tử cuối là áp bơm nước**), `recirculation_indices`; `zone_action_indices`:
VAV → {damper, van}.

**L117–121** — `num()` lấy số trong tên ("ahu_10" → 10) để sắp xếp đúng thứ tự 1, 2, …, 10
(sắp theo chữ sẽ ra 1, 10, 2…). Thứ tự AHU phải khớp thứ tự `temp_indices`.

**L123–146** — vòng lặp dựng danh sách phòng:
- `room_7` ↔ `VAV_7` (mỗi phòng một VAV).
- L131: bỏ phòng thiếu cảm biến hoặc thiếu lệnh (không điều khiển mù).
- L133: `zl` lưu **số thứ tự toàn cục** của phòng (0, 1, 2, …) để mỗi AHU biết phòng nào của mình.
- L134–138: lưu vị trí ô nhiệt độ, setpoint sưởi, setpoint làm mát, damper, van (thiếu thì −1).
- L139–146: mỗi AHU là một dict: danh sách phòng, vị trí lệnh nhiệt/áp/gió hồi, chỉ số bật/tắt
  (`disc = i`), cảm biến nhiệt ngoài trời riêng.

**L147–155** — chuyển sang mảng numpy cho nhanh; `nz` = số phòng.
- `water_t_idx`: lệnh nhiệt độ nước nóng.
- `water_p_idx`: áp bơm = phần tử **cuối** của `pressure_indices` (nếu có nhiều hơn số AHU).
- `water_disc`: lệnh bật/tắt hệ nước = phần tử rời rạc **cuối**.

**L158–172** — `rng(suffix, default)`: tìm trong metadata chuẩn hóa hành động dải giá trị gốc
(min, max) của từng loại lệnh, theo đuôi tên. Không có thì dùng giá trị mặc định đã biết.
Mọi lệnh gửi đi phải quy về [−1, 1] theo dải này.

**L173–174** — `wcap` = kW/K tối đa nước có thể mang qua 1 van khi mở hết và bơm chạy áp cao nhất:
`0.1254·√20 = 0.561 kW/K`.

**L177** — `w_comf = 0.6/5/nz`: điểm phạt cho 1 K lệch của 1 phòng.
0.6 = trọng số comfort; 1/5 = mất 20% năng suất mỗi K; chia `nz` vì comfort là trung bình
(không biết người ngồi phòng nào nên coi như chia đều).

**L178** — lưới setpoint gió cấp: 285, 286, …, 305 (21 giá trị).

**L181–190** — giá trị đầu của `r`:
- Đếm ô sàn trong `floor_plan` (giá trị 0 = không gian trong nhà), mỗi ô 0.2×0.2 = 0.04 m²,
  nhân số tầng, chia số phòng → diện tích trung bình một phòng.
- Nhiệt dung không khí 1 m² sàn cao 3 m: `3 m·1.2 kg/m³·1005 J/kgK ≈ 3.618 kJ/K`.
- `r0 = 300 s / (3.618·A)` K/kW. Vd A=150 m² → r0 ≈ 0.55: cấp 1 kW trong 5 phút thì phòng ấm thêm 0.55 K.
- `try/except` + kẹp [20, 400] m²: nếu đếm sai thì vẫn ra con số hợp lý; Kalman sẽ sửa sau.

**L191** — gọi `reset()` để khởi tạo trạng thái.

### B7. `reset` — trạng thái ban đầu (L194–209)

- `theta` (nz×3): với mỗi phòng `[c, a, r]` = `[0, 0.5, r0]`.
- `P` (nz×3×3): **ma trận hiệp phương sai** của Kalman = "độ không chắc chắn" về `[c, a, r]`.
  Đường chéo: c ±0.7, a ±0.3, r ±60%. Càng lớn → Kalman càng tin dữ liệu mới.
- `prev_T`: nhiệt độ quan sát lần trước; `hist`: 2 lệnh gần nhất; `prev_flags`: trạng thái lịch lần trước.
- `day`, `seen_occ`: theo dõi trong ngày đã thấy người chưa.
- `tw_hold`: nhiệt độ nước đang giữ; `steps_since_heat`: bao lâu rồi không sưởi.

### B8. `_norm` — quy đổi lệnh (L212–215)

`x_chuẩn = (x − min)/(max − min)·2 − 1`, kẹp [−1, 1]. Vd setpoint 290 K trong dải 285–305 → −0.5.

### B9. `_weights` — giá 1 kW (L217–227)

Tái hiện hàm thưởng: chi phí bước = 0.2·tiền/tiền_max + 0.2·carbon/carbon_max.
- `pe`: giá điện giờ này ($/kWh); cuối tuần 0.16.
- `ce`: carbon điện kg/kWh.
- `max_cost = n·(80·pe + 205·pg)`: tiền 1 giờ nếu chạy tối đa (80 kW điện, 205 kW gas mỗi AHU).
- `max_carb` tương tự.
- `we` = điểm phạt cho 1 kW điện; `wg` = cho 1 kW gas. (Thời gian bước triệt tiêu vì cả tử và mẫu cùng nhân Δt.)

Ví dụ 4 AHU, 8h sáng: `we ≈ 5.6·10⁻⁴`, `wg ≈ 2.7·10⁻⁴` → gas ≈ ½ điện.

### B10. `_predict` — dự đoán 1 bước (L229–231)

Giải (★) theo `T_sau`. Viết `G·T_cấp = G·T_gió_AHU + Q_sưởi`:
```
T_sau·(1 + a + r·G) = T + c + 295·a + r·(G·T_gió + Q)
T_sau = (T + c + 295a + r(G·Tsa + Q)) / (1 + a + rG)
```
Đúng một dòng code L231. `zones` cho phép chỉ tính một nhóm phòng.

### B11. `_kalman` — học `c, a, r` (L233–249)

Viết lại (★) thành dạng tuyến tính theo tham số:
```
y = T1 − T0  =  1·c  +  (−(T1−295))·a  +  u·r ,   u = G·Tsa + Q − G·T1
     ↑ đo được     ↑ h[0]        ↑ h[1]         ↑ h[2]
```
`u` = nhiệt (kW) gió thực sự đưa vào phòng. Vậy mỗi bước là **một phép đo tuyến tính** `y = h·θ + nhiễu`
→ dùng Kalman (bản "bình phương tối thiểu đệ quy có quên dần").

| Dòng | Công thức | Ý nghĩa |
|---|---|---|
| L235 | `u` | nhiệt gió đưa vào |
| L236 | `h = [1, −(T1−295), u]` | vector hồi quy, mỗi phòng một hàng |
| L237 | `y = T1 − T0` | nhiệt độ đã thay đổi bao nhiêu |
| L239 | `Ph = P·h` | |
| L240 | `S = hᵀPh + R` | phương sai dự đoán của `y` |
| L241 | `K = Ph/S` | **độ lợi Kalman**: sửa tham số nhiều hay ít |
| L242 | `e = y − h·θ` kẹp ±1.5 K | sai số dự đoán; kẹp để 1 quan sát bất thường không phá mô hình |
| L243 | `θ += K·e` | sửa tham số |
| L244 | `P −= K·(Ph)ᵀ` | đã học thêm → bớt không chắc chắn |
| L245–247 | cộng nhiễu quá trình | cho phép tham số thay đổi theo thời gian: `c` trôi nhanh (nhảy mạnh khi lịch/người đổi), `a, r` gần như cố định |
| L248–249 | kẹp `a ∈ [0,2]`, `r ∈ [0.03, 5]·r0` | an toàn |

`np.einsum` = nhân ma trận cho tất cả phòng cùng lúc (không cần vòng for).

### B12. `_solve_zones` — giải ngược mô hình (L252–295) ⭐

Đầu vào: phòng `zs`, nhiệt độ hiện tại `T`, **nhiều phương án** gió cấp `Tsa` (cột C×1), lưu lượng tối
thiểu `Gmin`, nhiệt độ nước `Tw`, dải mục tiêu `[lo_t, hi_t]`. Đầu ra ma trận C×Z: lưu lượng `G`,
nhiệt sưởi `Q`, nhiệt độ dự đoán `T1` — cho **mọi phương án × mọi phòng cùng lúc**.

**L255–259** — chuẩn bị: `base = T + c + 295a`, `den = 1 + a` nên (★) thành
`T1 = (base + r(G·Tsa + Q))/(den + rG)`. `gmax = 2.414 kW/K`. `T0` = nhiệt độ nếu chỉ thổi lưu lượng
tối thiểu, không sưởi.

**L262–266 — phòng quá nóng (T0 > hi_t):** muốn `T1 = hi_t`, không sưởi:
```
hi·(den + rG) = base + rG·Tsa   ⇒   G = (base − hi·den) / (r·(hi − Tsa))
```
Chỉ dùng được khi gió lạnh hơn mép trên (`gap > 0.05`). Nếu gió không lạnh hơn: thổi tối đa nếu gió
vẫn lạnh hơn phòng (`Tsa < T0`), không thì thổi tối thiểu. Kẹp `[Gmin, gmax]`.

**L269–280 — phòng quá lạnh (T0 < lo_t):** muốn `T1 = lo_t`:
```
Q = H + G·(lo − Tsa),     H = (lo·den − base)/r     (kW)
```
`H` = nhiệt **thực** phòng cần; `G·(lo − Tsa)` = nhiệt để làm ấm chính lượng gió lạnh thổi vào.
⇒ **thổi càng ít càng rẻ**. Hai giới hạn vật lý:
1. phía gió: gió không quá 35 °C ⇒ `Q ≤ G·(tcap − Tsa)`, `tcap = min(Tw, 308.15)`;
2. phía nước: van mở hết ⇒ `Q ≤ wcap·(Tw − Tsa)` (`qwater`, L271).

Thử 3 mức theo thứ tự rẻ → đắt:
- **Mức 1** (L272–273): giữ `Gmin`, chỉ mở van: `q1`. Được nếu `q1 ≤ qmax1`.
- **Mức 2** (L274–276): không đủ thì tăng gió vừa đủ để gió ra đúng 35 °C:
  `H + G(lo−Tsa) = G(tcap−Tsa) ⇒ G = H/(tcap − lo)`.
- **Mức 3** (L277): nước là giới hạn ⇒ sưởi tối đa phía nước `qwater` với lưu lượng nhỏ nhất mang được.

L278–280 chọn mức theo điều kiện bằng `np.where` (vector hóa thay cho if/else).

**L282–286 — gió đã ấm hơn mục tiêu (mùa hè, Tsa > lo):** sưởi bằng chính gió, không dùng van:
`G = H/(Tsa − lo)`.

**L288–294 — ghép kết quả:** phòng nóng dùng `g_cool`, phòng lạnh dùng `g_heat, q_heat`, phòng đã
ổn dùng `Gmin` và không sưởi. Tính `T1` bằng (★) để kiểm tra (nếu bị giới hạn thì `T1` chưa tới mục tiêu,
phần thiếu sẽ thành phạt).

### B13. `_penalty` — phạt khó chịu (L297–300)

`dev` = lệch khỏi `[lo_t, hi_t]` (0 nếu nằm trong). `k = dev` nếu ≤ 5 K, `5 + (dev−5)²/5` nếu lớn hơn —
đúng hình dạng hàm thưởng nhân 5. Nhân trọng số `w` từng phòng rồi cộng.

### B14. `_plan_ahu` — chọn phương án cho 1 AHU (L302–343) ⭐

1. **L307–308 Phương án TẮT:** không gió ⇒ `G=0` ⇒ `T_off = (T + c + 295a)/(1+a)`; chi phí = chỉ phạt.
2. **L310–316 Lưới phương án:** gió hồi ≈ trung bình nhiệt độ các phòng; với mỗi tỉ lệ gió hồi `rc`:
   `T_trộn = rc·T_hồi + (1−rc)·T_ngoài`; với mỗi setpoint: `T_gió = min(T_trộn, setpoint)`.
   4 × 21 = 84 tổ hợp.
3. **L318–320** bỏ trùng: mọi setpoint ≥ T_trộn cho cùng một `T_gió` → chỉ tính một lần.
4. **L322–329 Hai lượt** (vì lưu lượng tối thiểu phụ thuộc áp, áp phụ thuộc phòng cần nhiều gió nhất):
   - lượt 1: giả sử áp 200 Pa ⇒ `Gmin = 1.2072·0.1·2·√0.1 = 0.076 kW/K` (0.063 m³/s);
   - tìm phòng cần nhiều gió nhất `fmax` ⇒ áp vừa đủ: `P = 2000·(fmax/2)²` (đảo công thức VAV), kẹp [200, 2000];
   - áp cao hơn ⇒ damper 10% cũng thổi nhiều hơn ⇒ tính lại `Gmin` và giải lượt 2.
5. **L331–335 Chi phí từng phương án** (đơn vị: điểm số):
   - `F` tổng lưu lượng (m³/s), tối đa 20;
   - `fan = F·P/0.9·(2 − rc)/1000` kW: quạt cấp `F·P/0.9` + quạt thải `F·(1−rc)·P/0.9`;
   - `chill = F·1.2072·(T_trộn − T_gió)/3.5` kW điện máy lạnh;
   - `gas = ΣQ` kW;
   - `cost = we·(fan + chill) + wg·gas + phạt`.
6. **L336–343** lấy phương án rẻ nhất; nếu không rẻ hơn TẮT thì tắt.

Nhờ đặt chi phí đúng như hàm thưởng mà các "mẹo" HVAC **tự xuất hiện**, không cần viết riêng:
economizer (trời mát → lấy gió ngoài), tắt AHU khi phòng tự ổn, hạ nhiệt độ gió cấp khi tải lớn…

### B15. `get_action` — hàm chính, gọi mỗi 5 phút (L346–482)

**L347–356 Đọc quan sát:**
- `hour`: góc = `atan2(sin, cos)` ∈ [0, 2π) → giờ thực (có phần lẻ), vd 7.25 = 7h15.
- `dow`: ngày trong tuần 0=thứ Hai … 6=Chủ nhật (`+1e-6` chống lỗi làm tròn khi đúng nửa đêm).
- `weekday`: thứ Hai–Sáu.
- `occ`: có người không (obs đã chia cho hằng số, nên so với 1e-6).
- `cm_now`: đang giờ comfort; nếu không có ô này thì tự tính theo giờ.
- `Tw`: nhiệt độ nước thực tế.
- `T_obs`: nhiệt độ các phòng, đổi lại `·5 + 295` K.

**L359–362 (1) Học:** chuỗi thời gian (đã kiểm chứng bằng thí nghiệm "probe"):

| Lần gọi | Obs nhận được cho biết nhiệt độ | Lệnh trả về |
|---|---|---|
| n−2 | … | a(n−2) |
| n−1 | T(n−1) | a(n−1) |
| n | T(n) = **kết quả của a(n−2)** | a(n) |

Nhiệt độ trong obs **trễ 1 bước**: thay đổi `T(n−1) → T(n)` là do lệnh `a(n−2)`, tức `hist[-2]`.
`jump`: nếu chế độ comfort hoặc có/không người vừa đổi → cho `c` nhảy (người đến = thêm nhiệt).

**L364–369 (2) Bù trễ:** lệnh `a(n−1)` đã được áp dụng nhưng chưa thấy kết quả ⇒ dự đoán
`T_now = _predict(T(n), a(n−1))`. Mọi quyết định sau dựa trên `T_now`, không phải `T_obs`.

**L372–384 Chọn chế độ:**

| Điều kiện | Chế độ |
|---|---|
| có người | `occ` |
| giờ comfort, ngày làm việc, đã có người hôm nay, sau 13h | `unocc` (mọi người về rồi) |
| … đã có người, trước 13h | `occ` |
| … chưa ai đến, trước 7h30 | `occ` (người có thể đến bất cứ lúc nào) |
| … chưa ai đến, sau 7h30 | `unocc` (ngày nghỉ) |
| còn lại (đêm, cuối tuần) | `unocc` |

Lý do: comfort **chỉ bị phạt khi có người**. Người đến 6–12h, về 13–19h. Với vài chục người, xác suất
7h30 mà chưa ai đến gần như 0 — nếu vậy thì là ngày lễ. Nếu đoán sai, khi người đầu tiên tới,
`occ=True` và hệ thống kéo phòng về dải trong 1–2 bước.

**L386–388 Chuẩn bị mở cửa (`pre`):** `tts` = số giờ còn lại tới 6h; `next_day` = ngày của lần mở
cửa sắp tới; `pre` khi đang vắng, sắp tới ngày làm việc, còn ≤ 12 giờ.

**L390–408 Dải mục tiêu và trọng số:**
- `occ`: dải = cảm biến setpoint **của từng phòng** (đúng thứ hàm thưởng dùng), co vào `MARGIN`;
  nếu cảm biến hỏng hoặc dải quá hẹp thì dùng dải comfort chuẩn. Phạt đầy đủ.
- `pre`: dải "dốc": cận dưới = `294 − 4·tts` (không thấp hơn sàn), cận trên = `297 + 4·tts`.
  Vd 3h sáng (tts=3) → [282, 309] coi như thả; 5h (tts=1) → [290, 301]; 5h55 → gần [294, 297].
  Phòng ấm dần đều, không dồn gas vào phút cuối, và đúng 6h đã vào dải. Phạt đầy đủ để bắt buộc theo dốc.
- `unocc`: chỉ giữ trong [280, 305], phạt 30%.

**L411–465 (3) Tối ưu từng AHU và đổi kết quả thành lệnh:**
- L411: giá điện/gas giờ này.
- L412–418: mảng lệnh rỗng; `G_all, Tsa_all, Q_all` để ghi lại lệnh (cho Kalman và bù trễ lần sau).
- L421–422: mặc định gió hồi 70%.
- L423–427: AHU không có phòng → tắt.
- L428–429: đọc nhiệt độ ngoài trời, gọi `_plan_ahu`.
- L431–438: phương án TẮT → bật/tắt = 0, setpoint và áp về min, damper 10%, van đóng.
- L439–444: phương án BẬT → gửi setpoint gió, áp, gió hồi.
- L445–446: **damper** = lưu lượng muốn / lưu lượng tối đa ở áp này: `f/(2·√(P/2000))`, kẹp [0.1, 1].
- L447–448: **van**: trong simulator `Q = e·G·(Tw − Tsa)` với `e = min(1, nước/gió, giới hạn 35°C)`;
  khi van là giới hạn thì `Q = van·wcap·(Tw − Tsa)` ⇒ `van = Q/(wcap·(Tw − Tsa))`.
- L449–452: ghi lệnh (chỉ cho phòng có lệnh đó).
- L453–455: ghi lại lưu lượng **thực** (sau khi kẹp damper), gió và sưởi.
- L456–464: nhiệt độ nước cần: với mỗi phòng đang sưởi, cần
  `Tw ≥ Tsa + Q/wcap` (phía nước) và `Tw ≥ T_cấp` (nước phải nóng hơn gió ra). Nếu có phòng vẫn
  chưa đủ ấm → đòi nước 350 K. Cộng `WATER_MARGIN`.

**L467–479 Nước nóng:**
- `heating_season`: có sưởi trong 24 giờ qua (288 bước).
- `tw_hold`: lấy max(nhu cầu mới, mức cũ − 0.5 K): bồn chỉ nóng lên ~2.5 K/bước nên không hạ quá
  nhanh rồi lại phải đun lại.
- 1.5 giờ trước giờ mở cửa mùa sưởi: đun sẵn tới 335 K (buổi sáng cần sưởi mạnh nhất).
- Áp bơm tối đa và bật hệ nước khi đang sưởi hoặc mùa sưởi; không thì tắt. (Điện bơm tính theo lưu lượng
  nước và cột áp cố định, nên áp đặt cao không tốn thêm khi van đóng.)

**L481–482** — lưu lệnh vừa ra vào `hist` (giữ 2 cái gần nhất) và trả về dict đúng định dạng.

### B16. Lớp vỏ `TransferPolicy` (L485–514)

- Kế thừa `smart_buildings_inference_server.Policy` như yêu cầu của cuộc thi; mọi việc chuyển cho
  `PhysicsPolicy` (`self.inner`).
- `__getattr__` / `__setattr__`: để công cụ thử nghiệm đổi tham số từ ngoài
  (vd `--set FLOOR_K=280`) — đổi thẳng vào `inner`; đổi `A0`/lưới thì khởi tạo lại.
- L510–514: đăng ký class với server chấm bài. Trên Kaggle truyền thêm thư mục dữ liệu.

---

## C. Ghép lại: một bước điều khiển, có số cụ thể

Một phòng của tòa 4 AHU/39 phòng, 8h sáng thứ Ba, có người, ngoài trời −10 °C (263 K), nước 330 K.
Kalman đã học: `c = −0.4`, `a = 0.4`, `r = 0.4 K/kW`. Dự đoán hiện tại `T_now = 293.0 K`.
Dải từ cảm biến [294, 297] ⇒ mục tiêu `[294.15, 296.85]`.

1. `base = 293 − 0.4 + 295·0.4 = 410.6`, `den = 1.4`.
2. **Nếu TẮT:** `T_off = 410.6/1.4 = 293.29 K` → thiếu 0.86 K ⇒ phạt `0.86 × 0.6/5/39 = 0.00266`.
3. **Nếu BẬT**, gió hồi 70%: `T_trộn = 0.7·293 + 0.3·263 = 284 K`, không cần máy lạnh ⇒ `Tsa = 284`.
   - `Gmin = 0.076`: `T0 = 293.09` < 294.15 ⇒ cần sưởi.
   - `H = (294.15·1.4 − 410.6)/0.4 = 3.03 kW`.
   - Mức 1: `q1 = 3.03 + 0.076·10.15 = 3.80 kW`, nhưng gió 0.076 kW/K chỉ mang được
     `0.076·(308.15−284) = 1.84 kW` ⇒ không đủ.
   - Mức 2: `G = 3.03/(308.15 − 294.15) = 0.216 kW/K` (0.179 m³/s),
     `Q = 3.03 + 0.216·10.15 = 5.22 kW` = đúng mức gió 35 °C mang được ⇒ được.
   - Kiểm tra: `T1 = (410.6 + 0.4·(0.216·284 + 5.22))/(1.4 + 0.4·0.216) = 294.15 K` ✓.
   - Chi phí: gas `5.22·2.7e-4 = 0.0014`; quạt ~0.05 kW ≈ 0.00003 ⇒ **≈ 0.0014 < 0.00266** ⇒ chọn BẬT.
4. Đổi ra lệnh: áp 200 Pa (`fmax` nhỏ) ⇒ lưu lượng tối đa 0.632 m³/s ⇒ **damper 28%**;
   **van = 5.22/(0.561·(330 − 284)) = 20%**.
5. Lưu `(G, Tsa, Q)` vào `hist`. Hai lần gọi sau, khi thấy nhiệt độ thực, Kalman so với dự đoán 294.15
   và sửa `c, a, r`.

Cả AHU làm y như vậy cho 10 phòng × ~80 phương án cùng lúc (ma trận), mất ~2 ms.
Toàn bộ policy ~9 ms/bước, simulator ~100–600 ms/bước.

---

## D. Câu hỏi hay gặp khi thuyết trình

**Có dùng học máy không?** Không có mạng nơ-ron. Chỉ có bộ lọc Kalman ước lượng 3 hệ số vật lý mỗi
phòng trực tuyến (hồi quy tuyến tính đệ quy). Không huấn luyện trước, không file trọng số.

**Sao tin mô hình 1 nút là đủ?** Không khí phòng phản ứng nhanh (5 phút đủ thay đổi vài K), khối nhiệt
chậm (~4 giờ). Trong 1 bước, phần chậm gần như hằng → gói vào `c` và `a`, Kalman bám theo. Kết quả:
phạt comfort chỉ 0.00045 trên 30 kịch bản.

**Sao chỉ nhìn 1 bước (không nhìn xa)?** Vì hệ phản ứng đủ nhanh để sửa trong 1–2 bước. Phần cần
nhìn xa (làm ấm trước giờ mở cửa, đun nước trước) đã được lớp giám sát xử lý bằng dốc mục tiêu.

**Tại sao Fairbanks điểm cao?** −30 °C, AHU bắt buộc ≥30% gió tươi và gió ra ≤35 °C, nên muốn cấp
nhiệt phải kéo theo gió lạnh — gần nửa lượng gas đi sưởi gió tươi. Đây là giới hạn vật lý.

**Biết người ngồi phòng nào không?** Không, chỉ có tổng số người → chia đều phạt cho mọi phòng.

**Hạn chế/hướng cải tiến:** gió hồi lấy trung bình thường thay vì trung bình theo lưu lượng; giá gas lấy
trung bình năm; nhìn 1 bước; tham số mới chỉnh thô trên 2 kịch bản.

**Kết quả:** 30 kịch bản train × 30 ngày: **0.00786** (baseline pid_water 0.054); tốt hơn baseline ở 30/30
kịch bản. Trên Kaggle atlanta_2: 0.0031.
