# Starter kit Smart Buildings — giải thích từ A đến Z

Viết từ code thật của kit (`DuLieu/kit/starter-kit/`) và một lần chạy thử kịch bản
`building_train_8/atlanta_1` (3 AHU, 30 phòng, obs dài 283). Chỗ nào là suy ra từ thí nghiệm của nhóm
thì ghi rõ "(đo thực tế)".

---

## A. Bài toán trong một câu

Viết **một** bộ điều khiển (policy) điều hành hệ thống sưởi/làm mát (HVAC) của tòa nhà văn phòng, mỗi
5 phút ra một lệnh, chạy 30 ngày (8.640 bước), sao cho người trong nhà thấy dễ chịu mà tốn ít tiền điện/gas
và ít khí thải. Policy phải chạy được trên **tòa nhà và thời tiết chưa từng thấy** (đề ẩn trên Kaggle).

---

## B. Cấu trúc thư mục

```
starter-kit/
  README.md                  hướng dẫn chung
  baseline_returns.json      điểm 4 baseline trên 30 kịch bản (chỉ để tham khảo)
  score_leaderboard.py       tính điểm leaderboard từ thư mục kết quả
  check_scales.py            kiểm tra mẫu số của reward
  smart_buildings/
    evaluate.py              chạy policy trên kịch bản, tạo building_meta_data, vòng lặp mô phỏng
    run_environment.py       mở 1 kịch bản, in không gian action/obs
    run_floor_generator.py   sinh tòa nhà mới (ngẫu nhiên theo seed)
    run_scenario_generator.py ghép tòa nhà × thời tiết thành kịch bản
    baselines/               transfer_policy.py (mẫu để sửa), bang_bang, fixed_setpoint, pid, pid_plus, all_off
    buildings/               6 tòa train: building_train_{1,2,4,5,7,8}.yaml
    weather/                 *.yaml + csv/ (dữ liệu trạm đo năm 2023)
    training_scenarios/      30 kịch bản: <tòa>/<thời tiết>/
    stress_scenarios/        16 bài khó (nhóm tự sinh thêm, không có trong kit gốc của BTC)
    training_set.yaml        danh sách ghép cặp 30 kịch bản
    smart_control/           bộ mô phỏng (environment, simulator, reward, models, proto, utils)
```

Mỗi kịch bản là một thư mục gồm:

| file | nội dung |
|---|---|
| `config.gin` | **toàn bộ** tham số mô phỏng: tòa nhà, vật liệu, lịch, người, thời tiết, reward. Đây là file môi trường thật sự đọc |
| `config.yaml` | bản tóm tắt dễ đọc của cấu hình (chú ý: `simulation.start_timestamp` trong yaml có thể khác; mốc chạy thật là `start_timestamp` trong gin, ví dụ `2023-01-22 06:00`) |
| `floor_plan.npy` | mặt bằng dạng ảnh 2D (pixel, các tầng ghép cạnh nhau), giá trị 0/1/2 là mã loại pixel (tường / trong nhà / ngoài) |
| `zone_map.npy` | ảnh 2D cùng kích thước đi kèm mặt bằng; cpu_b dùng hai ảnh này để ước diện tích từng phòng và độ dài tường ngoài |

---

## C. 30 kịch bản train

- **6 tòa nhà** × **5 trạm thời tiết**: `fairbanks` (rét sâu, xuống −42 °C), `denver`, `atlanta`,
  `phoenix` (nóng, tới 45 °C), `singapore` (nóng ẩm quanh năm). Mỗi tòa gặp mỗi trạm đúng một lần, mỗi
  "dải thời tiết" (`fairbanks_1`, `phoenix_6`, ...) là một đoạn 30 ngày khác nhau của dữ liệu đo năm 2023.
- Trạm thứ 6 `minneapolis` có sẵn file nhưng không nằm trong 30 kịch bản (nhóm dùng nó trong bài khó).
- Các tòa khác nhau cả hình dạng, số tầng, số phòng (30–106), số AHU (= trần(phòng/10)) **và vật liệu vỏ**
  (khối lượng/nhiệt dung/dẫn nhiệt của tường ngoài). Ví dụ b1 tường rất nặng (1,87 MJ/m³K), b7 nhẹ.
- Đề ẩn trên Kaggle: tòa nhà mới sinh từ **cùng bộ sinh và cùng khoảng tham số**, thời tiết là các dải khác
  từ dữ liệu trạm thật. Không có dải nào trùng với kit.

---

## D. Giao diện policy

Một class Python có đúng 2 hàm (không cần kế thừa gì khi chạy local):

```python
class TransferPolicy:
    def __init__(self, building_meta_data, action_spec): ...   # chạy 1 lần mỗi tòa nhà
    def get_action(self, obs) -> dict: ...                      # chạy 8.640 lần
        # return {"continuous_action": np.float32[3K+2+2V], "discrete_action": np.int32[K+1]}
```

Trên Kaggle bọc lại bằng `kaggle_evaluation.smart_buildings_inference_server.Policy` và gọi
`SmartBuildingsInferenceServer(MyPolicy).run(...)` (xem mục S).

Vòng lặp chấm (`evaluate.run_policy`):
```
tracker.reset(); obs = tracker.last_obs
lặp 8640 lần:  action = policy.get_action(obs) -> kiểm tra shape/dtype -> obs, reward = tracker.step(action)
```
Mỗi bước là 300 giây. Không có giai đoạn "khởi động" nào được miễn chấm.

---

## E. building_meta_data (thứ policy nhận lúc khởi tạo)

| khóa | ý nghĩa |
|---|---|
| `n_continuous_action`, `n_discrete_action` | kích thước 2 vector action |
| `temp_indices` | vị trí (trong continuous) của setpoint nhiệt độ gió cấp từng AHU, theo thứ tự AHU |
| `pressure_indices` | vị trí setpoint áp suất tĩnh từng AHU **và** áp suất chênh của bơm nước nóng (phần tử cuối) |
| `recirculation_indices` | vị trí tỉ lệ tuần hoàn gió hồi từng AHU |
| `water_indices` | vị trí setpoint nhiệt độ nước nóng |
| `zone_action_indices` | dict `"VAV_7" -> {"supply_air_damper_percentage_command": i, "reheat_valve_percentage_command": j}` |
| `zone_temp_indices` | vị trí nhiệt độ phòng trong obs |
| `observation_field_names` | **tên từng phần tử của obs** — luôn tra theo tên, không đoán vị trí |
| `ahu_zone_assignments` | `{"ahu_1": ["room_1", ...]}`; `room_N` ứng với `VAV_N` |
| `floor_plan`, `zone_map`, `num_floors` | mặt bằng (dùng để ước diện tích phòng, độ dài tường ngoài) |
| `morning_start_hour`, `evening_start_hour` | giờ bắt đầu/kết thúc chế độ comfort (6 và 19) |
| `comfort_temp_window` | dải dễ chịu ban ngày, ví dụ (294, 297) K = 20,85–23,85 °C |
| `eco_temp_window` | dải tiết kiệm ngoài giờ, ví dụ (289, 298) K |
| `time_zone`, `holidays` | múi giờ của lịch; danh sách ngày lễ (thường rỗng) |
| `observation_normalization_metadata` | hằng số chuẩn hóa obs (mục H) |
| `action_normalization_metadata` | khoảng vật lý của từng action (mục F) |

Ví dụ b8/atlanta_1 (K = 3 AHU, V = 30 phòng): `temp_indices=[0,3,6]`, `pressure_indices=[1,4,7,10]`,
`recirculation_indices=[2,5,8]`, `water_indices=[9]`, VAV bắt đầu từ vị trí 11.

---

## F. Action

**Discrete** `int32[K+1]`: bật/tắt từng AHU, phần tử cuối là bơm nước nóng (`{0,1}`).

**Continuous** `float32[3K+2+2V]`, tất cả nằm trong `[-1, 1]`, môi trường quy đổi tuyến tính sang đơn vị thật:

| action | khoảng vật lý | -1 → | +1 → |
|---|---|---|---|
| nhiệt độ gió cấp AHU | 285–305 K | 285 K | 305 K |
| áp suất tĩnh AHU | 0–2000 Pa | 0 | 2000 |
| tuần hoàn AHU | 0–1 | 0 % | 100 % (bị chặn ở 70 %) |
| nhiệt độ nước nóng | 310–350 K | 310 K | 350 K |
| áp suất chênh bơm | 0–20 | 0 | 20 |
| van gió (damper) từng phòng | 0–1 | 0 % (bị chặn ở 10 %) | 100 % |
| van nước sưởi (reheat) từng phòng | 0–1 | đóng | mở hết |

Công thức: `x_norm = 2*(x - min)/(max - min) - 1`.

Bẫy quan trọng:
1. **Thứ tự xen kẽ**: `[temp_0, pressure_0, recirc_0, temp_1, ...]`, rồi 2 phần tử nước, rồi các VAV.
   Luôn dùng các bảng index ở mục E.
2. **Số 0 không phải "tắt"**: 0 là giữa khoảng (van mở 50 %, nhiệt độ gió 295 K...). Phải ghi rõ mọi ô.
3. **Sàn thông gió do mô phỏng áp đặt**: AHU đang chạy giữ áp suất tối thiểu, tuần hoàn tối đa 70 %
   (tức ít nhất 30 % gió ngoài), damper tối thiểu 10 %. Lệnh thấp hơn sàn thì nhận giá trị sàn.

---

## G. Vật lý cần biết để điều khiển

- **AHU chỉ làm mát được**: gió cấp = `min(gió trộn, setpoint)` với gió trộn = `r·gió hồi + (1−r)·ngoài trời`.
  Mọi nhiệt sưởi đến từ **van reheat của từng VAV**, lấy nước nóng từ nồi hơi/bơm.
  Khi ngoài trời dưới khoảng −6,8 °C, setpoint gió cấp gần như vô tác dụng (Fairbanks: 31,5 % số giờ).
- Gió ra sau reheat bị chặn ở 308,15 K (35 °C), nên nhiệt sưởi tối đa mỗi phòng ≈ lưu lượng × (308,15 − T_gió cấp).
- Tòa nhà có **khối nhiệt** (tường, sàn): tường nặng nguội chậm nhưng cũng sưởi lại chậm.
- Người: mỗi phòng có sức chứa 2 người (`occupants_per_zone`), đến ngẫu nhiên 6–12h, về 13–19h; cuối tuần và
  ngày lễ không có ai. Mỗi người và thiết bị sinh nhiệt (`internal_gain_w_per_m2 = 10`).

---

## H. Observation — quy ước quan trọng nhất

Một vector float phẳng, độ dài tùy tòa (b8: 283, b1: 352). Tên từng phần tử ở `observation_field_names`.

### H1. Các nhóm trường (ví dụ b8: 30 VAV, 3 AHU)

**Mỗi VAV (6 trường × V):**

| tên | chuẩn hóa? | cách đọc ra đơn vị thật |
|---|---|---|
| `VAV_N_zone_air_temperature_sensor` | **CÓ** | `T[K] = 295 + 5·x` |
| `VAV_N_zone_air_heating_temperature_setpoint_sensor` | không | K, = cận dưới dải đang áp dụng (294 ngày / 289 đêm) |
| `VAV_N_zone_air_cooling_temperature_setpoint_sensor` | không | K, = cận trên (297 ngày / 298 đêm) |
| `VAV_N_supply_air_damper_percentage_command` | **CÓ** | `tỉ lệ = 0,5 + 0,5·x` (vị trí van thực nhận, sau khi áp sàn 10 %) |
| `VAV_N_reheat_valve_percentage_command` | **CÓ** | `tỉ lệ = 0,5 + 0,5·x` |
| `VAV_N_supply_air_flowrate_setpoint` | không | lưu lượng thiết kế (m³/s) |

**Mỗi AHU (15 trường × K, tên dạng `ahs_ahu_N_...`) — TẤT CẢ để nguyên đơn vị thật:**
nhiệt độ ngoài trời (`outside_air_temperature_sensor`, K), nhiệt độ gió cấp đo/đặt (K), áp suất tĩnh đo/đặt (Pa),
lưu lượng gió cấp đo/đặt, lưu lượng gió ngoài, tỉ lệ tuần hoàn, tốc độ quạt, số yêu cầu làm mát
(`cooling_request_count`), trạng thái chạy (`supervisor_run_command`, `supply_fan_run_command`, `exhaust_fan_run_command`).

**Hệ nước nóng (7 trường `hws_...`):** nhiệt độ nước đo/đặt (K, nguyên đơn vị), áp suất chênh đo (nguyên đơn vị),
áp suất chênh đặt (**chuẩn hóa**: `10 + 6·x`), số yêu cầu sưởi, trạng thái chạy.

**Thời gian (48 trường):** `hod_sin/cos_000..011`, `dow_sin/cos_000..011`.
Đặc trưng thứ k là `sin/cos(θ + k·2π/12)`. Chỉ cần phần tử `_000`:
- giờ trong ngày: `θ = atan2(hod_sin_000, hod_cos_000)`, `giờ = (θ mod 2π)·24/2π`
- thứ: `dow = round((atan2(dow_sin_000, dow_cos_000) mod 2π)·7/2π) mod 7`, **thứ Hai = 0, Chủ nhật = 6**
  (đo thực tế: 2023-01-22 là Chủ nhật, cho dow = 6).

**Cờ và người (3 trường):**
- `comfort_mode_now`: 1 nếu bây giờ đang trong giờ comfort (ngày thường 6–19h, không phải ngày lễ).
- `comfort_mode_soon`: 1 nếu 60 phút nữa sẽ là giờ comfort (báo trước để làm ấm/mát sớm).
- `num_occupants`: **tổng số người đang có trong cả tòa** (đo thực tế: hằng số chuẩn hóa môi trường dùng là 0,
  nên giá trị = đúng số người; `evaluate.py` có gán `_occupancy_normalization_constant = 125` nhưng gán nhầm
  thuộc tính nên không có tác dụng).

### H2. Quy tắc chuẩn hóa

Môi trường chỉ chuẩn hóa trường nào có **tên đo lường khớp chính xác** một khóa trong bảng hằng số
(`(giá trị − mean)/std`). Khóa có sẵn: `zone_air_temperature_sensor` (295, 5), damper/reheat (0,5; 0,5),
`differential_pressure_setpoint` (10, 6), `run_status`/`supervisor_run_command` (0,5; 0,5), và vài khóa của AHU.
Nhưng trường AHU có tên đo lường kèm tiền tố `ahu_N_...` nên **không khớp**, vì vậy toàn bộ trường AHU ra ở
đơn vị thật. Kết luận thực hành: **chỉ có nhiệt độ phòng, damper, reheat và áp suất chênh đặt là bị chuẩn hóa**;
còn lại đọc thẳng.

### H3. Trễ cảm biến (đo thực tế)

Nhiệt độ phòng trong obs là giá trị ở **đầu bước trước**, không phải hiện tại. Bộ điều khiển tốt dùng mô hình để
dự đoán nhiệt độ hiện tại từ lệnh đã gửi ở bước trước (cpu_b gọi là `observation_delay = 1`).

### H4. Những thứ KHÔNG có trong obs

Không có tên tòa, tên trạm, tháng, nhiệt độ dự báo, số người từng phòng. Khí hậu phải tự suy từ nhiệt độ
ngoài trời. Ghi cứng theo tên kịch bản/seed là **vi phạm luật**.

---

## I. Reward (điểm mỗi bước)

```
r = [ 0,6·(regret năng suất) − 0,2·(chi phí năng lượng chuẩn hóa) − 0,2·(khí thải chuẩn hóa) ] / (0,6+0,2+0,2)
```
Luôn ≤ 0.

**1. Comfort / năng suất (trọng số 0,6)**
- Chỉ tính khi tòa có người (`total_occupancy > 0`); nhà trống thì phần này = 0.
- Mỗi phòng có người: độ lệch `d` (K) ra ngoài dải đang áp dụng (cận dưới/cận trên lấy từ setpoint).
  - `d ≤ 5 K`: hụt năng suất = `d/5` (tuyến tính: lệch 1 K mất 20 %)
  - `d > 5 K`: hụt = `1 + ((d−5)/5)²` (**không chặn trên** — một phòng bị bỏ mặc có thể phá cả episode)
- Regret = (năng suất thực / năng suất tối đa) − 1, tính theo số người (300 USD/người/giờ).

**2. Năng lượng (0,2)**: tiền điện (quạt, máy lạnh, bơm) + tiền gas (nồi hơi, thất thoát bồn nước nóng),
chia cho chi phí ở mức tối đa danh nghĩa `80.000 W điện + 205.000 W gas` × số AHU.
Giá điện theo giờ (lấy từ code Viet1004 khớp mô phỏng): ngày thường 16 ¢/kWh (0–6h), 18 (6–12h), 20 (12–19h),
16 (19–24h); cuối tuần 16. Vượt mức danh nghĩa thì phần này > 1, không bị chặn.

**3. Khí thải (0,2)**: carbon của điện (cường độ thay đổi theo giờ) + của gas, chuẩn hóa cùng cách.

Hệ quả thực tế:
- Trời lạnh: gas chiếm phần lớn cả tiền lẫn khí thải (thường > 70 % điểm).
- Ngoài giờ không có người: comfort không bị phạt, chỉ còn năng lượng → nên thả nhiệt độ (setback).
- Lúc mở cửa phải vào dải sẵn, vì lệch 1 K đã mất 20 % năng suất của người có mặt.

---

## J. Điểm leaderboard

- Mỗi kịch bản: lấy **trung bình reward mỗi bước** trong 8.640 bước.
- Điểm = trung bình giá trị tuyệt đối của số đó trên các kịch bản (trọng số như nhau). **Càng thấp càng tốt**,
  0 là lý tưởng không đạt được.
- Chỉ so được các lần chạy đủ 8.640 bước; chạy ngắn hơn cho điểm "đẹp" giả.
- Mốc tham khảo trên Kaggle (đề ẩn): v2 vật lý của nhóm 0.01118, cpu_b 0.01062, Viet1004 0.00943.

---

## K. Baseline có sẵn

| key | cách làm |
|---|---|
| `transfer` | file mẫu, trả về toàn số 0 (= van mở nửa chừng, không phải tắt) |
| `bang_bang` | bật/tắt từng AHU quanh dải comfort — kém nhất ở trời lạnh |
| `fixed_setpoint` | một dải suốt ngày đêm, không setback — kém nhất ở trời nóng |
| `pid` | điều khiển tỉ lệ, áp suất quạt theo mức điều khiển |
| `pid_water` | `pid` + reheat điều biến + đặt nhiệt độ nước theo nhu cầu |
| `all_off` | không chạy gì, chỉ để xem nhà bỏ mặc tốn bao nhiêu |

---

## L. Chạy thử

```bash
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
python -m smart_buildings.evaluate --policies transfer --buildings building_train_1 --weathers fairbanks_1
python -m smart_buildings.evaluate --policies transfer                      # cả 30 kịch bản
python -m smart_buildings.evaluate ... --steps 288                          # 1 ngày, chỉ để thử lỗi
```
Kết quả ở `smart_buildings/results/<tòa>/<thời tiết>/<policy>/summary.json`.

Sinh thêm dữ liệu: `run_floor_generator --start-seed 500 --count 10`, rồi
`run_scenario_generator --buildings building_0500 ... --weathers fairbanks_1 ...` (tích Descartes).

---

## M. Nộp bài trên Kaggle

1. Notebook có class kế thừa `smart_buildings_inference_server.Policy`, cuối notebook gọi
   `SmartBuildingsInferenceServer(MyPolicy).run(competition_data_folder=...)`.
2. Gắn dữ liệu cuộc thi (Add Input → Competitions); code > 1 MB thì để trong Dataset riêng.
3. **Save & Run All (Commit)**: bộ chấm tự chạy thử một kịch bản mẫu và ghi `submission.parquet`
   (cột `row_id`, `reward`). Khoảng 10–13 phút.
4. Submit phiên bản đó; Kaggle chạy lại trên các kịch bản ẩn và cho điểm leaderboard.

---

## N. Checklist các bẫy hay gặp

1. Đọc index theo tên, không đoán vị trí (action xen kẽ, obs khác nhau mỗi tòa).
2. Ghi mọi ô action; 0 = giữa khoảng.
3. Nhiệt độ phòng trong obs đã chuẩn hóa (`295 + 5x`), còn nhiệt độ ngoài trời, gió cấp, nước nóng thì không.
4. Nhiệt độ phòng trễ 1 bước.
5. AHU không sưởi được; sưởi chỉ qua reheat và bị chặn 35 °C ở đầu ra.
6. Ít nhất 30 % gió ngoài và damper ≥ 10 % khi AHU chạy → trời rét, chạy AHU là kéo khí lạnh vào.
7. Phạt comfort không chặn trên và chỉ tính khi có người.
8. Không dùng tên kịch bản/seed; tòa và thời tiết trên Kaggle là mới.
