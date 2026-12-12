"""Bộ điều khiển thuần vật lý: "MPC một bước" dựa trên mô hình nhiệt của từng phòng.

Không dùng học máy kiểu mạng nơ-ron. Mỗi 5 phút làm 4 việc:

  1. HỌC MÔ HÌNH PHÒNG (bộ lọc Kalman, mỗi phòng 3 số c, a, r):
         T_sau - T_truoc = c - a*(T_sau - 295) + r * G * (T_cap - T_sau)
     - G     : lưu lượng gió cấp vào phòng, quy ra kW/K  (= m3/s * 1.2 * 1006 / 1000)
     - T_cap : nhiệt độ gió cấp sau giàn sưởi (reheat)
     - r     : độ nhạy (K tăng mỗi bước cho 1 kW nhiệt cấp)  ~ 300 s / nhiệt dung không khí phòng
     - a     : mức phòng bị khối nhiệt (sàn, đồ đạc, tường) kéo về  (độ "ì")
     - c     : phần còn lại (nhiệt người, máy, tường ngoài...), trôi chậm theo thời gian
     Dạng "ẩn" (T_sau nằm cả 2 vế) giống hệt cách bộ giải sai phân hữu hạn của simulator.

  2. BÙ TRỄ CẢM BIẾN: nhiệt độ phòng trong obs là của ĐẦU bước trước, nên trước khi
     quyết định ta dùng mô hình dự đoán nhiệt độ hiện tại từ lệnh đã gửi ở bước trước.

  3. TỐI ƯU TỪNG AHU: thử mọi tổ hợp (nhiệt độ gió cấp x tỉ lệ tuần hoàn) + phương án TẮT.
     Với mỗi tổ hợp, giải ngược mô hình để ra lưu lượng & mức sưởi TỐI THIỂU đưa từng
     phòng vào dải mục tiêu, rồi tính chi phí y như hàm thưởng:
         chi phí = w_điện*(quạt + máy lạnh) + w_gas*sưởi + phạt khó chịu
     Chọn tổ hợp rẻ nhất.

  4. LỚP GIÁM SÁT: lịch làm việc, phát hiện ngày nghỉ/về sớm (không có người thì
     không bị phạt comfort), hạ nhiệt ban đêm, làm ấm/mát trước giờ mở cửa theo dốc,
     đặt nhiệt độ nước nóng vừa đủ dùng.

v3 (so với v2), mỗi thay đổi xuất phát từ một lần đo:
  a. Sàn đêm 280 -> 266 K (262 K trước 2 ngày nghỉ). Ban đêm không ai bị tính comfort, và
     sưởi một phòng lạnh rẻ hơn sưởi phòng ấm: 30% gió tươi bắt buộc chiếm phần nhỏ hơn
     trong lượng nhiệt giàn sưởi đẩy vào khi phòng còn lạnh.
  b. Khởi động tối ưu (optimum start) thay cho dốc 4 K/giờ: bắt đầu sưởi hết sức lúc
     (giờ mở cửa - lead). lead = L x (chênh nhiệt trong-ngoài) và L TỰ HỌC mỗi sáng:
     đến giờ mở cửa mà phòng còn lạnh => tăng L; tới nơi quá sớm => giảm L. Có 2 hệ số L:
     sau 1 đêm thường và sau >30 giờ trống (sáng thứ Hai, sau ngày lễ).
  c. Làm mát trước: giữ trần 305 K đến gần giờ mở cửa rồi hạ nhanh, xong TRƯỚC giờ mở cửa
     30 phút (đo được: 100% phạt comfort ở kịch bản nóng rơi vào 06:00 do phòng còn nóng).
     Nếu gió ngoài đủ mát thì được làm mát sớm (chỉ tốn quạt).
  d. [ĐÃ TẮT, KI_BIAS=0] Bù sai số tích lũy từng phòng (khâu tích phân): phòng nào lúc có người cứ lệch khỏi
     dải thì đích của nó được đẩy dần vào trong (đo được: ở Fairbanks mô hình đánh giá cao
     độ nhạy r của vài phòng nên các phòng đó thiếu nhiệt cả ngày).
  e. Phát hiện ngày nghỉ sớm hơn: sau 06:00 mà K bước liền không ai đến (K tính từ số
     phòng sao cho xác suất nhầm < 1/10000) thì coi là ngày nghỉ, thay vì đợi tới 7:30.
  f. [ĐÃ TẮT, FLOW_RETURN=False] Gió hồi về AHU trộn theo lưu lượng từng phòng (đúng như simulator), không lấy trung bình.
  g. Chế độ rét sâu: khi nhiệt độ ngoài (TB 12 giờ) < 257 K thì ban đêm dùng lại cách của v2
     (sàn 280 K, làm ấm dần 4 K/giờ). Đo được: sàn thấp + sưởi dồn làm fairbanks_1 (TB 252 K)
     tệ đi, vì sưởi dồn cần lưu lượng lớn => phải sưởi rất nhiều gió tươi -20 độ C.
"""

import math
import os
import re
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

# Trên Kaggle: thêm thư mục dữ liệu cuộc thi vào sys.path (trên SB Runner thì bỏ qua)
COMPETITION_DATA_FOLDER = next((p for p in ("/kaggle/input/competitions/neurips-2026-smart-buildings/",
                                            "/kaggle/input/neurips-2026-smart-buildings/")
                                if os.path.isdir(p)), None)
if COMPETITION_DATA_FOLDER:
    sys.path[:0] = [COMPETITION_DATA_FOLDER, COMPETITION_DATA_FOLDER + "kaggle_evaluation"]

from kaggle_evaluation import smart_buildings_inference_server

# ----------------------------- hằng số vật lý của simulator -----------------------------
RHO_CP = 1.2 * 1006.0 / 1000.0      # kJ/(m3.K): G[kW/K] = lưu lượng[m3/s] * RHO_CP
VAV_MAX_FLOW = 2.0                  # m3/s mỗi VAV khi damper 100% và áp 2000 Pa
AHU_MAX_FLOW = 20.0                 # m3/s mỗi AHU
P_MAX, P_MIN = 2000.0, 200.0        # Pa, áp tĩnh (khi chạy không thấp hơn 200)
FAN_EFF = 0.9
COP = 3.5                           # hiệu suất máy lạnh
DAMPER_MIN = 0.1                    # damper không đóng dưới 10%
REC_MAX = 0.7                       # tối đa 70% gió hồi (ít nhất 30% gió tươi)
COIL_MAX_T = 308.15                 # giàn sưởi không đẩy gió quá 35 C
WATER_KW_PER_K = 4180.0 * 0.108 / 3600.0   # kW/K của nước qua 1 van mở 100%, nhân sqrt(dp)

# Bảng giá/carbon điện theo giờ (giống simulator), gas theo tháng ~ 8 $/kft3
ELEC_PRICE_WEEKDAY = [16] * 6 + [18] * 6 + [20] * 7 + [16] * 5     # cent/kWh
ELEC_CARBON = [88.2, 87.8, 87.9, 87.8, 88.0, 88.2, 89.7, 94.0, 98.9, 100.8, 101.4, 101.8,
               102.6, 103.4, 104.1, 104.7, 102.1, 97.0, 93.6, 92.5, 91.7, 90.7, 89.8, 89.0]
GAS_PRICE = 8.0 / 293.07            # $/kWh
GAS_CARBON = 53.12 / 293.07         # kg/kWh


class PhysicsPolicy:
    # ---------------- tham số chỉnh được (eval.py --set TÊN=giá_trị) ----------------
    MARGIN = 0.15           # K, giữ cách mép dải comfort để chống sai số mô hình
    FLOOR_K = 266.0         # K, sàn nhiệt độ khi không có người (v2: 280)
    FLOOR_LONG_K = 262.0    # K, sàn khi còn > 30 giờ nữa mới mở cửa (cuối tuần)
    CEIL_K = 305.0          # K, trần nhiệt độ khi không có người
    RAMP_K_PER_H = 4.0      # K/giờ, dốc làm mát sớm khi gió ngoài mát (miễn phí)
    COOL_RAMP_K_PER_H = 8.0 # K/giờ, dốc làm mát bằng máy lạnh trước giờ mở cửa
    COOL_LEAD_H = 0.5       # giờ, phải mát xong trước giờ mở cửa bao lâu
    FREE_COOL_K = 3.0       # gió ngoài thấp hơn mép trên bấy nhiêu K thì coi là làm mát miễn phí
    L_SHORT0 = 0.08         # giờ khởi động / K chênh trong-ngoài, sau 1 đêm thường (tự học)
    L_LONG0 = 0.12          # như trên, sau > 30 giờ trống (tự học)
    L_LIM = (0.01, 0.4)
    LEAD_LIM = (0.5, 8.0)   # giờ
    LONG_EMPTY_H = 30.0
    COLD_K = 257.0          # K, ngoài trời (TB 12 giờ) lạnh hơn mức này => chế độ rét sâu
    COLD_HYST = 1.0         # K, chống bật/tắt liên tục quanh ngưỡng
    COLD_FLOOR_K = 280.0    # K, sàn đêm khi rét sâu (như v2)
    COLD_RAMP_K_PER_H = 4.0 # K/giờ, làm ấm dần khi rét sâu (như v2)
    FLOW_RETURN = False     # (f) trộn gió hồi theo lưu lượng: TẮT (đo trên 46 bài: tệ hơn ở trời rét)
    TOUT_TAU_STEPS = 144    # 12 giờ, hằng số thời gian của trung bình nhiệt độ ngoài
    KI_BIAS = 0.0           # (d) khâu tích phân: TẮT (đo trên 46 bài: comfort tốt hơn nhưng tốn năng lượng hơn); thử 0.03
    BIAS_MAX = 3.0
    BIAS_DECAY = 0.995
    HOLIDAY_P = 1.0 / 72.0  # xác suất mỗi người đến trong 1 bước (giờ đến rải đều 06-12 = 72 bước)
    HOLIDAY_ERR = 1e-4      # xác suất chấp nhận nhầm ngày làm việc thành ngày nghỉ
    UNOCC_W = 0.3           # trọng số phạt mềm khi không có người (so với phạt thật)
    HOLIDAY_HOUR = 7.5      # muộn nhất: sau giờ này mà chưa ai đến => ngày nghỉ
    LEAVE_HOUR = 13.0       # sau giờ này mà hết người => mọi người đã về
    WATER_MARGIN = 4.0      # K, dư thêm cho nhiệt độ nước nóng
    WATER_PREHEAT = 335.0   # K, nước nóng trước giờ mở cửa khi đang mùa sưởi
    REC_OPTIONS = (0.7, 0.45, 0.2, 0.0)
    SP_STEP = 1.0
    # Kalman
    A0 = 0.5
    KF_R = 0.01             # nhiễu đo (K^2)
    KF_QC = 0.003           # c trôi mỗi bước
    KF_QC_JUMP = 0.1        # c nhảy khi lịch/người thay đổi
    KF_QA = 1e-6
    KF_QR = 1e-6
    A_LIM = (0.0, 2.0)
    R_LIM = (0.03, 5.0)

    def __init__(self, meta, action_spec=None):
        self.meta = meta
        names = list(meta["observation_field_names"])
        self.names = names
        fidx = {n: i for i, n in enumerate(names)}
        self.n_cont = int(meta["n_continuous_action"])
        self.n_disc = int(meta["n_discrete_action"])
        self.comfort = tuple(float(x) for x in meta["comfort_temp_window"])
        self.start_h = float(meta["morning_start_hour"])
        self.end_h = float(meta["evening_start_hour"])

        onm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.t_mean, self.t_std = float(onm["sample_mean"]), float(onm["sample_std"])

        self.i_hs, self.i_hc = fidx["hod_sin_000"], fidx["hod_cos_000"]
        self.i_ds, self.i_dc = fidx["dow_sin_000"], fidx["dow_cos_000"]
        self.i_occ = fidx.get("num_occupants")
        self.i_cm_now = fidx.get("comfort_mode_now")
        self.i_tw = next((i for n, i in fidx.items() if n.endswith("supply_water_temperature_sensor")), None)
        oat_any = next((i for n, i in fidx.items() if n.endswith("outside_air_temperature_sensor")), None)

        temp_idx = list(meta["temp_indices"])
        pres_idx = list(meta["pressure_indices"])
        rec_idx = list(meta["recirculation_indices"])
        self.n_ahu = len(temp_idx)
        zai = meta["zone_action_indices"]

        def num(s):
            m = re.search(r"(\d+)", s)
            return int(m.group(1)) if m else 0

        ahu_ids = sorted(meta["ahu_zone_assignments"].keys(), key=num)[: self.n_ahu]
        # danh sách phòng toàn tòa nhà
        z_obs, z_hs, z_cs, z_dmp, z_vlv = [], [], [], [], []
        self.ahus = []
        for i, ahu in enumerate(ahu_ids):
            zl = []
            for room in meta["ahu_zone_assignments"][ahu]:
                vav = room.replace("room_", "VAV_")
                f = vav + "_zone_air_temperature_sensor"
                acts = zai.get(vav, {})
                if f not in fidx or not acts:
                    continue
                zl.append(len(z_obs))
                z_obs.append(fidx[f])
                z_hs.append(fidx.get(vav + "_zone_air_heating_temperature_setpoint_sensor", -1))
                z_cs.append(fidx.get(vav + "_zone_air_cooling_temperature_setpoint_sensor", -1))
                z_dmp.append(acts.get("supply_air_damper_percentage_command", -1))
                z_vlv.append(acts.get("reheat_valve_percentage_command", -1))
            self.ahus.append({
                "zones": np.array(zl, dtype=int),
                "temp": temp_idx[i],
                "pres": pres_idx[i] if i < len(pres_idx) else None,
                "rec": rec_idx[i] if i < len(rec_idx) else None,
                "disc": i,
                "oat": fidx.get(f"ahs_{ahu}_outside_air_temperature_sensor", oat_any),
            })
        self.z_obs = np.array(z_obs, dtype=int)
        self.z_hs = np.array(z_hs, dtype=int)
        self.z_cs = np.array(z_cs, dtype=int)
        self.z_dmp = np.array(z_dmp, dtype=int)
        self.z_vlv = np.array(z_vlv, dtype=int)
        self.nz = len(z_obs)
        self.water_t_idx = meta["water_indices"][0] if meta["water_indices"] else None
        self.water_p_idx = pres_idx[-1] if len(pres_idx) > self.n_ahu else None
        self.water_disc = self.n_disc - 1 if self.n_disc > self.n_ahu else None

        # dải giá trị gốc của từng loại lệnh (để quy về -1..1)
        anm = meta.get("action_normalization_metadata", {}) or {}

        def rng(suffix, default):
            for k, v in anm.items():
                if k.endswith(suffix):
                    return float(v["min_native_value"]), float(v["max_native_value"])
            return default

        self.r_sat = rng("supply_air_temperature_setpoint", (285.0, 305.0))
        self.r_sp = rng("supply_air_static_pressure_setpoint", (0.0, 2000.0))
        self.r_rec = rng("recirculation_percentage_command", (0.0, 1.0))
        self.r_tw = rng("supply_water_temperature_setpoint", (310.0, 350.0))
        self.r_dp = rng("differential_pressure_setpoint", (0.0, 20.0))
        self.r_dmp = rng("supply_air_damper_percentage_command", (0.0, 1.0))
        self.r_vlv = rng("reheat_valve_percentage_command", (0.0, 1.0))
        self.dp_max = self.r_dp[1]
        self.wcap = WATER_KW_PER_K * math.sqrt(max(self.dp_max, 1e-6))   # kW/K mỗi van

        # Trọng số chi phí trong điểm số (mỗi bước): comfort chia đều cho các phòng
        self.w_comf = 0.6 / 5.0 / max(self.nz, 1)          # điểm / (phòng.K)
        self.sp_grid = np.arange(self.r_sat[0], self.r_sat[1] + 1e-6, self.SP_STEP)

        # Ước lượng ban đầu r từ diện tích sàn trung bình mỗi phòng
        area = 150.0
        fp = meta.get("floor_plan")
        try:
            if fp is not None and self.nz:
                nf = max(int(meta.get("num_floors") or 1), 1)
                area = float(np.sum(np.asarray(fp) == 0)) * 0.04 * nf / self.nz
        except Exception:  # noqa: BLE001
            pass
        area = float(np.clip(area, 20.0, 400.0))
        self.r0 = 300.0 / (3.618 * area)
        self.reset()

    # ------------------------------------------------------------------ trạng thái
    def reset(self):
        nz = self.nz
        self.theta = np.zeros((nz, 3))
        self.theta[:, 1] = self.A0
        self.theta[:, 2] = self.r0
        self.P = np.zeros((nz, 3, 3))
        self.P[:, 0, 0] = 0.5
        self.P[:, 1, 1] = 0.1
        self.P[:, 2, 2] = (0.6 * self.r0) ** 2
        self.prev_T = None
        self.hist = []              # 2 lệnh gần nhất: (G, Tsa, Q) cho từng phòng
        self.prev_flags = None
        self.day = None
        self.seen_occ = False
        self.tw_hold = self.r_tw[0]
        self.steps_since_heat = 10 ** 6
        # v3
        self.step = 0
        self.tout_ema = None
        self.deep_cold = False
        self.last_occ_step = -10 ** 6         # bước cuối cùng còn người trong nhà
        self.L = {"short": self.L_SHORT0, "long": self.L_LONG0}
        self.morning = None                   # theo dõi buổi sáng đang khởi động
        self.prev_cm = False
        self.empty_cm_steps = 0               # số bước từ lúc vào giờ làm mà chưa ai đến
        self.bias_lo = np.zeros(nz)
        self.bias_hi = np.zeros(nz)
        n_people = max(nz, 1)                 # ít nhất 1 người/phòng
        self.k_holiday = int(np.clip(math.ceil(math.log(self.HOLIDAY_ERR) /
                                               (n_people * math.log(1.0 - self.HOLIDAY_P))), 3, 18))

    # ------------------------------------------------------------------ tiện ích
    @staticmethod
    def _norm(x, r):
        lo, hi = r
        return np.clip((np.asarray(x, float) - lo) / (hi - lo) * 2.0 - 1.0, -1.0, 1.0)

    def _weights(self, hour, weekday):
        """Điểm phạt cho 1 kW điện và 1 kW gas trong 1 bước (giống hàm thưởng)."""
        h = int(hour) % 24
        pe = (ELEC_PRICE_WEEKDAY[h] if weekday else 16) / 100.0
        ce = ELEC_CARBON[h] / 1000.0
        n = max(self.n_ahu, 1)
        max_cost = n * (80.0 * pe + 205.0 * GAS_PRICE)
        max_carb = n * (80.0 * ce + 205.0 * GAS_CARBON)
        we = 0.2 * pe / max_cost + 0.2 * ce / max_carb
        wg = 0.2 * GAS_PRICE / max_cost + 0.2 * GAS_CARBON / max_carb
        return we, wg

    def _predict(self, T, G, Tsa, Q, zones=slice(None)):
        c, a, r = self.theta[zones, 0], self.theta[zones, 1], self.theta[zones, 2]
        return (T + c + 295.0 * a + r * (G * Tsa + Q)) / (1.0 + a + r * G)

    def _kalman(self, T0, T1, G, Tsa, Q, jump):
        """Cập nhật (c, a, r) của mọi phòng từ 1 bước quan sát được."""
        u = G * Tsa + Q - G * T1                     # kW nhiệt thực sự gió đưa vào phòng
        h = np.stack([np.ones_like(T1), -(T1 - 295.0), u], axis=1)
        y = T1 - T0
        P = self.P
        Ph = np.einsum("zij,zj->zi", P, h)
        S = np.einsum("zi,zi->z", h, Ph) + self.KF_R
        K = Ph / S[:, None]
        e = np.clip(y - np.einsum("zi,zi->z", h, self.theta), -1.5, 1.5)
        self.theta += K * e[:, None]
        P -= K[:, :, None] * Ph[:, None, :]
        P[:, 0, 0] += self.KF_QC_JUMP if jump else self.KF_QC
        P[:, 1, 1] += self.KF_QA
        P[:, 2, 2] += self.KF_QR * self.r0 ** 2
        self.theta[:, 1] = np.clip(self.theta[:, 1], *self.A_LIM)
        self.theta[:, 2] = np.clip(self.theta[:, 2], self.R_LIM[0] * self.r0, self.R_LIM[1] * self.r0)

    # ------------------------------------------------------------------ giải 1 AHU
    def _solve_zones(self, zs, T, Tsa, Gmin, Tw, lo_t, hi_t):
        """Với gió cấp Tsa (C,1) và lưu lượng tối thiểu Gmin (C,1): lưu lượng G và
        nhiệt sưởi Q nhỏ nhất đưa từng phòng vào [lo_t, hi_t]. Trả về G, Q, T_sau (C,Z)."""
        c, a, r = self.theta[zs, 0], self.theta[zs, 1], self.theta[zs, 2]
        base = T + c + 295.0 * a
        den = 1.0 + a
        gmax = RHO_CP * VAV_MAX_FLOW
        T0 = (base + r * Gmin * Tsa) / (den + r * Gmin)

        # --- cần làm mát: G = (base - hi*den) / (r*(hi - Tsa))
        gap = hi_t - Tsa
        with np.errstate(divide="ignore", invalid="ignore"):
            g_cool = np.where(gap > 0.05, (base - hi_t * den) / (r * np.maximum(gap, 0.05)),
                              np.where(Tsa < T0, gmax, 0.0))
        g_cool = np.clip(g_cool, Gmin, gmax)

        # --- cần sưởi: Q = H + G*(lo - Tsa), H = (lo*den - base)/r
        H = (lo_t * den - base) / r
        tcap = min(Tw, COIL_MAX_T)
        qwater = np.maximum(self.wcap * (Tw - Tsa), 0.0)      # giới hạn phía nước (van mở hết)
        q1 = H + Gmin * (lo_t - Tsa)
        qmax1 = np.minimum(Gmin * np.maximum(tcap - Tsa, 0.0), qwater)
        g2 = np.clip(H / np.maximum(tcap - lo_t, 0.1), Gmin, gmax)
        q2 = H + g2 * (lo_t - Tsa)
        qmax2 = np.minimum(g2 * np.maximum(tcap - Tsa, 0.0), qwater)
        gw = np.clip(qwater / np.maximum(tcap - Tsa, 0.1), Gmin, gmax)
        g_heat = np.where(q1 <= qmax1, Gmin, np.where(q2 <= qmax2, g2, gw))
        q_heat = np.where(q1 <= qmax1, q1, np.where(q2 <= qmax2, q2, qwater))
        q_heat = np.maximum(q_heat, 0.0)
        # gió cấp đã ấm hơn mục tiêu (mùa hè): sưởi bằng chính gió, không cần reheat
        warm = Tsa > lo_t + 0.05
        with np.errstate(divide="ignore", invalid="ignore"):
            g_warm = np.clip(H / np.maximum(Tsa - lo_t, 0.05), Gmin, gmax)
        g_heat = np.where(warm, g_warm, g_heat)
        q_heat = np.where(warm, 0.0, q_heat)

        need_cool = T0 > hi_t
        need_heat = T0 < lo_t
        G = np.where(need_cool, g_cool, np.where(need_heat, g_heat, Gmin))
        Q = np.where(need_heat, q_heat, 0.0)
        G = np.broadcast_to(G, T0.shape)
        Q = np.broadcast_to(Q, T0.shape)
        T1 = (base + r * (G * Tsa + Q)) / (den + r * G)
        return G, Q, T1

    def _penalty(self, T1, lo_t, hi_t, w):
        dev = np.maximum(np.maximum(lo_t - T1, T1 - hi_t), 0.0)
        k = np.where(dev <= 5.0, dev, 5.0 + (dev - 5.0) ** 2 / 5.0)
        return (w * k).sum(axis=-1)

    def _plan_ahu(self, ahu, T, Tout, Tw, lo_t, hi_t, w, we, wg):
        zs = ahu["zones"]
        Tz, lo, hi, wz = T[zs], lo_t[zs], hi_t[zs], w[zs]
        c, a = self.theta[zs, 0], self.theta[zs, 1]
        # phương án TẮT
        T_off = (Tz + c + 295.0 * a) / (1.0 + a)
        best = {"cost": float(self._penalty(T_off, lo, hi, wz)), "on": False}

        rec = np.array(self.REC_OPTIONS)
        tret = float(np.mean(Tz))
        tmix = rec * tret + (1.0 - rec) * Tout                         # (R,)
        rc = np.repeat(rec, len(self.sp_grid))
        tm = np.repeat(tmix, len(self.sp_grid))
        sp = np.tile(self.sp_grid, len(rec))
        tsa = np.minimum(tm, sp)
        # bỏ các tổ hợp trùng (setpoint >= gió trộn đều cho cùng kết quả)
        _, uniq = np.unique(np.stack([np.round(tsa, 3), rc], axis=1), axis=0, return_index=True)
        rc, tm, sp, tsa = rc[uniq], tm[uniq], sp[uniq], tsa[uniq]
        Tsa = tsa[:, None]

        gmin1 = RHO_CP * DAMPER_MIN * VAV_MAX_FLOW * math.sqrt(P_MIN / P_MAX)
        G, Q, T1 = self._solve_zones(zs, Tz, Tsa, np.full((len(tsa), 1), gmin1), Tw, lo, hi)
        fmax = G.max(axis=1) / RHO_CP
        P = np.clip(P_MAX * (fmax / VAV_MAX_FLOW) ** 2, P_MIN, P_MAX)
        gmin2 = RHO_CP * DAMPER_MIN * VAV_MAX_FLOW * np.sqrt(P / P_MAX)
        G, Q, T1 = self._solve_zones(zs, Tz, Tsa, gmin2[:, None], Tw, lo, hi)
        # (f) gió hồi = trung bình nhiệt độ phòng theo LƯU LƯỢNG của chính phương án đó
        tret_c = (G * Tz).sum(axis=1) / np.maximum(G.sum(axis=1), 1e-9)       # (C,)
        if not self.FLOW_RETURN:
            tret_c = np.full(len(tsa), tret)
        rc_c = rc
        tm = rc_c * tret_c + (1.0 - rc_c) * Tout
        tsa = np.minimum(tm, sp)
        Tsa = tsa[:, None]
        G, Q, T1 = self._solve_zones(zs, Tz, Tsa, gmin2[:, None], Tw, lo, hi)
        fmax = G.max(axis=1) / RHO_CP
        P = np.clip(P_MAX * (fmax / VAV_MAX_FLOW) ** 2, P_MIN, P_MAX)

        F = np.minimum(G.sum(axis=1) / RHO_CP, AHU_MAX_FLOW)
        fan = F * P / FAN_EFF / 1000.0 * (2.0 - rc)                    # kW, quạt cấp + quạt thải
        chill = F * RHO_CP * np.maximum(tm - tsa, 0.0) / COP           # kW điện máy lạnh
        gas = Q.sum(axis=1)                                             # kW nhiệt sưởi
        cost = we * (fan + chill) + wg * gas + self._penalty(T1, lo, hi, wz)
        k = int(np.argmin(cost))
        if cost[k] < best["cost"]:
            best = {"cost": float(cost[k]), "on": True, "sp": float(sp[k]), "rc": float(rc[k]),
                    "tsa": float(tsa[k]), "P": float(P[k]), "G": G[k].copy(), "Q": Q[k].copy(),
                    "T1": T1[k]}
        else:
            best["T1"] = T_off
        return best

    # ------------------------------------------------------------------ chính
    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        ang = math.atan2(obs[self.i_hs], obs[self.i_hc]) % (2 * math.pi)
        hour = ang * 24.0 / (2 * math.pi)
        dow = int(math.atan2(obs[self.i_ds], obs[self.i_dc]) % (2 * math.pi) * 7 / (2 * math.pi) + 1e-6) % 7
        weekday = dow < 5
        occ = self.i_occ is not None and obs[self.i_occ] > 1e-6
        cm_now = (obs[self.i_cm_now] > 0.5) if self.i_cm_now is not None else \
            (weekday and self.start_h <= hour < self.end_h)
        Tw = float(obs[self.i_tw]) if self.i_tw is not None else self.r_tw[1]
        T_obs = obs[self.z_obs] * self.t_std + self.t_mean

        # ---- 1. học mô hình từ bước vừa quan sát được (lệnh của 2 lần gọi trước)
        flags = (bool(cm_now), bool(occ))
        if self.prev_T is not None and len(self.hist) >= 2:
            G, Tsa, Q = self.hist[-2]
            self._kalman(self.prev_T, T_obs, G, Tsa, Q, jump=flags != self.prev_flags)
        # ---- 2. bù trễ: nhiệt độ hiện tại = dự đoán từ lệnh đã gửi lần trước
        if self.hist:
            G, Tsa, Q = self.hist[-1]
            T_now = self._predict(T_obs, G, Tsa, Q)
        else:
            T_now = T_obs.copy()
        self.prev_T, self.prev_flags = T_obs, flags

        # ---- 4. lớp giám sát: chế độ và dải mục tiêu cho từng phòng
        self.step += 1
        if occ:
            self.last_occ_step = self.step
        empty_h = (self.step - self.last_occ_step) * 5.0 / 60.0      # nhà đã trống bao lâu
        if self.day != dow:
            self.day, self.seen_occ = dow, False
        if occ:
            self.seen_occ = True
        cm_work = bool(cm_now and weekday)
        # (e) đếm số bước liền kể từ giờ làm mà chưa ai đến
        self.empty_cm_steps = self.empty_cm_steps + 1 if (cm_work and not self.seen_occ) else 0
        if occ:
            mode = "occ"
        elif cm_work:
            if self.seen_occ:
                mode = "unocc" if hour >= self.LEAVE_HOUR else "occ"
            else:
                still_waiting = hour < self.HOLIDAY_HOUR and self.empty_cm_steps < self.k_holiday
                mode = "occ" if still_waiting else "unocc"
        else:
            mode = "unocc"
        # thời gian tới giờ mở cửa (giờ), chỉ khi ngày đó là ngày làm việc
        tts = (self.start_h - hour) % 24.0
        next_day = dow if hour < self.start_h else (dow + 1) % 7
        pre = mode == "unocc" and next_day < 5 and not cm_work and tts <= 12.0
        # số giờ tới lần mở cửa kế tiếp (bỏ qua thứ Bảy, Chủ nhật)
        d, h_next = next_day, tts
        while d >= 5:
            d, h_next = (d + 1) % 7, h_next + 24.0
        floor = self.FLOOR_LONG_K if h_next > self.LONG_EMPTY_H else self.FLOOR_K   # (a)

        lo_c, hi_c = self.comfort
        oats = [float(obs[a["oat"]]) for a in self.ahus if a["oat"] is not None]
        Tout_now = float(np.mean(oats)) if oats else 283.0
        # (g) chế độ rét sâu: nhà nguội sâu rồi sưởi dồn thì phải sưởi cả lượng gió tươi rất lạnh
        # với lưu lượng lớn => đắt hơn giữ ấm vừa phải. Đo được: fairbanks_1 (TB 252 K) tệ đi
        # với sàn 266 K, còn các bài TB >= 262 K đều tốt lên. Khi rét sâu, dùng cách của v2.
        a_t = 1.0 / self.TOUT_TAU_STEPS
        self.tout_ema = Tout_now if self.tout_ema is None else (1 - a_t) * self.tout_ema + a_t * Tout_now
        if self.deep_cold:
            self.deep_cold = self.tout_ema < self.COLD_K + self.COLD_HYST
        else:
            self.deep_cold = self.tout_ema < self.COLD_K - self.COLD_HYST
        if self.deep_cold:
            floor = self.COLD_FLOOR_K
        # (b) khởi động tối ưu: lead = L x chênh nhiệt trong-ngoài, L tự học mỗi sáng
        kind = "long" if empty_h + tts > self.LONG_EMPTY_H else "short"
        if self.morning is not None:
            kind = self.morning["kind"]
        lead_h = float(np.clip(self.L[kind] * max(lo_c - Tout_now, 3.0), *self.LEAD_LIM))
        cold_q = float(np.mean(np.sort(T_now)[: max(1, self.nz // 4)]))   # 25% phòng lạnh nhất
        if pre and tts <= lead_h and self.morning is None and not self.deep_cold:
            self.morning = {"kind": kind, "lead": lead_h, "reach": None,
                            "heat": cold_q < lo_c - 0.3}
        if self.morning is not None and pre and self.morning["reach"] is None and cold_q >= lo_c:
            self.morning["reach"] = tts
        if cm_work and not self.prev_cm and self.morning is not None:
            m = self.morning
            if m["heat"]:
                short = max(0.0, lo_c - cold_q)
                L = self.L[m["kind"]]
                if short > 0.1:
                    L *= 1.0 + min(0.5, 0.4 * short)                     # tới muộn => khởi động sớm hơn
                elif m["reach"] is not None and m["reach"] > 0.25:
                    L *= max(0.7, 1.0 - 0.5 * (m["reach"] - 0.25) / max(m["lead"], 0.5))  # tới quá sớm
                self.L[m["kind"]] = float(np.clip(L, *self.L_LIM))
            self.morning = None
        elif self.morning is not None and not pre and not cm_work:
            self.morning = None
        self.prev_cm = cm_work

        if mode == "occ":
            hs = np.where(self.z_hs >= 0, obs[np.maximum(self.z_hs, 0)], lo_c)
            cs = np.where(self.z_cs >= 0, obs[np.maximum(self.z_cs, 0)], hi_c)
            bad = ~(np.isfinite(hs) & np.isfinite(cs) & (cs - hs > 2 * self.MARGIN + 0.2))
            hs = np.where(bad, lo_c, hs)
            cs = np.where(bad, hi_c, cs)
            # (d) khâu tích phân: chỉ học khi có người và đã qua 2 giờ khởi động buổi sáng
            if occ and hour >= self.start_h + 2.0:
                e_lo, e_hi = hs - T_obs, T_obs - cs
                self.bias_lo = np.where(e_lo > 0, self.bias_lo + self.KI_BIAS * e_lo,
                                        self.bias_lo * self.BIAS_DECAY)
                self.bias_hi = np.where(e_hi > 0, self.bias_hi + self.KI_BIAS * e_hi,
                                        self.bias_hi * self.BIAS_DECAY)
                self.bias_lo = np.clip(self.bias_lo, 0.0, self.BIAS_MAX)
                self.bias_hi = np.clip(self.bias_hi, 0.0, self.BIAS_MAX)
            lo_t = hs + self.MARGIN + self.bias_lo
            hi_t = cs - self.MARGIN - self.bias_hi
            w = np.full(self.nz, self.w_comf)
        elif pre:
            if self.deep_cold:     # như v2: dốc đều từ sàn lên, phạt đủ trong suốt giai đoạn này
                lo_p = max(floor, lo_c - self.COLD_RAMP_K_PER_H * tts)
                heat_on = True
            else:
                heat_on = tts <= lead_h
                lo_p = lo_c if heat_on else floor
            # (c) làm mát trước: xong trước giờ mở cửa COOL_LEAD_H; gió ngoài mát thì làm sớm
            free = Tout_now < hi_c - self.FREE_COOL_K
            ramp = self.RAMP_K_PER_H if free else self.COOL_RAMP_K_PER_H
            hi_p = min(self.CEIL_K, hi_c + ramp * max(tts - self.COOL_LEAD_H, 0.0))
            cool_on = hi_p < self.CEIL_K
            lo_t = np.full(self.nz, lo_p + self.MARGIN) + (self.bias_lo if heat_on and (not self.deep_cold or tts <= 1.0) else 0.0)
            hi_t = np.full(self.nz, hi_p - self.MARGIN) - (self.bias_hi if tts <= self.COOL_LEAD_H else 0.0)
            w = np.full(self.nz, self.w_comf if (heat_on or cool_on) else self.w_comf * self.UNOCC_W)
        else:
            lo_t = np.full(self.nz, floor)
            hi_t = np.full(self.nz, self.CEIL_K)
            w = np.full(self.nz, self.w_comf * self.UNOCC_W)
        # dải không được bị lật (bù tích phân lớn ở cả 2 phía)
        mid = 0.5 * (lo_t + hi_t)
        thin = hi_t - lo_t < 0.2
        lo_t = np.where(thin, mid - 0.1, lo_t)
        hi_t = np.where(thin, mid + 0.1, hi_t)

        # ---- 3. tối ưu từng AHU
        we, wg = self._weights(hour, weekday)
        cont = np.zeros(self.n_cont, dtype=np.float32)
        disc = np.zeros(self.n_disc, dtype=np.int32)
        G_all = np.zeros(self.nz)
        Tsa_all = np.full(self.nz, 290.0)
        Q_all = np.zeros(self.nz)
        tw_need = self.r_tw[0]
        any_q = False
        for ahu in self.ahus:
            zs = ahu["zones"]
            if ahu["rec"] is not None:
                cont[ahu["rec"]] = self._norm(REC_MAX, self.r_rec)
            if len(zs) == 0:
                cont[ahu["temp"]] = -1.0
                if ahu["pres"] is not None:
                    cont[ahu["pres"]] = -1.0
                continue
            Tout = float(obs[ahu["oat"]]) if ahu["oat"] is not None else 283.0
            b = self._plan_ahu(ahu, T_now, Tout, Tw, lo_t, hi_t, w, we, wg)
            dmp_i, vlv_i = self.z_dmp[zs], self.z_vlv[zs]
            if not b["on"]:
                disc[ahu["disc"]] = 0
                cont[ahu["temp"]] = -1.0
                if ahu["pres"] is not None:
                    cont[ahu["pres"]] = -1.0
                cont[dmp_i[dmp_i >= 0]] = self._norm(DAMPER_MIN, self.r_dmp)
                cont[vlv_i[vlv_i >= 0]] = -1.0
                continue
            disc[ahu["disc"]] = 1
            cont[ahu["temp"]] = self._norm(b["sp"], self.r_sat)
            if ahu["pres"] is not None:
                cont[ahu["pres"]] = self._norm(b["P"], self.r_sp)
            if ahu["rec"] is not None:
                cont[ahu["rec"]] = self._norm(b["rc"], self.r_rec)
            fcap = VAV_MAX_FLOW * math.sqrt(b["P"] / P_MAX)
            damper = np.clip(b["G"] / RHO_CP / fcap, DAMPER_MIN, 1.0)
            dt_w = max(Tw - b["tsa"], 1.0)
            valve = np.clip(b["Q"] / (dt_w * self.wcap), 0.0, 1.0)
            ok = dmp_i >= 0
            cont[dmp_i[ok]] = self._norm(damper[ok], self.r_dmp)
            ok = vlv_i >= 0
            cont[vlv_i[ok]] = self._norm(valve[ok], self.r_vlv)
            G_all[zs] = damper * fcap * RHO_CP
            Tsa_all[zs] = b["tsa"]
            Q_all[zs] = b["Q"]
            hq = b["Q"] > 1e-3
            if np.any(hq):
                any_q = True
                tdel = b["tsa"] + b["Q"][hq] / np.maximum(b["G"][hq], 1e-6)
                need = np.maximum(b["tsa"] + b["Q"][hq] / self.wcap, tdel)
                # phòng bị thiếu nhiệt (chưa tới mục tiêu) => cần nước nóng hơn
                if np.any(b["T1"][hq] < lo_t[zs][hq] - 0.05):
                    need = np.append(need, self.r_tw[1])
                tw_need = max(tw_need, float(np.max(need)) + self.WATER_MARGIN)

        # ---- nước nóng: vừa đủ, giữ lại một lúc (bồn nóng lên chậm), làm nóng sẵn buổi sáng
        self.steps_since_heat = 0 if any_q else self.steps_since_heat + 1
        heating_season = self.steps_since_heat < 288
        self.tw_hold = max(tw_need, self.tw_hold - 0.5)
        # sàn đêm thấp nên có thể cả đêm không sưởi: vẫn làm nóng nước trước khi khởi động
        pre_h = 1.5 if self.deep_cold else lead_h + 0.5
        preheat_w = pre and tts <= pre_h and (heating_season or cold_q < lo_c - 0.3)
        if preheat_w:
            self.tw_hold = max(self.tw_hold, self.WATER_PREHEAT)
        tw_sp = float(np.clip(self.tw_hold, *self.r_tw))
        if self.water_t_idx is not None:
            cont[self.water_t_idx] = self._norm(tw_sp, self.r_tw)
        water_on = any_q or heating_season or preheat_w
        if self.water_p_idx is not None:
            cont[self.water_p_idx] = 1.0 if water_on else -1.0
        if self.water_disc is not None:
            disc[self.water_disc] = 1 if water_on else 0

        self.hist = (self.hist + [(G_all, Tsa_all, Q_all)])[-2:]
        return {"continuous_action": cont, "discrete_action": disc}


class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.inner = PhysicsPolicy(building_meta_data, action_spec)

    def __getattr__(self, name):            # cho phép eval.py --set chỉnh tham số
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __setattr__(self, name, value):
        if name != "inner" and "inner" in self.__dict__ and hasattr(PhysicsPolicy, name):
            setattr(self.inner, name, value)
            if name in ("A0", "REC_OPTIONS", "SP_STEP"):
                self.inner.sp_grid = np.arange(self.inner.r_sat[0], self.inner.r_sat[1] + 1e-6,
                                               self.inner.SP_STEP)
                self.inner.reset()
        else:
            object.__setattr__(self, name, value)

    def get_action(self, obs):
        return self.inner.get_action(obs)


if COMPETITION_DATA_FOLDER:
    smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
        competition_data_folder=COMPETITION_DATA_FOLDER)
else:
    smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
