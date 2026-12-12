# Kết quả v3 (policy3.py) trên 46 kịch bản, 6 máy Hetzner, 10/12/2026

Điểm = trung bình -reward, càng thấp càng tốt. v2 và cpu_b lấy từ các lần chạy trước.

### 30 bài train (n=30)
| | score | comf | energy | co2 | day | night | weekend |
|---|---|---|---|---|---|---|---|
| v2 | 0.00786 | 0.00044 | 0.00382 | 0.00359 | 0.00623 | 0.00132 | 0.00031 |
| cpu_b | 0.00726 | 0.00021 | 0.00368 | 0.00337 | 0.00606 | 0.00082 | 0.00038 |
| **v3** | 0.00798 | 0.00031 | 0.00391 | 0.00376 | 0.00568 | 0.00206 | 0.00023 |

v3 tốt hơn v2: 21/30 bài; tốt hơn cpu_b: 2/30 bài

| kịch bản | v2 | cpu_b | v3 | v3 comf | v3 night |
|---|---|---|---|---|---|
| building_train_8/fairbanks_8 | 0.02674 | 0.02371 | 0.02619 | 0.00091 | 0.0096 |
| building_train_2/singapore_1 | 0.00510 | 0.00471 | 0.00493 | 0.00028 | 0.0004 |
| building_train_2/phoenix_6 | 0.00765 | 0.00724 | 0.00750 | 0.00027 | 0.0008 |
| building_train_4/singapore_3 | 0.00710 | 0.00696 | 0.00697 | 0.00033 | 0.0005 |
| building_train_7/phoenix_3 | 0.00578 | 0.00546 | 0.00565 | 0.00015 | 0.0001 |
| building_train_4/atlanta_5 | 0.00677 | 0.00641 | 0.00664 | 0.00030 | 0.0003 |
| building_train_5/singapore_4 | 0.00572 | 0.00545 | 0.00560 | 0.00030 | 0.0004 |
| building_train_8/singapore_7 | 0.00570 | 0.00537 | 0.00558 | 0.00029 | 0.0004 |
| building_train_1/singapore_8 | 0.00667 | 0.00651 | 0.00655 | 0.00031 | 0.0004 |
| building_train_2/fairbanks_2 | 0.01360 | 0.01253 | 0.01348 | 0.00046 | 0.0071 |
| building_train_1/phoenix_5 | 0.01484 | 0.01427 | 0.01473 | 0.00036 | 0.0012 |
| building_train_2/atlanta_3 | 0.00306 | 0.00283 | 0.00295 | 0.00015 | 0.0001 |
| building_train_5/atlanta_6 | 0.00443 | 0.00414 | 0.00432 | 0.00024 | 0.0002 |
| building_train_7/singapore_6 | 0.00583 | 0.00557 | 0.00573 | 0.00022 | 0.0003 |
| building_train_7/denver_5 | 0.00446 | 0.00435 | 0.00437 | 0.00013 | 0.0001 |
| building_train_8/phoenix_4 | 0.01012 | 0.00968 | 0.01003 | 0.00027 | 0.0010 |
| building_train_8/denver_6 | 0.00325 | 0.00320 | 0.00317 | 0.00010 | 0.0001 |
| building_train_5/fairbanks_5 | 0.00152 | 0.00149 | 0.00147 | 0.00007 | 0.0001 |
| building_train_2/denver_8 | 0.00442 | 0.00413 | 0.00440 | 0.00023 | 0.0016 |
| building_train_7/atlanta_8 | 0.00699 | 0.00636 | 0.00698 | 0.00020 | 0.0023 |
| building_train_7/fairbanks_7 | 0.00848 | 0.00801 | 0.00847 | 0.00020 | 0.0023 |
| building_train_4/phoenix_8 | 0.00142 | 0.00138 | 0.00142 | 0.00007 | 0.0003 |
| building_train_1/denver_7 | 0.00184 | 0.00181 | 0.00186 | 0.00007 | 0.0006 |
| building_train_5/phoenix_1 | 0.00235 | 0.00228 | 0.00238 | 0.00012 | 0.0007 |
| building_train_5/denver_3 | 0.00408 | 0.00385 | 0.00412 | 0.00024 | 0.0010 |
| building_train_1/atlanta_2 | 0.00313 | 0.00295 | 0.00318 | 0.00011 | 0.0007 |
| building_train_4/fairbanks_4 | 0.00132 | 0.00135 | 0.00138 | 0.00006 | 0.0005 |
| building_train_4/denver_2 | 0.00567 | 0.00518 | 0.00573 | 0.00020 | 0.0021 |
| building_train_8/atlanta_1 | 0.00498 | 0.00455 | 0.00507 | 0.00021 | 0.0022 |
| building_train_1/fairbanks_1 | 0.05270 | 0.04598 | 0.05854 | 0.00236 | 0.0243 |

### 16 bài khó (n=16)
| | score | comf | energy | co2 | day | night | weekend |
|---|---|---|---|---|---|---|---|
| v2 | 0.01495 | 0.00062 | 0.00481 | 0.00953 | 0.01027 | 0.00347 | 0.00118 |
| cpu_b | 0.01403 | 0.00088 | 0.00432 | 0.00882 | 0.01024 | 0.00219 | 0.00159 |
| **v3** | 0.01458 | 0.00048 | 0.00479 | 0.00931 | 0.00981 | 0.00451 | 0.00025 |

v3 tốt hơn v2: 12/16 bài; tốt hơn cpu_b: 3/16 bài

| kịch bản | v2 | cpu_b | v3 | v3 comf | v3 night |
|---|---|---|---|---|---|
| building_stress_2/denver_1 | 0.01900 | 0.01782 | 0.01635 | 0.00054 | 0.0070 |
| building_train_7/minneapolis_1 | 0.04106 | 0.03874 | 0.03882 | 0.00084 | 0.0101 |
| building_train_2/denver_1 | 0.00918 | 0.00882 | 0.00855 | 0.00039 | 0.0035 |
| building_train_4/denver_1 | 0.01114 | 0.01038 | 0.01051 | 0.00037 | 0.0036 |
| building_train_2/minneapolis_8 | 0.00594 | 0.00584 | 0.00568 | 0.00024 | 0.0020 |
| building_stress_4/singapore_5 | 0.00513 | 0.00463 | 0.00498 | 0.00033 | 0.0003 |
| building_train_5/fairbanks_3 | 0.01537 | 0.01364 | 0.01525 | 0.00063 | 0.0046 |
| building_train_4/minneapolis_5 | 0.00451 | 0.00427 | 0.00440 | 0.00022 | 0.0002 |
| building_stress_3/phoenix_5 | 0.00750 | 0.00691 | 0.00741 | 0.00029 | 0.0008 |
| building_stress_6/fairbanks_6 | 0.00299 | 0.00271 | 0.00294 | 0.00017 | 0.0012 |
| building_stress_5/atlanta_7 | 0.00169 | 0.00160 | 0.00165 | 0.00017 | 0.0005 |
| building_train_7/atlanta_1 | 0.00738 | 0.00691 | 0.00736 | 0.00020 | 0.0023 |
| building_stress_1/minneapolis_2 | 0.00897 | 0.00823 | 0.00903 | 0.00028 | 0.0023 |
| building_train_8/minneapolis_3 | 0.00750 | 0.00683 | 0.00762 | 0.00029 | 0.0027 |
| building_train_1/minneapolis_1 | 0.03058 | 0.02622 | 0.03092 | 0.00132 | 0.0073 |
| building_train_7/fairbanks_1 | 0.06127 | 0.06087 | 0.06181 | 0.00140 | 0.0238 |

## v3 sửa (chế độ rét sâu COLD_K=257) trên 8 bài lạnh

| kịch bản | v2 | cpu_b | v3 | v3 sửa | sửa: comf | sửa: night |
|---|---|---|---|---|---|---|
| S building_stress_1/minneapolis_2 | 0.00897 | 0.00823 | 0.00903 | **0.00903** | 0.00028 | 0.0023 |
| S building_train_1/minneapolis_1 | 0.03058 | 0.02622 | 0.03092 | **0.03118** | 0.00135 | 0.0069 |
| S building_train_5/fairbanks_3 | 0.01537 | 0.01364 | 0.01525 | **0.01525** | 0.00063 | 0.0046 |
| S building_train_7/fairbanks_1 | 0.06127 | 0.06087 | 0.06181 | **0.06178** | 0.00166 | 0.0154 |
| S building_train_7/minneapolis_1 | 0.04106 | 0.03874 | 0.03882 | **0.03951** | 0.00084 | 0.0093 |
| T building_train_1/fairbanks_1 | 0.05270 | 0.04598 | 0.05854 | **0.05514** | 0.00304 | 0.0131 |
| T building_train_2/fairbanks_2 | 0.01360 | 0.01253 | 0.01348 | **0.01337** | 0.00076 | 0.0059 |
| T building_train_8/fairbanks_8 | 0.02674 | 0.02371 | 0.02619 | **0.02639** | 0.00086 | 0.0092 |
v2: tổng 8 bài 0.25029
cpu_b: tổng 8 bài 0.22992
v3: tổng 8 bài 0.25404
v3 sửa: tổng 8 bài 0.25165

## Tắt từng phần trên 2 bài fairbanks_1 (TB 2 bài; v2 = 0.05699, v3 sửa = 0.05846)

```
MEAN COLD_K=300 n=2 score=0.05815 comfort=0.00241 energy=0.01647 carbon=0.03927 | day=0.04101 night=0.01250 weekend=0.00463 | 761s
MEAN COLD_K=300 KI_BIAS=0 n=2 score=0.05749 comfort=0.00277 energy=0.01614 carbon=0.03858 | day=0.04032 night=0.01254 weekend=0.00463 | 775s
MEAN COLD_K=300 KI_BIAS=0 FLOW_RETURN=false n=2 score=0.05710 comfort=0.00264 energy=0.01606 carbon=0.03840 | day=0.03986 night=0.01247 weekend=0.00476 | 766s
MEAN KI_BIAS=0 n=2 score=0.05778 comfort=0.00275 energy=0.01628 carbon=0.03876 | day=0.03895 night=0.01401 weekend=0.00483 | 761s
MEAN FLOW_RETURN=false n=2 score=0.05781 comfort=0.00219 energy=0.01648 carbon=0.03914 | day=0.03892 night=0.01437 weekend=0.00452 | 768s
```

## Đủ 46 bài: A = FLOW_RETURN=false, B = FLOW_RETURN=false KI_BIAS=0 (cả hai có chế độ rét sâu), 10/12/2026

### 30 bài train

| bản | n | score | comf | energy | co2 | day | night | weekend | thắng v2 |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 30 | 0.00786 | 0.00044 | 0.00382 | 0.00359 | 0.00623 | 0.00132 | 0.00031 | 0/30 |
| cpu_b | 30 | 0.00726 | 0.00021 | 0.00368 | 0.00337 | 0.00606 | 0.00082 | 0.00038 | 29/30 |
| v3 | 30 | 0.00798 | 0.00031 | 0.00391 | 0.00376 | 0.00568 | 0.00206 | 0.00023 | 21/30 |
| A | 30 | 0.00780 | 0.00033 | 0.00385 | 0.00363 | 0.00595 | 0.00164 | 0.00021 | 22/30 |
| B | 30 | 0.00776 | 0.00035 | 0.00383 | 0.00359 | 0.00593 | 0.00162 | 0.00021 | 22/30 |

### 16 bài khó

| bản | n | score | comf | energy | co2 | day | night | weekend | thắng v2 |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 16 | 0.01495 | 0.00062 | 0.00481 | 0.00953 | 0.01027 | 0.00347 | 0.00118 | 0/16 |
| cpu_b | 16 | 0.01403 | 0.00088 | 0.00432 | 0.00882 | 0.01024 | 0.00219 | 0.00159 | 16/16 |
| v3 | 16 | 0.01458 | 0.00048 | 0.00479 | 0.00931 | 0.00981 | 0.00451 | 0.00025 | 12/16 |
| A | 16 | 0.01452 | 0.00048 | 0.00476 | 0.00929 | 0.00984 | 0.00396 | 0.00071 | 13/16 |
| B | 16 | 0.01445 | 0.00049 | 0.00473 | 0.00923 | 0.00983 | 0.00392 | 0.00071 | 15/16 |

### Từng bài (score)

| kịch bản | v2 | cpu_b | v3 | A | B |
|---|---|---|---|---|---|
| S building_stress_1/minneapolis_2 | 0.00897 | 0.00823 | 0.00903 | 0.00880 | 0.00879 |
| S building_stress_2/denver_1 | 0.01900 | 0.01782 | 0.01635 | 0.01631 | 0.01625 |
| S building_stress_3/phoenix_5 | 0.00750 | 0.00691 | 0.00741 | 0.00742 | 0.00742 |
| S building_stress_4/singapore_5 | 0.00513 | 0.00463 | 0.00498 | 0.00498 | 0.00498 |
| S building_stress_5/atlanta_7 | 0.00169 | 0.00160 | 0.00165 | 0.00164 | 0.00164 |
| S building_stress_6/fairbanks_6 | 0.00299 | 0.00271 | 0.00294 | 0.00294 | 0.00294 |
| S building_train_1/minneapolis_1 | 0.03058 | 0.02622 | 0.03092 | 0.03066 | 0.03031 |
| S building_train_2/denver_1 | 0.00918 | 0.00882 | 0.00855 | 0.00853 | 0.00853 |
| S building_train_2/minneapolis_8 | 0.00594 | 0.00584 | 0.00568 | 0.00565 | 0.00565 |
| S building_train_4/denver_1 | 0.01114 | 0.01038 | 0.01051 | 0.01046 | 0.01044 |
| S building_train_4/minneapolis_5 | 0.00451 | 0.00427 | 0.00440 | 0.00440 | 0.00440 |
| S building_train_5/fairbanks_3 | 0.01537 | 0.01364 | 0.01525 | 0.01507 | 0.01502 |
| S building_train_7/atlanta_1 | 0.00738 | 0.00691 | 0.00736 | 0.00732 | 0.00734 |
| S building_train_7/fairbanks_1 | 0.06127 | 0.06087 | 0.06181 | 0.06138 | 0.06099 |
| S building_train_7/minneapolis_1 | 0.04106 | 0.03874 | 0.03882 | 0.03924 | 0.03905 |
| S building_train_8/minneapolis_3 | 0.00750 | 0.00683 | 0.00762 | 0.00752 | 0.00752 |
| T building_train_1/atlanta_2 | 0.00313 | 0.00295 | 0.00318 | 0.00315 | 0.00315 |
| T building_train_1/denver_7 | 0.00184 | 0.00181 | 0.00186 | 0.00186 | 0.00186 |
| T building_train_1/fairbanks_1 | 0.05270 | 0.04598 | 0.05854 | 0.05423 | 0.05321 |
| T building_train_1/phoenix_5 | 0.01484 | 0.01427 | 0.01473 | 0.01476 | 0.01476 |
| T building_train_1/singapore_8 | 0.00667 | 0.00651 | 0.00655 | 0.00655 | 0.00655 |
| T building_train_2/atlanta_3 | 0.00306 | 0.00283 | 0.00295 | 0.00295 | 0.00295 |
| T building_train_2/denver_8 | 0.00442 | 0.00413 | 0.00440 | 0.00438 | 0.00437 |
| T building_train_2/fairbanks_2 | 0.01360 | 0.01253 | 0.01348 | 0.01312 | 0.01294 |
| T building_train_2/phoenix_6 | 0.00765 | 0.00724 | 0.00750 | 0.00751 | 0.00751 |
| T building_train_2/singapore_1 | 0.00510 | 0.00471 | 0.00493 | 0.00493 | 0.00493 |
| T building_train_4/atlanta_5 | 0.00677 | 0.00641 | 0.00664 | 0.00664 | 0.00664 |
| T building_train_4/denver_2 | 0.00567 | 0.00518 | 0.00573 | 0.00568 | 0.00567 |
| T building_train_4/fairbanks_4 | 0.00132 | 0.00135 | 0.00138 | 0.00137 | 0.00137 |
| T building_train_4/phoenix_8 | 0.00142 | 0.00138 | 0.00142 | 0.00141 | 0.00141 |
| T building_train_4/singapore_3 | 0.00710 | 0.00696 | 0.00697 | 0.00697 | 0.00697 |
| T building_train_5/atlanta_6 | 0.00443 | 0.00414 | 0.00432 | 0.00432 | 0.00432 |
| T building_train_5/denver_3 | 0.00408 | 0.00385 | 0.00412 | 0.00409 | 0.00409 |
| T building_train_5/fairbanks_5 | 0.00152 | 0.00149 | 0.00147 | 0.00148 | 0.00148 |
| T building_train_5/phoenix_1 | 0.00235 | 0.00228 | 0.00238 | 0.00237 | 0.00237 |
| T building_train_5/singapore_4 | 0.00572 | 0.00545 | 0.00560 | 0.00560 | 0.00560 |
| T building_train_7/atlanta_8 | 0.00699 | 0.00636 | 0.00698 | 0.00693 | 0.00694 |
| T building_train_7/denver_5 | 0.00446 | 0.00435 | 0.00437 | 0.00437 | 0.00437 |
| T building_train_7/fairbanks_7 | 0.00848 | 0.00801 | 0.00847 | 0.00842 | 0.00843 |
| T building_train_7/phoenix_3 | 0.00578 | 0.00546 | 0.00565 | 0.00565 | 0.00565 |
| T building_train_7/singapore_6 | 0.00583 | 0.00557 | 0.00573 | 0.00573 | 0.00573 |
| T building_train_8/atlanta_1 | 0.00498 | 0.00455 | 0.00507 | 0.00503 | 0.00501 |
| T building_train_8/denver_6 | 0.00325 | 0.00320 | 0.00317 | 0.00318 | 0.00318 |
| T building_train_8/fairbanks_8 | 0.02674 | 0.02371 | 0.02619 | 0.02577 | 0.02573 |
| T building_train_8/phoenix_4 | 0.01012 | 0.00968 | 0.01003 | 0.01004 | 0.01004 |
| T building_train_8/singapore_7 | 0.00570 | 0.00537 | 0.00558 | 0.00558 | 0.00558 |
