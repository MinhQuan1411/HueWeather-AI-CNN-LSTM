<p align="center">
  <img src="docs/images/hutech_logo.png" alt="HUTECH" width="110"/>
</p>

<h1 align="center">🌤️ HueWeather AI — Dự báo thời tiết Thành phố Huế bằng CNN 1D + LSTM</h1>

<p align="center">
  <b>Đề tài Nghiên cứu khoa học sinh viên — Trường Đại học Công nghệ TP.HCM (HUTECH) · 2026</b><br/>
  Mô hình học sâu đa biến (21 biến khí tượng → 7 biến dự báo) · Ensemble LightGBM · Ước lượng độ bất định bằng Monte Carlo Dropout · Giao diện web Streamlit
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-Ensemble-9ACD32"/>
  <img src="https://img.shields.io/badge/scikit--learn-MinMax%20%7C%20Metrics-F7931E?logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/Data-ERA5%20%2B%20Open--Meteo-0EA5E9"/>
</p>

---

## 📑 Mục lục
1. [Giới thiệu đề tài](#1-giới-thiệu-đề-tài)
2. [Sơ đồ khối hệ thống](#2-sơ-đồ-khối-hệ-thống)
3. [Dữ liệu](#3-dữ-liệu)
4. [Mô hình AI](#4-mô-hình-ai)
5. [Kết quả thực nghiệm](#5-kết-quả-thực-nghiệm)
6. [Giao diện web Streamlit](#6-giao-diện-web-streamlit)
7. [Cấu trúc thư mục](#7-cấu-trúc-thư-mục)
8. [Cài đặt & chạy](#8-cài-đặt--chạy)
9. [Ưu điểm](#9--ưu-điểm)
10. [Nhược điểm](#10-️-nhược-điểm)
11. [Lỗ hổng còn tồn tại & hướng khắc phục](#11--lỗ-hổng-còn-tồn-tại--hướng-khắc-phục)
12. [Hướng phát triển](#12--hướng-phát-triển)
13. [Nguồn dữ liệu & giấy phép](#13-nguồn-dữ-liệu--giấy-phép)
14. [Sinh viên thực hiện](#14--sinh-viên-thực-hiện)

---

## 1. Giới thiệu đề tài

Huế là địa phương chịu ảnh hưởng mạnh của mưa lớn, lũ lụt và gió mùa Đông Bắc. Đề tài xây dựng một hệ thống **dự báo thời tiết theo ngày cho Thành phố Huế** (toạ độ ≈ 16,47° N – 107,59° E) dựa trên học sâu:

- **Học từ 10 năm dữ liệu lịch sử** (01/01/2015 → 01/01/2025): ERA5 theo giờ, bổ sung thêm 16 biến từ Open-Meteo Archive API.
- **Mô hình lai CNN 1D + LSTM**:
  - lớp CNN 1D trích đặc trưng cục bộ trong cửa sổ 30 ngày;
  - lớp LSTM học quan hệ theo thời gian;
  - đầu ra là 7 biến của ngày hôm sau.
- **Ensemble với LightGBM**: kết hợp theo tỉ lệ 0,65 mạng nơ-ron + 0,35 LightGBM.
- **Monte Carlo Dropout**: ước lượng khoảng tin cậy 95% cho mỗi dự báo.
- **Ứng dụng web Streamlit** gồm 3 chức năng:
  - dự báo tối đa 90 ngày, so sánh với dữ liệu thật của API;
  - dự báo từ ngày mai bằng dữ liệu live;
  - thẻ thời tiết, lời khuyên theo ngày và cảnh báo (bão, mưa lớn, nắng nóng, nguy cơ lũ).

| Hạng mục | Giá trị |
|---|---|
| Khu vực | Thành phố Huế (16,4697 ; 107,5859) |
| Dữ liệu huấn luyện | 3.654 ngày (2015-01-01 → 2025-01-01) |
| Chia tập | 70% train · 15% validation · 15% test (theo thứ tự thời gian) |
| Cửa sổ đầu vào | 30 ngày × 21 biến |
| Đầu ra | 7 biến của ngày t+1 |
| Tầm dự báo trên app | 1 – 90 ngày (dự báo đệ quy) |

---

## 2. Sơ đồ khối hệ thống

### 2.1 Kiến trúc tổng thể

```mermaid
flowchart LR
    subgraph SRC["📥 Nguồn dữ liệu"]
        ERA["🛰️ ERA5 qua Oikolab<br/>oiko_hue_2015_to_2025.csv<br/>theo giờ · 5 biến"]
        ARC["🌐 Open-Meteo Archive API<br/>16 biến bổ sung<br/>bức xạ, mây, đất, gió u/v…"]
        FCA["🌐 Open-Meteo Forecast API<br/>bù 5 ngày gần nhất"]
    end

    subgraph PRE["🧹 Tiền xử lý & đặc trưng"]
        MER["🔗 data_merge_api.py<br/>resample giờ → ngày<br/>ghép 21 biến"]
        CLN["🧽 Data_cleaner.py<br/>nội suy NaN · clip vật lý<br/>IQR cap (bound từ train)"]
        FEA["🧮 feature_pipeline.py<br/>time sin/cos · lag · rolling<br/>áp suất Δ · mưa tích luỹ"]
    end

    subgraph TRN["🧠 Huấn luyện"]
        SPL["✂️ Chia 70/15/15<br/>MinMaxScaler fit trên train"]
        NN["🧠 CNN 1D + LSTM<br/>21 → 7 biến"]
        GBM["🌲 LightGBM<br/>1 model / biến"]
    end

    subgraph STO["💾 Model & kết quả"]
        MOD["📦 model/*.keras · *.pkl<br/>scaler · cột · ensemble"]
        RES["📊 multi_results.json<br/>test_predictions.pkl"]
    end

    subgraph APP["🖥️ Ứng dụng"]
        INF["🔁 Dự báo đệ quy<br/>+ MC Dropout 95% CI"]
        EVA["📏 evaluate_with_baselines.py<br/>Persistence · Climatology · CV"]
        UI["🌐 Streamlit app.py<br/>thẻ thời tiết · lời khuyên · cảnh báo"]
    end

    ERA --> MER
    ARC --> MER
    MER --> CLN --> FEA --> SPL
    SPL --> NN
    SPL --> GBM
    NN --> MOD
    GBM --> MOD
    NN --> RES
    MOD --> INF
    FCA --> INF
    RES --> EVA
    INF --> UI
    EVA --> UI

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class ERA,ARC,FCA input
    class MER,CLN,FEA comm
    class SPL,NN,GBM proc
    class MOD,RES store
    class INF,EVA ctrl
    class UI out
    style SRC fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style PRE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style TRN fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style STO fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style APP fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Nguồn dữ liệu · 🟨 Tiền xử lý · 🟪 Huấn luyện / AI · 🩵 Lưu trữ · 🟩 Suy luận & đánh giá · 🟥 Giao diện người dùng</sub>

### 2.2 Kiến trúc mạng CNN 1D + LSTM (`build_cnn_lstm_multi_model`)

```mermaid
flowchart TB
    IN["📥 Input<br/>30 ngày × 21 biến (đã MinMax)"]
    subgraph CNN["🧩 Khối CNN 1D — trích đặc trưng cục bộ"]
        C1["Conv1D 128 · k=3 · ReLU"] --> B1["BatchNorm"] --> C2["Conv1D 128 · k=3 · ReLU"] --> P1["MaxPool 2 · Dropout 0.2"]
        P1 --> C3["Conv1D 64 · k=3 · ReLU"] --> B2["BatchNorm"] --> C4["Conv1D 64 · k=3 · ReLU"] --> P2["MaxPool 2 · Dropout 0.2"]
    end
    subgraph RNN["⏳ Khối LSTM — phụ thuộc thời gian"]
        L1["LSTM 128 · return_sequences"] --> D3["Dropout 0.2"] --> L2["LSTM 64"] --> D4["Dropout 0.3"]
    end
    subgraph HEAD["🎯 Khối Dense"]
        F1["Dense 128 · ReLU"] --> D5["Dropout 0.2"] --> F2["Dense 64 · ReLU"] --> OUT["Dense 7 (tuyến tính)"]
    end
    Y["📤 Ngày t+1<br/>nhiệt độ · lượng mưa · XS mưa<br/>tốc độ gió · hướng gió · gió giật · UV"]
    LGB["🌲 LightGBM × 7<br/>đầu vào = trung bình cửa sổ 30 ngày"]
    BL["⚖️ Blend<br/>0.65 × NN + 0.35 × LGBM"]
    MC["🎲 MC Dropout<br/>30 lần forward → mean ± std"]

    IN --> C1
    P2 --> L1
    D4 --> F1
    OUT --> BL
    IN --> LGB --> BL
    OUT -.-> MC
    BL --> Y
    MC -.-> Y

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class IN input
    class C1,B1,C2,P1,C3,B2,C4,P2 comm
    class L1,D3,L2,D4 proc
    class F1,D5,F2,OUT ctrl
    class LGB,BL,MC store
    class Y out
    style CNN fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style RNN fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style HEAD fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>Tối ưu: Adam lr = 3·10⁻⁴ · loss MSE · batch 32 · tối đa 300 epoch · EarlyStopping (patience 30) · ReduceLROnPlateau (patience 10, ×0,5). Lần train gần nhất dừng ở epoch 54.</sub>

### 2.3 Luồng "🔮 Dự báo Tương lai" trên app

```mermaid
sequenceDiagram
    autonumber
    actor U as 👤 Người dùng
    participant A as 🖥️ Streamlit app.py
    participant P as 🔁 predict_future_today.py
    participant W as 🌐 Open-Meteo API
    participant M as 💾 model/

    U->>A: Chọn số ngày (1–90), days_back, bấm "🚀 Bắt đầu"
    A->>P: fetch_and_combine_live_data(days_back)
    P->>W: Archive API (sau 2025-01-01 → hôm nay − 5)
    P->>W: Forecast API (bù 5 ngày gần nhất)
    W-->>P: Dữ liệu ngày, 21 biến
    P->>P: Ghép CSV 2015–2025 + live, thêm đặc trưng, làm sạch
    P->>M: Lưu data/live_training_data.csv
    A->>P: train_live_model() — CNN-LSTM + LightGBM (70/15/15)
    P->>M: Lưu cnn_lstm_live_multi.keras + scaler + ensemble
    A->>P: predict_future(n_days, MC Dropout)
    loop Mỗi ngày dự báo
        P->>P: Dự báo ngày t+1 từ 30 ngày gần nhất, thêm kết quả vào chuỗi
    end
    P-->>A: Bảng dự báo + khoảng tin cậy 95%
    A-->>U: Thẻ thời tiết, lời khuyên, cảnh báo, biểu đồ Plotly
```

---

## 3. Dữ liệu

| File | Nguồn | Kích thước | Mô tả |
|---|---|---|---|
| `data/oiko_hue_2015_to_2025.csv` | ERA5 (Copernicus) tải qua **Oikolab** | 87.696 dòng giờ · 10 cột | Nhiệt độ, điểm sương, độ ẩm, tốc độ và hướng gió; giờ UTC, `utc_offset = 7` |
| `data/oiko_hue_2015_2025.csv` | Sinh ra bởi `data_merge_api.py` | 3.654 dòng ngày · 190 cột | 21 biến đầu vào, đặc trưng thời gian, lag, rolling, nhãn cảnh báo, target t+1…t+30 |
| `data/live_training_data.csv` | Sinh ra khi chạy *Dự báo Tương lai* | — | **Không đưa lên repo**, app tự tạo lại |

**21 biến đầu vào của model** (`model/feature_cols_multi.pkl`):

| Nhóm | Biến |
|---|---|
| 10 biến gốc | `temperature`, `dewpoint_temperature`, `relative_humidity`, `wind_speed`, `wind_direction`, `precipitation`, `cloud_cover`, `pressure`, `wind_gust`, `uv_index` |
| 11 biến bổ sung (Open-Meteo) | `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `cloudcover_low/mid/high`, `visibility`, `soil_temperature_0cm`, `soil_moisture_0_1cm`, `wind_u_component_10m`, `wind_v_component_10m` |

**7 biến đầu ra** (`model/target_cols_multi.pkl`): `temperature`, `precipitation`, `precipitation_probability`, `wind_speed`, `wind_direction`, `wind_gust`, `uv_index`.

**Các bước làm sạch** (`Data_cleaner.py`, `_clean_train_val_test_split`):
1. Chuẩn hoá `datetime`, sắp xếp theo thời gian.
2. Nội suy tuyến tính → ffill → bfill → median.
3. Cắt (clip) theo giới hạn vật lý, ví dụ nhiệt độ 5–42 °C.
4. Cắt ngoại lai theo IQR (k = 3). **Ngưỡng chỉ tính trên tập train**, rồi áp dụng cho val và test.

---

## 4. Mô hình AI

| Thành phần | File / hàm | Chi tiết |
|---|---|---|
| CNN 1D + LSTM đa đầu ra | `train_monthly.py` → `build_cnn_lstm_multi_model` | Kiến trúc ở mục 2.2; đầu vào 30 ngày, dự báo ngày t+1 |
| Ensemble | `build_ensemble`, `blend_predictions` | 1 LightGBM mỗi biến (200 cây, depth 6, early stop 20); fallback `GradientBoostingRegressor` |
| Độ bất định | `mc_dropout_predict` | 30 lần forward với `training=True` → mean ± std → CI 95% |
| Dự báo nhiều ngày | `forecast_next_month.py`, `predict_future_today.py` | Đệ quy: kết quả ngày t+1 được nối vào chuỗi để dự báo t+2… (tối đa 90 ngày) |
| Baseline | `evaluate_with_baselines.py` | Persistence (y(t) = y(t−1)), Climatology (trung bình theo ngày-tháng), walk-forward CV 5 fold, ROC/AUC cho mưa |
| Model cũ (giữ tương thích) | `--use-api`, `--lstm-only` | CNN-LSTM / LSTM đơn biến cho nhiệt độ trung bình |

---

## 5. Kết quả thực nghiệm

### 5.1 Model chính `cnn_lstm_multi.keras` — tập test 15% (519 mẫu, ~07/2023 → 01/2025, dự báo 1 ngày)

| Biến | RMSE | MAE | R² | Đánh giá |
|---|---:|---:|---:|---|
| 🌡️ Nhiệt độ (°C) | 1,387 | 1,098 | **0,822** | Tốt |
| ☀️ Chỉ số UV | 0,948 | 0,768 | **0,641** | Khá |
| 🌧️ XS mưa (%) | 20,62 | 15,57 | 0,374 | Trung bình |
| 💨 Tốc độ gió | 0,818 | 0,592 | 0,349 | Trung bình |
| 🌧️ Lượng mưa (mm) | 7,70 | 5,08 | 0,333 | Trung bình (mưa cực trị khó dự báo) |
| 🌬️ Gió giật | 6,17 | 4,74 | 0,225 | Yếu |
| 🧭 Hướng gió (°) | 66,1 | 50,3 | 0,176 | Yếu (biến góc, chưa mã hoá sin/cos ở đầu ra) |

> Kết quả sau khi blend với LightGBM gần như không đổi (nhiệt độ R² 0,820, mưa 0,336). Ensemble hiện **chưa cải thiện** so với mạng nơ-ron đơn lẻ.
>
> Model nhiệt độ đơn biến cũ (`monthly_results.json`, chia 90/10) đạt **RMSE 0,875 °C, R² 0,933**.

### 5.2 Hình minh hoạ

**Dự báo 1 ngày trên tập test (2024) — phiên bản 15/03/2026:**

<img src="docs/images/test_set_ai_vs_thuc_te.png" width="760"/>

**Dự báo đệ quy 30 ngày từ CSV, so với dữ liệu API thật (01/2025):** sai lệch lớn. Nguyên nhân xem mục [Nhược điểm](#10-️-nhược-điểm).

<img src="docs/images/du_bao_30_ngay_vs_api.png" width="760"/>

**Dự báo tương lai 30 ngày (18/03 → 16/04/2026), chưa có dữ liệu thật để so sánh:**

<img src="docs/images/du_bao_tuong_lai_30_ngay.png" width="760"/>

### 5.3 Model live `cnn_lstm_live_multi.keras` (train trên 2015 → 13/03/2026)

| Biến | RMSE | MAE | R² |
|---|---:|---:|---:|
| Nhiệt độ | 2,905 | 2,179 | 0,297 |
| Lượng mưa | 16,44 | 9,56 | 0,027 |
| Tốc độ gió | 3,098 | 2,763 | **−1,867** |
| Chỉ số UV | 2,766 | 2,526 | **−1,281** |

R² âm nghĩa là kém hơn cả dự báo bằng giá trị trung bình. Nguyên nhân chính là **lỗi đơn vị và thiếu dữ liệu** ở phần dữ liệu live (xem mục 10).

---

## 6. Giao diện web Streamlit

| Trang | Chức năng |
|---|---|
| 🏠 **Trang chủ** | Thông tin model, metric test set, trạng thái các file dữ liệu |
| 📊 **Dự báo CSV** | Dự báo 1–90 ngày sau 01/01/2025; so sánh AI với API thật (RMSE/MAE/Bias); biểu đồ 5 panel; thẻ thời tiết |
| 🔮 **Dự báo Tương lai** | Lấy dữ liệu live → train lại (hoặc dùng model live có sẵn) → dự báo từ ngày mai; MC Dropout CI 95% |
| 📈 **Metrics & Đánh giá** | Biểu đồ RMSE/MAE/R² từng biến; bảng so sánh baseline; Diagnostics từ `evaluate_with_baselines.py` |
| ℹ️ **Hướng dẫn** | Cài đặt, cách dùng từng trang, cấu hình model |

**Cảnh báo tự động** (`weather_api.get_weather_alerts`):
- ⛈️ Bão / dông: `weather_code` 95/96/99 hoặc gió giật > 17;
- 🌧️ Mưa lớn: > 50 mm;
- 🔥 Nắng nóng: > 38 °C;
- 🌊 Nguy cơ lũ: > 100 mm.

Ngoài ra, `_get_advice_for_day` đưa ra **lời khuyên theo ngày** dưới dạng thẻ màu theo mức độ: nguy cơ lũ lụt, ngập úng đô thị, sạt lở khi đất bão hoà, dông sét, gió giật mạnh, nắng nóng và UV cao…

---

## 7. Cấu trúc thư mục

```text
HueWeather-AI-CNN-LSTM/
├── app.py                      # Ứng dụng Streamlit (5 trang)
├── RUN_APP.bat                 # Chạy nhanh trên Windows (tự cài thư viện nếu thiếu)
├── requirements.txt
├── weather_api.py              # Gọi Open-Meteo Archive/Forecast, retry, map weather code, cảnh báo
├── data_merge_api.py           # ERA5 giờ → ngày + ghép 16 biến API → oiko_hue_2015_2025.csv
├── Data_cleaner.py             # Làm sạch, clip vật lý, IQR, chia 70/15/15, chọn đặc trưng (mutual info)
├── feature_pipeline.py         # Pipeline đặc trưng dùng chung (time sin/cos, lag, rolling, Δáp suất…)
├── train_monthly.py            # Huấn luyện CNN 1D + LSTM + LightGBM + MC Dropout
├── forecast_next_month.py      # Dự báo tối đa 90 ngày sau CSV, so sánh API thật
├── predict_future_today.py     # Lấy dữ liệu live → train → dự báo từ ngày mai
├── evaluate_with_baselines.py  # Persistence / Climatology / walk-forward CV / ROC
├── check_model_artifacts.py    # Kiểm tra các file model/scaler/cột
├── test_feature_pipeline.py    # Unit test cho feature_pipeline (8 test)
├── Debug_api.py                # Thử từng biến của Open-Meteo Archive API
├── backup/                     # Phiên bản cũ của weather_api, forecast, benchmark
├── data/
│   ├── oiko_hue_2015_to_2025.csv   # ERA5 theo giờ (gốc)
│   ├── oiko_hue_2015_2025.csv      # Dữ liệu ngày 21 biến + đặc trưng (dùng để train)
│   └── anh-mo-ta.png               # Logo HUTECH
├── model/                      # Model đã train (.keras), scaler, ensemble, kết quả (.json/.pkl)
├── outputs/plots/              # Biểu đồ sinh ra khi chạy (không commit)
├── docs/images/                # Hình minh hoạ cho README
├── CHANGELOG_FIX.md · CHANGELOG_FEATUREPIPE.md · README_MONTHLY.md · LOGO_SETUP.md
```

---

## 8. Cài đặt & chạy

**Yêu cầu:** Python 3.11 (đã dùng khi phát triển), có Internet để gọi Open-Meteo.

```bash
git clone https://github.com/MinhQuan1411/HueWeather-AI-CNN-LSTM.git
cd HueWeather-AI-CNN-LSTM
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt lightgbm
```

> `lightgbm` không có trong `requirements.txt` nhưng được `train_monthly.py` import. Nếu thiếu, code tự chuyển sang `GradientBoostingRegressor`. Tuy vậy, cần cài để **load đúng** `model/ensemble_models.pkl`.

**Chạy app** (model đã train sẵn trong `model/`):

```bash
streamlit run app.py              # hoặc nhấp đúp RUN_APP.bat trên Windows → http://localhost:8501
```

**Chạy từng bước bằng dòng lệnh:**

```bash
python data_merge_api.py                 # (tuỳ chọn) tạo lại CSV ngày 21 biến từ ERA5 + API
python train_monthly.py                  # train CNN-LSTM + LightGBM (--quick: 5 epoch, --plot, --no-ensemble)
python forecast_next_month.py --days 30  # dự báo 30 ngày sau CSV, so sánh API thật
python predict_future_today.py --days 7  # dự báo 7 ngày từ ngày mai (--no-retrain: dùng model live có sẵn)
python evaluate_with_baselines.py --all-targets   # so với Persistence / Climatology
python test_feature_pipeline.py          # unit test
python check_model_artifacts.py          # kiểm tra file model
```

---

## 9. ✅ Ưu điểm

- **Chia dữ liệu đúng chuẩn chuỗi thời gian:**
  - 70/15/15 theo thứ tự thời gian, không xáo trộn;
  - `MinMaxScaler` và ngưỡng IQR chỉ học trên tập train, nên không rò rỉ thông tin từ test.
- **Mô hình lai hợp lý:** CNN 1D bắt biến động ngắn hạn, LSTM bắt xu hướng; có BatchNorm, Dropout, EarlyStopping và ReduceLROnPlateau để chống overfit.
- **Nhiều biến:** 21 biến đầu vào gồm bức xạ, mây ba tầng, độ ẩm đất, thành phần gió u/v; dự báo cùng lúc 7 biến.
- **Có ước lượng độ bất định** (MC Dropout, CI 95%), hiếm gặp ở đề tài sinh viên.
- **Có baseline và kiểm định:** Persistence, Climatology, walk-forward CV, ROC/AUC cho mưa, MAE/RMSE/MAPE/R²/Bias.
- **Dữ liệu tái lập được:** ERA5 + Open-Meteo đều miễn phí, có script tải lại; API có retry, xử lý timeout và lỗi 429.
- **App thân thiện:** tiếng Việt, thẻ thời tiết, lời khuyên theo ngày, cảnh báo, biểu đồ Plotly tương tác, chạy một cú nhấp bằng `RUN_APP.bat`.
- **Nhiệt độ dự báo tốt ở tầm 1 ngày:** R² 0,82, MAE ≈ 1,1 °C.

---

## 10. ⚠️ Nhược điểm

Các điểm dưới đây được kiểm tra trực tiếp từ code và dữ liệu trong repo.

| # | Nhược điểm | Bằng chứng trong code / dữ liệu | Ảnh hưởng |
|---|---|---|---|
| 1 | **Lệch đơn vị tốc độ gió** | Gió từ ERA5/Oikolab tính bằng **m/s**, trung bình 2,34. Các request Open-Meteo trong `weather_api.py` **không có** `wind_speed_unit=ms`, nên API trả **km/h**. Phần live sau 2025 có gió trung bình 7,15, gấp khoảng 3,6 lần. `wind_gust` lấy từ API nên toàn bộ là km/h (trung bình ≈ 32) nhưng app ghi là "m/s". | Model live học trên dữ liệu lẫn hai đơn vị, nên R² gió −1,87. Ngưỡng cảnh báo bão `wind_gust > 17` gần như **luôn bật**. Biểu đồ so sánh với API lệch khoảng 3,6 lần. |
| 2 | **UV của phần dữ liệu live toàn bằng 0** | Trong `live_training_data.csv`, các ngày sau 01/01/2025 có `uv_index` trung bình = 0,0. | Model live học sai, R² UV −1,28. |
| 3 | **Dự báo đệ quy giữ nguyên 15/21 biến đầu vào** | Trong `predict_future()` / `recursive_forecast_csv()`, `next_feat = row.get(c, seed_feat[-1, i])`: chỉ 6–7 biến được dự báo. Độ ẩm, áp suất, bức xạ, mây, đất… bị **đóng băng** ở giá trị ngày cuối. | Sai số tích luỹ nhanh, dự báo trở thành đường gần phẳng (hình 5.2). Tháng 01/2025 nhiệt độ lệch khoảng 5 °C (MAE 5,45). |
| 4 | **Ngày dự báo gán cứng từ "hôm nay + 1"** | `predict_future()` đặt `forecast_start = today + 1` kể cả khi dữ liệu seed dừng trước đó (Archive API trễ khoảng 5 ngày, hoặc dùng model cũ). | Có thể lệch ngày giữa chuỗi đầu vào và ngày ghi trên kết quả. |
| 5 | **Hai nguồn dữ liệu khác nhau** | Train dùng ERA5 qua Oikolab (5 biến) + Open-Meteo (16 biến); phần live chỉ dùng Open-Meteo. | Phân phối khác nhau giữa train và live, model live kém hơn model chính. |
| 6 | **`feature_pipeline` sinh khoảng 150 đặc trưng nhưng model không dùng** | Model chỉ lấy `ALL_MODEL_FEATURES` (21 biến gốc); `model/feature_cols_pipeline.pkl` là danh sách rỗng. | Tốn thời gian tính toán; tài liệu nói có lag/rolling nhưng model thực tế không học từ chúng. |
| 7 | **Rò rỉ nhẹ ở baseline và nội suy** | `temp_baseline_clim` lấy trung bình theo ngày-tháng trên **toàn bộ** dữ liệu, kể cả test. Nội suy NaN thực hiện trước khi chia tập. | Baseline Climatology trông tốt hơn thực tế; so sánh chưa hoàn toàn công bằng. |
| 8 | **Ensemble chưa hiệu quả** | LightGBM chỉ nhận **trung bình** của cửa sổ 30 ngày, mất thông tin thứ tự thời gian. | Kết quả sau blend không tốt hơn mạng nơ-ron. |
| 9 | **Chỉ số và mã hoá chưa phù hợp với một số biến** | MAPE của mưa là 340% do chia cho các ngày mưa rất nhỏ. Hướng gió (biến góc 0–360°) dùng MSE trực tiếp. | Chỉ số gây hiểu nhầm; hướng gió dự báo kém (R² 0,18). |
| 10 | **Mưa lớn và lũ dự báo yếu** | Loss MSE, dữ liệu theo ngày, không có cơ chế cho sự kiện hiếm. | Mưa cực trị bị đánh giá thấp, trong khi đây là điều quan trọng nhất với Huế. |
| 11 | **Code lặp và tài liệu chưa khớp** | `_PHYSICAL_BOUNDS`, `_fill_nan_series`, `_clean_seed_for_inference` lặp ở 4–5 file. Docstring ghi "22 biến input", thực tế là 21. `CHANGELOG` ghi `tests/test_feature_pipeline.py` nhưng file nằm ở thư mục gốc. | Khó bảo trì; sửa một chỗ dễ quên chỗ khác. |
| 12 | **Môi trường chưa cố định** | `requirements.txt` dùng `>=`, thiếu `lightgbm`; không ghi phiên bản TensorFlow đã train. | File `.keras` / `.pkl` có thể không load được với phiên bản thư viện khác. |
| 13 | **Train trực tiếp trong app** | Bấm "Bắt đầu" ở trang Dự báo Tương lai sẽ gọi API, train lại toàn bộ model và ghi đè file trong `model/`. | Chậm (vài phút), giao diện bị chặn trong lúc chạy. |

---

## 11. 🔐 Lỗ hổng còn tồn tại & hướng khắc phục

> Dành cho người muốn **tải về sử dụng hoặc triển khai** dự án.

| Mức | Lỗ hổng | Rủi ro | Cách khắc phục |
|:-:|---|---|---|
| 🔴 Cao | **Không xác thực, ai mở app cũng có thể train lại model** (trang Dự báo Tương lai) | Nếu deploy công khai, người lạ có thể bấm liên tục: tốn CPU/RAM (DoS), **ghi đè** `model/cnn_lstm_live_multi.keras`; nhiều người chạy cùng lúc sẽ ghi file chồng lên nhau | Tách việc train thành job offline/cron. App chỉ đọc model. Nếu cần nút train: thêm đăng nhập (`streamlit-authenticator` hoặc reverse proxy có auth), khoá file, giới hạn 1 job |
| 🔴 Cao | **Load model bằng `joblib`/pickle** (`ensemble_models.pkl`, `scaler_*.pkl`, `*_cols*.pkl`, `test_predictions.pkl`) | Pickle có thể **chạy mã tuỳ ý** khi load. Ai thay được file `.pkl` (repo fork, PR, thư mục dùng chung) sẽ chiếm được máy chạy app | Chỉ dùng model từ nguồn tin cậy. Kiểm tra SHA-256 trước khi load. Chuyển scaler/cột sang JSON, LightGBM sang `booster.save_model()` (định dạng text) |
| 🟠 Trung bình | **Cảnh báo thời tiết sai do lỗi đơn vị** (nhược điểm #1) | Hiển thị "bão" gần như mọi ngày; người dùng có thể mất niềm tin hoặc bỏ qua cảnh báo thật | Thêm `&wind_speed_unit=ms` vào mọi URL Open-Meteo (hoặc chia 3,6), tạo lại dữ liệu, train lại; kiểm thử ngưỡng cảnh báo |
| 🟠 Trung bình | **Dùng như dự báo chính thức** | Dự báo đệ quy 30–90 ngày có sai số lớn (mục 5.2); nếu dùng để ra quyết định về mưa lũ có thể gây hại | Ghi rõ trên app: *"Sản phẩm nghiên cứu, không thay thế bản tin của Trung tâm Dự báo KTTV Quốc gia"*. Giới hạn tầm dự báo mặc định ≤ 7 ngày |
| 🟠 Trung bình | **Không giới hạn số lần gọi Open-Meteo** | Mỗi lần train gọi Archive API nhiều đợt; dễ chạm giới hạn 429 hoặc vi phạm điều khoản dùng miễn phí khi deploy cho nhiều người | Cache kết quả (`st.cache_data` theo ngày, hoặc file parquet), giới hạn tần suất; dùng gói API thương mại nếu phục vụ công cộng |
| 🟡 Thấp | **`unsafe_allow_html=True`** ở nhiều chỗ | Hiện chỉ chèn dữ liệu số từ model/API nên rủi ro thấp; sau này nếu chèn chuỗi do người dùng nhập thì có thể bị XSS | Escape chuỗi bằng `html.escape()` trước khi đưa vào HTML; hạn chế dùng HTML thô |
| 🟡 Thấp | **Ghi file không giới hạn** vào `outputs/` (mỗi lần dự báo tạo CSV/JSON/PNG mới) | Đầy ổ đĩa khi chạy lâu trên server | Giữ N file gần nhất, hoặc chỉ lưu khi người dùng bấm "Tải về" |
| 🟡 Thấp | **Thông báo lỗi lộ chi tiết** (`traceback` hiển thị trên app) | Lộ đường dẫn thư mục, cấu trúc code | Ghi log phía server, chỉ hiện thông báo ngắn cho người dùng |
| 🟡 Thấp | **Phụ thuộc chưa ghim phiên bản** | Thư viện mới có thể không tương thích hoặc có lỗi bảo mật | Ghim phiên bản (`pip freeze > requirements.lock`), bật Dependabot / `pip-audit` |

---

## 12. 🚀 Hướng phát triển

**Ngắn hạn (sửa lỗi):**
1. Thống nhất đơn vị m/s: thêm `wind_speed_unit=ms` cho mọi request, sửa `UNIT_MAP` và ngưỡng cảnh báo; kiểm tra lại `uv_index` của phần live. Sau đó train lại model live.
2. Ghim phiên bản thư viện, thêm `lightgbm` vào `requirements.txt`, gom các hàm lặp vào một module `common.py`, chuyển test vào `tests/` và chạy bằng `pytest` + GitHub Actions.
3. Tính baseline Climatology **chỉ trên tập train**; nội suy NaN sau khi chia tập.
4. Gán ngày dự báo theo **ngày cuối của dữ liệu seed + 1**, và báo cho người dùng biết khoảng trống dữ liệu.

**Trung hạn (cải thiện mô hình):**
5. Thay dự báo đệ quy bằng **dự báo trực tiếp nhiều tầm** (một đầu ra cho mỗi t+1, t+3, t+7, t+14 — các target đã có sẵn trong CSV) hoặc seq2seq encoder–decoder.
6. Dùng **dự báo số trị (NWP)** từ Open-Meteo Forecast làm đầu vào tương lai, thay cho việc giữ nguyên giá trị (post-processing / bias-correction thay vì dự báo từ đầu).
7. Dùng **một nguồn dữ liệu thống nhất** cho cả train và live (toàn bộ Open-Meteo Historical hoặc toàn bộ ERA5), kết hợp dữ liệu trạm quan trắc Huế nếu có.
8. Mã hoá hướng gió bằng sin/cos; với mưa: loss Tweedie/quantile, mô hình hai bước (có mưa? → lượng mưa), đánh giá bằng CSI/POD/FAR cho các ngưỡng 50/100 mm.
9. Thử Temporal Fusion Transformer, N-BEATS, PatchTST; dùng đúng `feature_pipeline` + chọn đặc trưng; tối ưu siêu tham số (Optuna) với walk-forward CV.
10. Đánh giá riêng **mùa mưa lũ Huế (tháng 9–12)** và các trận lũ lịch sử.

**Dài hạn (triển khai):**
11. Tách backend **FastAPI** (chỉ suy luận) + job train định kỳ; cache; đăng nhập; Docker.
12. Theo dõi chất lượng dự báo hằng ngày (so với dữ liệu thật khi có), cảnh báo khi model xuống cấp; mở rộng cho các tỉnh miền Trung.

---

## 13. Nguồn dữ liệu & giấy phép

- **ERA5 hourly** — Copernicus Climate Change Service (C3S), tải qua [Oikolab](https://oikolab.com). Hersbach, H. et al. (2020), *The ERA5 global reanalysis*, QJRMS. Sử dụng theo giấy phép Copernicus (ghi nguồn khi sử dụng).
- **Open-Meteo** Historical Weather & Forecast API — [open-meteo.com](https://open-meteo.com), dữ liệu theo giấy phép **CC BY 4.0**.
- Logo HUTECH thuộc Trường Đại học Công nghệ TP.HCM, chỉ dùng để nhận diện đề tài.
- Mã nguồn phục vụ mục đích học tập và nghiên cứu. **Kết quả dự báo không thay thế bản tin chính thức** của cơ quan Khí tượng Thuỷ văn.

---

## 14. 👥 Sinh viên thực hiện

Đề tài **Nghiên cứu khoa học sinh viên — Trường Đại học Công nghệ TP.HCM (HUTECH), 2026**.

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |
