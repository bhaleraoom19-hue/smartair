# 🌬 SmartAir — Atmospheric Intelligence Platform

Aura Edition · Flask + ML Backend · ESP32 Hardware

---

## 🚀 Quick Start (One Command)

```bash
pip install -r requirements.txt
python run.py
```

That's it. Opens at **http://localhost:5000** automatically.

---

## 📁 Project Structure

```
smartair/
├── run.py               ← MAIN ENTRY POINT (run this)
├── app.py               ← Flask server + API routes
├── train_model.py       ← ML training (auto-called by run.py)
├── requirements.txt
├── esp32_firmware.ino   ← Flash to your ESP32
├── templates/
│   ├── base.html        ← Shared layout + neumorphic CSS
│   ├── login.html       ← Auth screens
│   ├── register.html
│   ├── dashboard.html   ← Live sensor data + AQI ring
│   ├── predict.html     ← 30-min AI prediction + trend chart
│   └── advice.html      ← Personalized health recommendations
├── models/
│   ├── aqi_model.pkl    ← Auto-generated / overwritten
│   └── model_meta.json  ← Training metadata
└── data/
    ├── realtime_log.csv ← Live data log (grows over time)
    ├── synthetic_dataset.csv
    └── users.json
```

---

## 📸 Hardware & System Flow

![Hardware Prototype](docs/hardware_prototype.png)

![System Flowchart](docs/system_flowchart.png)

---

## 🤖 ML Model — Smart Training Logic

| Run | Training Data | Behavior |
|-----|--------------|----------|
| 1st | Synthetic (5000 rows) | Generates dataset, trains model |
| 2nd+ | `data/realtime_log.csv` | Uses real sensor data, **overwrites pkl** |

The model ensemble includes:
- **Gradient Boosting Regressor** (45% weight)
- **Random Forest** (40% weight)
- **Ridge Polynomial Regression** (15% weight)

Features: MQ2, MQ135, Temperature, Humidity, rolling averages, AQI lags, time encoding.

**Latest Verified Metrics** (`models/model_meta.json`):
- **MAE:** `1.10`
- **R² Score:** `0.999`
- **Training Rows:** `106` real sensor readings

---

## 📡 ESP32 Hardware Setup

### Wiring
| Component | ESP32 Pin |
|-----------|----------|
| MQ-2 (AOUT) | GPIO 34 |
| MQ-135 (AOUT) | GPIO 35 |
| DHT22 (DATA) | GPIO 4 |

### Flash Firmware
1. Open `esp32_firmware.ino` in Arduino IDE
2. Install: `DHT sensor library` (Adafruit) + `WebServer.h`
3. Select board: `ESP32 Dev Module`
4. Flash, then connect your PC to WiFi `SmartAir_Device` (pass: `smartair123`)
5. The app auto-detects ESP at `http://192.168.4.1/data`

### No ESP? No problem
The app runs in **Demo Mode** automatically with realistic simulated data.

---

## 🌐 API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/data` | Live sensor snapshot |
| `GET /api/predict` | ML prediction + trend |
| `GET /api/recommendations` | Personalized advice |
| `GET /api/model_meta` | Model performance stats |

---

## 📱 Screens

| Screen | URL | Description |
|--------|-----|-------------|
| Login | `/login` | Auth with session |
| Register | `/register` | Create account |
| Dashboard | `/dashboard` | Live AQI ring + sensors |
| Predict | `/predict` | 30-min AI forecast + chart |
| Advice | `/advice` | Personalized health cards |

---

## ⚙️ Configuration

Edit `app.py` top section:
```python
ESP_URL   = "http://192.168.4.1"   # your ESP32 IP
POLL_SECS = 4                       # polling interval
```

---

## 🔄 Data Retraining

Each time you run `python run.py`, if `data/realtime_log.csv` has data:
- Model retrains on **real sensor readings**
- `models/aqi_model.pkl` is **overwritten**
- Performance metrics logged to `models/model_meta.json`

Grow the dataset over days/weeks for increasingly accurate predictions.
