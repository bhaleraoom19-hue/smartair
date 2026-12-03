"""
SmartAir Flask Server — ESP32-S3 WiFi Edition
==============================================
• Connects to ESP32-S3 AP  (SSID: SmartAir_ESP32, IP: 192.168.4.1)
  OR acts as a client when ESP32 joins your home router (set ESP_MODE=client)
• Polls  GET /data      → latest sensor snapshot
• Polls  GET /history   → last 200 readings (ring-buffer)
• Polls  GET /status    → uptime, heap, record count
• Pushes POST /push     → ESP32 can also push readings to Flask (optional)
• REST API for the dashboard frontend
• Logs every reading to CSV, retrains ML model on startup
• Demo-mode simulation when ESP32 is unreachable
"""

import os, json, csv, threading, time, hashlib, logging
from datetime import datetime
from flask import Flask, render_template, jsonify, request, session, redirect, url_for

import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from train_model import load_and_predict, calc_aqi, aqi_label, run as train_run

import urllib.request as urlreq
import urllib.error

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
# Change ESP_IP to 192.168.4.1 when connecting your laptop to SmartAir_ESP32 AP.
# Change to the DHCP IP your router gives the ESP32 when using client mode.
ESP_IP        = os.environ.get("ESP_IP",   "192.168.4.1")
ESP_PORT      = int(os.environ.get("ESP_PORT",  "80"))
ESP_URL       = f"http://{ESP_IP}:{ESP_PORT}"

POLL_SECS     = 4          # match ESP32 POLL_INTERVAL / 1000
CONN_TIMEOUT  = 3          # HTTP timeout seconds
MAX_RETRIES   = 2          # retries before switching to demo tick
PUSH_SECRET   = os.environ.get("PUSH_SECRET", "")   # optional shared secret for /push

DATA_PATH     = os.path.join(BASE_DIR, "data", "realtime_log.csv")
USER_FILE     = os.path.join(BASE_DIR, "data", "users.json")
SECRET_KEY    = os.environ.get("FLASK_SECRET", "smartair_secret_2025")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("smartair")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = SECRET_KEY

os.makedirs(os.path.join(BASE_DIR, "data"),   exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA STORE  (thread-safe, ring-buffer for history)
# ═══════════════════════════════════════════════════════════════════════════════
class DataStore:
    _HISTORY_CAP = 500   # keep last 500 AQI values in RAM

    def __init__(self):
        self.mq2         = 0
        self.mq135       = 0
        self.temperature = 0.0
        self.humidity    = 0.0
        self.pressure    = 0.0
        self.aqi         = 0.0
        self.aqi_history = []
        self.connected   = False
        self.last_ts     = None
        self.esp_uptime  = 0
        self._lock       = threading.Lock()
        self._demo_t     = 0

    def update(self, raw: dict):
        with self._lock:
            self.mq2         = int(raw.get("mq2",         0))
            self.mq135       = int(raw.get("mq135",       0))
            self.temperature = float(raw.get("temperature", 0.0))
            self.humidity    = float(raw.get("humidity",    0.0))
            self.pressure    = float(raw.get("pressure",    0.0))
            self.esp_uptime  = int(raw.get("timestamp",    0))   # ESP millis/1000
            self.aqi         = calc_aqi(self.mq2, self.mq135)
            self.aqi_history.append(self.aqi)
            if len(self.aqi_history) > self._HISTORY_CAP:
                self.aqi_history.pop(0)
            self.connected = True
            self.last_ts   = datetime.now().isoformat()
            self._log()

    def demo_tick(self):
        """Simulate realistic data when ESP32 is offline."""
        import math, random
        self._demo_t += 1
        t = self._demo_t
        mq2   = int(800  + 400 * math.sin(t * 0.05) + random.gauss(0, 30))
        mq135 = int(1200 + 500 * math.sin(t * 0.04 + 1) + random.gauss(0, 50))
        temp  = round(24 + 4 * math.sin(t * 0.02) + random.gauss(0, 0.3), 1)
        hum   = round(60 + 15 * math.sin(t * 0.03 + 2) + random.gauss(0, 2), 1)
        pres  = round(1013 + 2 * math.sin(t * 0.01) + random.gauss(0, 0.5), 1)
        self.update({
            "mq2":         max(0, min(4095, mq2)),
            "mq135":       max(0, min(4095, mq135)),
            "temperature": max(-10, min(50, temp)),
            "humidity":    max(0, min(100, hum)),
            "pressure":    pres,
        })

    def _log(self):
        is_new = not os.path.exists(DATA_PATH)
        with open(DATA_PATH, "a", newline="") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["timestamp","mq2","mq135","temperature",
                             "humidity","pressure","aqi"])
            w.writerow([self.last_ts, self.mq2, self.mq135,
                        self.temperature, self.humidity,
                        self.pressure, round(self.aqi, 1)])

    def snapshot(self) -> dict:
        with self._lock:
            lbl = aqi_label(self.aqi)
            return {
                "mq2":         self.mq2,
                "mq135":       self.mq135,
                "temperature": round(self.temperature, 1),
                "humidity":    round(self.humidity, 1),
                "pressure":    round(self.pressure, 1),
                "aqi":         round(self.aqi, 1),
                "aqi_label":   lbl,
                "connected":   self.connected,
                "last_ts":     self.last_ts,
                "esp_uptime":  self.esp_uptime,
                "history":     self.aqi_history[-60:],
            }


ds = DataStore()


# ═══════════════════════════════════════════════════════════════════════════════
#  ESP32 POLLER — background thread
# ═══════════════════════════════════════════════════════════════════════════════
def _fetch_esp(path: str, timeout: int = CONN_TIMEOUT):
    """GET ESP32 endpoint, return parsed JSON dict or None."""
    url = f"{ESP_URL}{path}"
    for attempt in range(MAX_RETRIES):
        try:
            req = urlreq.Request(url)
            req.add_header("Accept", "application/json")
            with urlreq.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
                return json.loads(raw)
        except (urllib.error.URLError, OSError) as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(0.3)
            else:
                log.debug("ESP32 unreachable (%s): %s", url, e)
        except (json.JSONDecodeError, ValueError) as e:
            log.warning("ESP32 bad JSON from %s: %s", url, e)
            break
    return None


def esp_poll():
    """Continuously poll ESP32 /data endpoint every POLL_SECS seconds."""
    log.info("Poller started — ESP32 target: %s  interval: %ss", ESP_URL, POLL_SECS)
    while True:
        data = _fetch_esp("/data")
        if data and isinstance(data, dict) and "mq2" in data:
            ds.update(data)
            log.debug("ESP32 OK  MQ2=%d MQ135=%d T=%.1f H=%.1f P=%.1f",
                      data.get("mq2",0), data.get("mq135",0),
                      data.get("temperature",0), data.get("humidity",0),
                      data.get("pressure",0))
        else:
            ds.connected = False
            ds.demo_tick()
        time.sleep(POLL_SECS)


threading.Thread(target=esp_poll, daemon=True, name="esp-poller").start()


# ═══════════════════════════════════════════════════════════════════════════════
#  USER STORE
# ═══════════════════════════════════════════════════════════════════════════════
class UserStore:
    def __init__(self):
        self._data = self._load()
        self._lock = threading.Lock()

    def _load(self):
        try:
            with open(USER_FILE) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save(self):
        with open(USER_FILE, "w") as f:
            json.dump(self._data, f, indent=2)

    @staticmethod
    def _hash(pw: str) -> str:
        return hashlib.sha256(pw.encode()).hexdigest()

    def register(self, email, pw, name):
        with self._lock:
            if email in self._data:
                return False, "Account already exists."
            self._data[email] = {
                "name": name, "email": email,
                "pw": self._hash(pw),
                "created": datetime.now().isoformat()
            }
            self._save()
            return True, "Account created!"

    def login(self, email, pw):
        with self._lock:
            u = self._data.get(email)
            if not u or u["pw"] != self._hash(pw):
                return False, None
            return True, {k: v for k, v in u.items() if k != "pw"}


users = UserStore()


# ═══════════════════════════════════════════════════════════════════════════════
#  RECOMMENDATION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def get_recommendations(aqi: float, temp: float, hum: float) -> list:
    recs = []

    if aqi < 51:
        recs.append({"category":"OUTDOOR","icon":"🏃","title":"Great for outdoor activity",
                     "body":f"AQI is {aqi:.0f} (Excellent). Head outside and breathe deep.",
                     "color":"#10b981","bg":"#d1fae5"})
        recs.append({"category":"HEALTH","icon":"🛡","title":"Air quality is Good",
                     "body":"No mask needed. Enjoy outdoor activities freely.",
                     "color":"#10b981","bg":"#d1fae5"})
    elif aqi < 101:
        recs.append({"category":"HEALTH","icon":"😷","title":"Moderate air quality",
                     "body":"Sensitive individuals should limit prolonged outdoor exertion.",
                     "color":"#f59e0b","bg":"#fef3c7"})
    elif aqi < 151:
        recs.append({"category":"HEALTH","icon":"😷","title":"Unhealthy for Sensitive Groups",
                     "body":"Reduce outdoor time. Consider N95 for extended outdoor stays.",
                     "color":"#f97316","bg":"#ffedd5"})
    elif aqi < 201:
        recs.append({"category":"HEALTH","icon":"⚠️","title":"Unhealthy – Stay Alert",
                     "body":"Everyone may experience effects. Wear N95/KN95 outdoors. Keep windows closed.",
                     "color":"#ef4444","bg":"#fee2e2"})
    else:
        recs.append({"category":"HEALTH","icon":"🚨","title":"HAZARDOUS – Stay Indoors",
                     "body":"Emergency conditions. Sealed N95/P100 respirator required. Seal doors and windows.",
                     "color":"#7f1d1d","bg":"#fecaca"})

    if temp > 30:
        recs.append({"category":"TEMPERATURE","icon":"🌡","title":"High Temperature Alert",
                     "body":f"It's {temp}°C. Avoid outdoor exertion 11AM–4PM. Drink 250ml water every 30 min.",
                     "color":"#f97316","bg":"#ffedd5"})
    elif temp < 10:
        recs.append({"category":"TEMPERATURE","icon":"🧥","title":"Cold Weather",
                     "body":"Temperature is low. Wear warm layered clothing outdoors.",
                     "color":"#3b82f6","bg":"#dbeafe"})

    if hum > 80:
        recs.append({"category":"HUMIDITY","icon":"💧","title":"Very High Humidity",
                     "body":f"Humidity at {hum:.0f}%. Use a dehumidifier and ensure adequate ventilation.",
                     "color":"#6366f1","bg":"#e0e7ff"})
    elif hum < 30:
        recs.append({"category":"HUMIDITY","icon":"💨","title":"Low Humidity",
                     "body":"Air is dry. Use a humidifier and stay well hydrated.",
                     "color":"#8b5cf6","bg":"#ede9fe"})

    if aqi > 100 and temp > 30:
        recs.append({"category":"ALERT","icon":"⚠️","title":"Combined Health Risk",
                     "body":"High AQI + high temperature significantly increases cardiovascular strain.",
                     "color":"#dc2626","bg":"#fee2e2"})

    recs.append({"category":"ENVIRONMENT","icon":"🌿","title":"Add a Snake Plant",
                 "body":"Boost indoor O2 naturally. Snake plants efficiently filter indoor toxins.",
                 "color":"#059669","bg":"#d1fae5"})
    return recs


# ═══════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES — Pages
# ═══════════════════════════════════════════════════════════════════════════════
def _logged_in():
    return "user" in session

@app.route("/")
def index():
    return redirect(url_for("login") if not _logged_in() else url_for("dashboard"))

@app.route("/login", methods=["GET","POST"])
def login():
    error = ""
    if request.method == "POST":
        email = request.form.get("email","").strip()
        pw    = request.form.get("password","")
        ok, user = users.login(email, pw)
        if ok:
            session["user"] = user
            return redirect(url_for("dashboard"))
        error = "Invalid email or password."
    return render_template("login.html", error=error)

@app.route("/register", methods=["GET","POST"])
def register():
    error = ""
    if request.method == "POST":
        name  = request.form.get("name","").strip()
        email = request.form.get("email","").strip()
        pw    = request.form.get("password","")
        pw2   = request.form.get("password2","")
        if not name or not email or not pw:
            error = "Please fill all fields."
        elif pw != pw2:
            error = "Passwords do not match."
        else:
            ok, msg = users.register(email, pw, name)
            if ok:
                return redirect(url_for("login"))
            error = msg
    return render_template("register.html", error=error)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

@app.route("/dashboard")
def dashboard():
    if not _logged_in(): return redirect(url_for("login"))
    return render_template("dashboard.html",
                           user=session["user"],
                           session_user=session["user"],
                           active="dashboard",
                           esp_url=ESP_URL)

@app.route("/predict")
def predict():
    if not _logged_in(): return redirect(url_for("login"))
    return render_template("predict.html",
                           user=session["user"],
                           session_user=session["user"],
                           active="predict")

@app.route("/advice")
def advice():
    if not _logged_in(): return redirect(url_for("login"))
    return render_template("advice.html",
                           user=session["user"],
                           session_user=session["user"],
                           active="advice")


# ═══════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES — REST API
# ═══════════════════════════════════════════════════════════════════════════════
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,X-Push-Secret"
    return response


@app.route("/api/data")
def api_data():
    """Latest sensor snapshot — polled by dashboard every 4 s."""
    return jsonify(ds.snapshot())


@app.route("/api/predict")
def api_predict():
    """30-minute AQI prediction from ML ensemble."""
    snap = ds.snapshot()
    pred = load_and_predict(ds.mq2, ds.mq135,
                            ds.temperature, ds.humidity,
                            ds.aqi_history)
    lbl  = aqi_label(pred)
    h    = ds.aqi_history[-20:]
    trend = "stable"
    if len(h) >= 3:
        d = h[-1] - h[-3]
        trend = "worsening" if d > 5 else ("improving" if d < -5 else "stable")
    return jsonify({
        "predicted_aqi": pred,
        "label":         lbl,
        "trend":         trend,
        "history":       h,
        "current_aqi":   snap["aqi"],
    })


@app.route("/api/recommendations")
def api_recs():
    snap = ds.snapshot()
    return jsonify(get_recommendations(snap["aqi"],
                                       snap["temperature"],
                                       snap["humidity"]))


@app.route("/api/model_meta")
def api_model_meta():
    try:
        with open(os.path.join(BASE_DIR, "models", "model_meta.json")) as f:
            return jsonify(json.load(f))
    except Exception:
        return jsonify({"status": "not trained"})


@app.route("/api/esp_status")
def api_esp_status():
    """Proxy the ESP32 /status endpoint so the UI can show heap & uptime."""
    data = _fetch_esp("/status", timeout=2)
    if data:
        return jsonify({"ok": True, **data})
    return jsonify({"ok": False, "error": "ESP32 unreachable"}), 200


@app.route("/api/esp_history")
def api_esp_history():
    """Proxy the ESP32 /history endpoint (last 200 raw readings)."""
    data = _fetch_esp("/history", timeout=5)
    if data:
        return jsonify({"ok": True, **data})
    return jsonify({"ok": False, "records": []}), 200


@app.route("/push", methods=["POST", "OPTIONS"])
def push():
    """
    ESP32-S3 can POST sensor JSON here (push mode) as an alternative to polling.
    Optional shared-secret header: X-Push-Secret
    Body (JSON): {"mq2":…,"mq135":…,"temperature":…,"humidity":…,"pressure":…,"timestamp":…}
    """
    if request.method == "OPTIONS":          # pre-flight
        return "", 204
    if PUSH_SECRET:
        if request.headers.get("X-Push-Secret","") != PUSH_SECRET:
            return jsonify({"error": "unauthorized"}), 401
    raw = request.get_json(silent=True) or {}
    if "mq2" not in raw:
        return jsonify({"error": "missing field: mq2"}), 400
    ds.update(raw)
    log.info("Push received  MQ2=%s MQ135=%s T=%s H=%s P=%s",
             raw.get("mq2"), raw.get("mq135"),
             raw.get("temperature"), raw.get("humidity"), raw.get("pressure"))
    return jsonify({"ok": True, "aqi": round(ds.aqi, 1)})


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*62)
    print("  🌬  SmartAir — ESP32-S3 WiFi Edition")
    print("="*62)
    print(f"\n  ESP32 target   : {ESP_URL}")
    print(f"  Poll interval  : {POLL_SECS}s")
    print(f"  Push endpoint  : POST http://0.0.0.0:5000/push")
    print(f"  Push secret    : {'SET' if PUSH_SECRET else 'disabled'}")
    print("\n🤖 Running ML model training...")
    train_run()
    print("\n🚀 Flask server starting on http://0.0.0.0:5000")
    print("\n  ── WiFi Setup ─────────────────────────────────────────")
    print("  1. Connect your PC/phone to SSID: SmartAir_Device")
    print("     Password : smartair123")
    print("  2. Open    : http://localhost:5000")
    print("  OR set env ESP_IP=<router-dhcp-ip> for station mode")
    print("="*62 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
