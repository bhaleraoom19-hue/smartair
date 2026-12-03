/*
  SmartAir ESP32 Firmware
  =======================
  Hosts a WiFi AP at 192.168.4.1
  Serves sensor data at GET /data as JSON

  Hardware:
    MQ-2   → GPIO34 (ADC1_6)
    MQ-135 → GPIO35 (ADC1_7)
    DHT22  → GPIO4
    LED    → GPIO2 (built-in)

  Install DHT sensor library:
    Library Manager → "DHT sensor library" by Adafruit
*/

#include <WiFi.h>
#include <WebServer.h>
#include <DHT.h>

// ── WiFi AP Config ──────────────────────────────────────────────────
const char* AP_SSID = "SmartAir_Device";
const char* AP_PASS = "smartair123";

// ── Pin Config ──────────────────────────────────────────────────────
#define MQ2_PIN    34
#define MQ135_PIN  35
#define DHT_PIN    4
#define DHT_TYPE   DHT22
#define LED_PIN    2

DHT dht(DHT_PIN, DHT_TYPE);
WebServer server(80);

void handleData() {
  int mq2   = analogRead(MQ2_PIN);
  int mq135 = analogRead(MQ135_PIN);
  float temp = dht.readTemperature();
  float hum  = dht.readHumidity();

  // Fallback if DHT read fails
  if (isnan(temp)) temp = 25.0;
  if (isnan(hum))  hum  = 55.0;

  String json = "{";
  json += "\"mq2\":"         + String(mq2)          + ",";
  json += "\"mq135\":"       + String(mq135)         + ",";
  json += "\"temperature\":" + String(temp, 1)       + ",";
  json += "\"humidity\":"    + String(hum,  1);
  json += "}";

  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", json);
  digitalWrite(LED_PIN, !digitalRead(LED_PIN)); // blink on each request
}

void handleRoot() {
  server.send(200, "text/plain", "SmartAir ESP32 Device OK. Hit /data for JSON.");
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  dht.begin();

  // Start WiFi Access Point
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.println("AP IP: " + WiFi.softAPIP().toString());

  server.on("/",     handleRoot);
  server.on("/data", handleData);
  server.begin();
  Serial.println("HTTP server started");
}

void loop() {
  server.handleClient();
  delay(10);
}
