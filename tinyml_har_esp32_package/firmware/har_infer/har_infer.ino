/*
  har_infer.ino  -  on-device TinyML Human Activity Recognition (ESP32-S3 + MPU6050 + INA219 + OLED)

  What it does
    * MPU6050 runs at 50 Hz into its own FIFO (no dropped samples even while the OLED is redrawn)
    * har_dsp.h cleans the signal exactly like hardware/prep.py (tested against it on a laptop)
    * every 64 samples (1.28 s) the last 128 samples go through the INT8 CNN (TensorFlow Lite Micro)
    * result shown on the OLED, printed on Serial, power measured by the INA219
    * BOOT button: short press = switch page, hold 2 s = energy benchmark (idle vs inference)
    * Serial commands (115200 baud):  S = start/stop raw CSV stream (for recording with serial_log.py)
                                      B = energy benchmark      I = info      G = re-calibrate gyro

    NEW - untethered take recorder (saves to flash, laptop not needed while moving)
      A<label>,<seconds>,<countdown>   arm a take. label: 0 WALKING 1 UPSTAIRS 2 DOWNSTAIRS
                                       3 SITTING 4 STANDING 5 LAYING.  seconds 10..90 (default 60),
                                       countdown 3..60 s (default 10).  Example:  A1,50,20
                                       -> OLED counts down, UNPLUG USB, do the activity, OLED says SAVED
      Q<labelA>,<secA>,<labelB>,<secB>,<gap>,<countdown>   two takes back to back (stairs down then up):
                                       Q2,120,1,120,5,25 = DOWNSTAIRS up to 120 s, 5 s gap, UPSTAIRS up to 120 s,
                                       25 s countdown. Press BOOT during a take to end it early (>= 10 s).
      L   list saved takes          D<name>  dump one take (used by fetch_takes.py)
      X   delete all takes
    Each take = raw MPU samples (int16) + the board's own live predictions, saved in LittleFS.

  Libraries (Arduino Library Manager):  Adafruit SSD1306, Adafruit GFX, Chirale_TensorFlowLite
  Board: ESP32S3 Dev Module, partition scheme "Default 4MB with spiffs" (LittleFS uses that partition)
  One .ino per folder, keep all files of this folder together.
  Wiring (soldered board): I2C SDA = GPIO11, SCL = GPIO12;  MPU6050 0x68, INA219 0x40, OLED 0x3C
*/
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <LittleFS.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "har_dsp.h"          // also pulls in model_config.h and har_dsp_config.h

// ---------------- pins / addresses ----------------
#define PIN_SDA 11
#define PIN_SCL 12
#define PIN_BTN 0             // BOOT button on the ESP32-S3 dev board
#define MPU_ADDR 0x68
#define INA_ADDR 0x40
#define OLED_ADDR 0x3C
#define INA_SHUNT_OHM 0.1f    // the "R100" on the INA219 module

static const float DEG2RAD_F = 0.017453292519943295f;
static const float ACC_LSB_PER_G = 8192.0f;     // +-4 g
static const float GYR_LSB_PER_DPS = 65.5f;     // +-500 dps

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false, inaOk = false;

// ---------------- TFLite Micro ----------------
alignas(16) static uint8_t g_arena[40 * 1024];
static tflite::MicroMutableOpResolver<7> g_resolver;
static tflite::MicroInterpreter *g_interp = nullptr;
static TfLiteTensor *g_inTensor = nullptr, *g_outTensor = nullptr;
static SemaphoreHandle_t g_semGo, g_mtxInterp;
static int8_t g_win[HAR_WIN * HAR_CH];           // window handed to the inference task
static volatile bool g_busy = false, g_done = false;
static float g_probs[HAR_CLASSES];
static volatile int g_pred = -1;
static volatile uint32_t g_inferUs = 0;
static size_t g_arenaUsed = 0;

// ---------------- state ----------------
static HarDsp dsp;
static double gyroBias[3] = { 0, 0, 0 };
static bool streaming = false, benchRunning = false;
static uint32_t sampleIdx = 0, dropped = 0, nInfer = 0;
static int page = 0;
static int votes[3] = { -1, -1, -1 };
static int stableLabel = -1;
static float lastConf = 0;
static float inaV = 0, inaMA = 0, avgMA = 0;
static double mAhTotal = 0;
static uint32_t lastInaMs = 0, lastOledMs = 0;
static float benchIdleMA = 0, benchActMA = 0, benchInfMs = 0, benchUJ = 0;
static bool benchDone = false;
static const char *SHORT[HAR_CLASSES] = { "WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING" };

// ---------------- take recorder state ----------------
struct __attribute__((packed)) TakeHdr {          // 28 bytes, same layout as fetch_takes.py
  char magic[4];                                  // "HAR1"
  uint8_t label;                                  // index into SHORT[]
  uint8_t pad[3];
  uint32_t nRows;                                 // raw samples that follow (12 bytes each)
  float gyroBias[3];                              // rad/s, subtracted by the board before inference
  uint16_t nPred;                                 // live predictions that follow after the samples (2 bytes each)
  uint8_t pad2[2];
};
enum RecState { REC_IDLE, REC_COUNTDOWN, REC_RUN };
static RecState recState = REC_IDLE;
static bool fsOk = false;
static int16_t g_raw[6];                          // last raw MPU sample (ax ay az gx gy gz)
static int recLabel = 0;
static uint32_t recStartMs = 0, recRows = 0, recTarget = 0;
static uint8_t *recBuf = nullptr;
static uint8_t recPred[120][2];                   // {predicted class, confidence %}
static uint16_t recNPred = 0;
static uint32_t recMsgUntil = 0;
static char recMsg1[28] = "", recMsg2[28] = "";
static int pendLabel = -1, pendSec = 0, pendGap = 5;   // second take of a Q chain

// ---------------- I2C helpers ----------------
static bool i2cWrite(uint8_t a, uint8_t reg, uint8_t v) {
  Wire.beginTransmission(a); Wire.write(reg); Wire.write(v);
  return Wire.endTransmission() == 0;
}
static bool i2cRead(uint8_t a, uint8_t reg, uint8_t *buf, size_t n) {
  Wire.beginTransmission(a); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)a, (int)n, (int)true) != (int)n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}
static bool i2cPing(uint8_t a) { Wire.beginTransmission(a); return Wire.endTransmission() == 0; }

// ---------------- MPU6050 (FIFO mode, 50 Hz) ----------------
static bool mpuBegin() {
  if (!i2cPing(MPU_ADDR)) return false;
  i2cWrite(MPU_ADDR, 0x6B, 0x80); delay(100);   // reset
  i2cWrite(MPU_ADDR, 0x6B, 0x01); delay(10);    // wake, PLL clock
  i2cWrite(MPU_ADDR, 0x1A, 0x04);               // DLPF ~21 Hz, gyro output 1 kHz
  i2cWrite(MPU_ADDR, 0x19, 19);                 // 1 kHz / (1+19) = 50 Hz
  i2cWrite(MPU_ADDR, 0x1B, 0x08);               // gyro +-500 dps
  i2cWrite(MPU_ADDR, 0x1C, 0x08);               // accel +-4 g
  i2cWrite(MPU_ADDR, 0x6A, 0x04);               // reset FIFO
  i2cWrite(MPU_ADDR, 0x23, 0x78);               // FIFO: accel + gyro x,y,z (12 bytes / sample)
  i2cWrite(MPU_ADDR, 0x6A, 0x40);               // FIFO on
  return true;
}
static void mpuFlush() { i2cWrite(MPU_ADDR, 0x6A, 0x44); }   // reset FIFO, keep it enabled
static int mpuFifoSamples() {
  uint8_t b[2];
  if (!i2cRead(MPU_ADDR, 0x72, b, 2)) return 0;
  int bytes = (b[0] << 8) | b[1];
  if (bytes >= 1000) { mpuFlush(); dropped++; return 0; }    // overflow: restart cleanly
  return bytes / 12;
}
static bool mpuReadSample(double acc[3], double gyr[3]) {   // one FIFO sample, raw sensor axes
  uint8_t r[12];
  if (!i2cRead(MPU_ADDR, 0x74, r, 12)) return false;
  int16_t v[6];
  for (int i = 0; i < 6; i++) { v[i] = (int16_t)((r[2 * i] << 8) | r[2 * i + 1]); g_raw[i] = v[i]; }
  for (int i = 0; i < 3; i++) {
    acc[i] = v[i] / ACC_LSB_PER_G;
    gyr[i] = (v[3 + i] / GYR_LSB_PER_DPS) * DEG2RAD_F - gyroBias[i];
  }
  return true;
}
static void gyroCalibrate() {                                // keep the board still for ~2 s
  for (int i = 0; i < 3; i++) gyroBias[i] = 0;
  mpuFlush(); delay(50);
  double s[3] = { 0, 0, 0 }, a[3], g[3]; int n = 0; uint32_t t0 = millis();
  while (n < 100 && millis() - t0 < 4000) {
    int k = mpuFifoSamples();
    while (k-- > 0 && n < 100) if (mpuReadSample(a, g)) { for (int i = 0; i < 3; i++) s[i] += g[i]; n++; }
    delay(5);
  }
  if (n > 0) for (int i = 0; i < 3; i++) gyroBias[i] = s[i] / n;
  mpuFlush();
}

// ---------------- INA219 ----------------
static uint16_t inaRead16(uint8_t reg) {
  uint8_t b[2] = { 0, 0 };
  i2cRead(INA_ADDR, reg, b, 2);
  return (uint16_t)((b[0] << 8) | b[1]);
}
static bool inaBegin() {
  if (!i2cPing(INA_ADDR)) return false;
  // 32 V range, PGA /8 (+-320 mV), 12-bit with 16-sample averaging on bus and shunt, continuous
  Wire.beginTransmission(INA_ADDR); Wire.write(0x00); Wire.write(0x3E); Wire.write(0xEF);
  return Wire.endTransmission() == 0;
}
static void inaMeasure() {
  if (!inaOk) return;
  int16_t shunt = (int16_t)inaRead16(0x01);                  // 10 uV per LSB
  uint16_t bus = inaRead16(0x02);
  inaMA = shunt * 0.01f / INA_SHUNT_OHM;                     // mV / ohm = mA
  inaV = (bus >> 3) * 0.004f;
}

// ---------------- inference task (core 0, never touches I2C) ----------------
static void inferTask(void *) {
  for (;;) {
    xSemaphoreTake(g_semGo, portMAX_DELAY);
    xSemaphoreTake(g_mtxInterp, portMAX_DELAY);
    memcpy(g_inTensor->data.int8, g_win, sizeof(g_win));
    uint32_t t0 = micros();
    TfLiteStatus st = g_interp->Invoke();
    uint32_t dt = micros() - t0;
    if (st == kTfLiteOk) {
      int best = 0;
      for (int k = 0; k < HAR_CLASSES; k++) {
        g_probs[k] = ((int)g_outTensor->data.int8[k] - HAR_OUT_ZP) * HAR_OUT_SCALE;
        if (g_probs[k] > g_probs[best]) best = k;
      }
      g_inferUs = dt;
      g_pred = best;
    } else g_pred = -2;
    xSemaphoreGive(g_mtxInterp);
    g_done = true;
  }
}

static bool modelBegin() {
  const tflite::Model *m = tflite::GetModel(g_har_model);
  if (m->version() != TFLITE_SCHEMA_VERSION) return false;
  g_resolver.AddConv2D(); g_resolver.AddExpandDims(); g_resolver.AddFullyConnected();
  g_resolver.AddMaxPool2D(); g_resolver.AddMean(); g_resolver.AddReshape(); g_resolver.AddSoftmax();
  static tflite::MicroInterpreter interp(m, g_resolver, g_arena, sizeof(g_arena));
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) return false;
  g_inTensor = g_interp->input(0); g_outTensor = g_interp->output(0);
  g_arenaUsed = g_interp->arena_used_bytes();
  return g_inTensor->type == kTfLiteInt8 && g_inTensor->bytes == sizeof(g_win);
}

// ---------------- display ----------------
static void showMsg(const char *a, const char *b = "") {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE); oled.setTextSize(1);
  oled.setCursor(0, 8); oled.println(a); oled.setCursor(0, 24); oled.println(b); oled.display();
}
static void drawOled() {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE); oled.setTextSize(1);
  // ----- take recorder screens (take over the whole display) -----
  if (recState == REC_COUNTDOWN) {
    int left = ((int32_t)(recStartMs - millis()) + 999) / 1000;
    oled.setCursor(0, 0); oled.println("TAKE ARMED");
    oled.setTextSize(2); oled.setCursor(0, 14); oled.println(SHORT[recLabel]);
    oled.setTextSize(1);
    oled.setCursor(0, 38); oled.printf("starts in %d s", left);
    oled.setCursor(0, 50); oled.println("unplug USB, get ready");
    oled.display(); return;
  }
  if (recState == REC_RUN) {
    oled.setCursor(0, 0); oled.println("RECORDING");
    oled.setTextSize(2); oled.setCursor(0, 14); oled.println(SHORT[recLabel]);
    oled.setTextSize(1);
    oled.setCursor(0, 38); oled.printf("%lu / %lu s", (unsigned long)(recRows / 50), (unsigned long)(recTarget / 50));
    oled.drawRect(0, 50, 128, 10, SSD1306_WHITE);
    oled.fillRect(2, 52, (int)((124UL * recRows) / (recTarget ? recTarget : 1)), 6, SSD1306_WHITE);
    oled.display(); return;
  }
  if ((int32_t)(recMsgUntil - millis()) > 0) {
    oled.setCursor(0, 8); oled.println(recMsg1);
    oled.setCursor(0, 24); oled.println(recMsg2);
    oled.setCursor(0, 44); oled.println("plug USB, run fetch");
    oled.display(); return;
  }
  // ----- normal pages -----
  if (page == 0) {
    oled.setCursor(0, 0); oled.printf("TinyML HAR  %lus", millis() / 1000);
    if (!dsp.warmedUp() && nInfer == 0) {
      int pct = min(100, (int)(100UL * dsp.samplesOut() / (HAR_WARMUP + HAR_WIN)));
      oled.setCursor(0, 20); oled.println("Warming up...");
      oled.drawRect(0, 36, 128, 10, SSD1306_WHITE);
      oled.fillRect(2, 38, (124 * pct) / 100, 6, SSD1306_WHITE);
    } else {
      oled.setTextSize(2); oled.setCursor(0, 14);
      oled.println(stableLabel >= 0 ? SHORT[stableLabel] : "...");
      oled.setTextSize(1);
      oled.setCursor(0, 36); oled.printf("conf %3d%%  inf %lums", (int)(lastConf * 100), g_inferUs / 1000);
    }
    oled.setCursor(0, 48); oled.printf("%.1fV %4.0fmA", inaV, inaMA);
    oled.setCursor(0, 56); oled.printf("n=%lu drop=%lu", nInfer, dropped);
  } else {
    oled.setCursor(0, 0); oled.println("POWER (INA219)");
    oled.setCursor(0, 12); oled.printf("%.2f V  %.0f mA", inaV, inaMA);
    oled.setCursor(0, 22); oled.printf("%.0f mW  avg %.0f mA", inaV * inaMA, avgMA);
    oled.setCursor(0, 32); oled.printf("used %.2f mAh", mAhTotal);
    if (benchDone) {
      oled.setCursor(0, 44); oled.printf("idle %.0f act %.0f mA", benchIdleMA, benchActMA);
      oled.setCursor(0, 54); oled.printf("%.1fms  %.0f uJ/inf", benchInfMs, benchUJ);
    } else {
      oled.setCursor(0, 48); oled.println("hold BOOT 2s = bench");
    }
  }
  oled.display();
}

// ---------------- energy benchmark: idle vs. back-to-back inference ----------------
static void runBenchmark() {
  benchRunning = true;
  showMsg("Energy benchmark", "keep still ~6 s");
  Serial.println("BENCH,start");
  // 1) idle baseline (CPU waiting, no inference)
  double s = 0; int n = 0; uint32_t t0 = millis();
  while (millis() - t0 < 1500) { delay(20); inaMeasure(); s += inaMA; n++; }
  benchIdleMA = n ? s / n : 0;
  // 2) inference loop
  const int N = 150;
  xSemaphoreTake(g_mtxInterp, portMAX_DELAY);
  memset(g_inTensor->data.int8, 0, sizeof(g_win));
  double sum = 0; uint32_t invokeUs = 0; int cnt = 0;
  uint32_t tAll = micros();
  for (int i = 0; i < N; i++) {
    uint32_t a = micros(); g_interp->Invoke(); invokeUs += micros() - a;
    if (i >= 10) { inaMeasure(); sum += inaMA; cnt++; }     // skip the first few (INA averaging window)
  }
  uint32_t allUs = micros() - tAll;
  xSemaphoreGive(g_mtxInterp);
  float duty = (float)invokeUs / (float)allUs;
  float avgInf = cnt ? sum / cnt : 0;
  benchInfMs = invokeUs / 1000.0f / N;
  benchActMA = benchIdleMA + (avgInf - benchIdleMA) / max(duty, 0.05f);   // current while the CPU is really computing
  benchUJ = (benchActMA - benchIdleMA) * inaV * benchInfMs;               // mA * V * ms = uJ
  benchDone = true;
  Serial.printf("BENCH,idle_mA=%.1f,active_mA=%.1f,inference_ms=%.2f,V=%.2f,energy_uJ=%.1f,duty=%.2f\n",
                benchIdleMA, benchActMA, benchInfMs, inaV, benchUJ, duty);
  dsp.reset(); mpuFlush(); nInfer = 0; stableLabel = -1;
  page = 1; benchRunning = false;
}

// ---------------- take recorder: arm, record into RAM, save to flash ----------------
static bool recStart(int lab, int sec, int dly) {
  if (lab < 0 || lab >= HAR_CLASSES) { Serial.println("ERR,label must be 0-5"); return false; }
  if (!fsOk) { Serial.println("ERR,no filesystem"); return false; }
  if (recState != REC_IDLE) { Serial.println("ERR,take already running"); return false; }
  sec = constrain(sec, 10, 120); dly = constrain(dly, 3, 60);
  size_t need = (size_t)sec * 50 * 12;
  if (LittleFS.totalBytes() - LittleFS.usedBytes() < need + 4096) { Serial.println("ERR,flash full, send X to wipe"); return false; }
  if (recBuf) { free(recBuf); recBuf = nullptr; }
  recBuf = (uint8_t *)malloc(need);
  if (!recBuf) { Serial.println("ERR,no RAM for take"); return false; }
  recLabel = lab; recTarget = (uint32_t)sec * 50; recRows = 0; recNPred = 0;
  recStartMs = millis() + (uint32_t)dly * 1000;
  recState = REC_COUNTDOWN;
  Serial.printf("ARMED,%s,%d s,start in %d s - unplug USB now\n", SHORT[lab], sec, dly);
  return true;
}
static void recArm(const String &args) {             // A<label>,<sec>,<countdown>
  int lab = -1, sec = 60, dly = 10;
  int got = sscanf(args.c_str(), "%d,%d,%d", &lab, &sec, &dly);
  if (got < 1) { Serial.println("ERR,use A<label 0-5>,<sec>,<countdown>"); return; }
  pendLabel = -1;
  recStart(lab, sec, dly);
}
// Q<labelA>,<secA>,<labelB>,<secB>,<gap>,<countdown>  two takes back to back, e.g. Q2,120,1,120,5,25
// press BOOT during a take to end it early (needs >= 10 s recorded); the next take then starts after <gap> s
static void recChain(const String &args) {
  int la = -1, sa = 60, lb = -1, sb = 60, gap = 5, dly = 10;
  int got = sscanf(args.c_str(), "%d,%d,%d,%d,%d,%d", &la, &sa, &lb, &sb, &gap, &dly);
  if (got < 4 || lb < 0 || lb >= HAR_CLASSES) { Serial.println("ERR,use Q<labelA>,<secA>,<labelB>,<secB>,<gap>,<countdown>"); return; }
  pendLabel = -1;
  if (recStart(la, sa, dly)) { pendLabel = lb; pendSec = sb; pendGap = gap; }
}
static void recSave() {
  recState = REC_IDLE;
  char name[16] = "";
  bool ok = false;
  if (fsOk && recBuf) {
    int id = 1;
    for (; id < 100; id++) { snprintf(name, sizeof(name), "/t%02d.bin", id); if (!LittleFS.exists(name)) break; }
    TakeHdr h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "HAR1", 4);
    h.label = (uint8_t)recLabel; h.nRows = recRows; h.nPred = recNPred;
    for (int i = 0; i < 3; i++) h.gyroBias[i] = (float)gyroBias[i];
    File f = LittleFS.open(name, "w");
    if (f) {
      size_t want = sizeof(h) + (size_t)recRows * 12 + (size_t)recNPred * 2, w = 0;
      w += f.write((const uint8_t *)&h, sizeof(h));
      w += f.write(recBuf, (size_t)recRows * 12);
      w += f.write(&recPred[0][0], (size_t)recNPred * 2);
      f.close();
      ok = (w == want);
      if (!ok) LittleFS.remove(name);
    }
  }
  if (recBuf) { free(recBuf); recBuf = nullptr; }
  if (ok) {
    snprintf(recMsg1, sizeof(recMsg1), "SAVED %s", name + 1);
    snprintf(recMsg2, sizeof(recMsg2), "%s %lu rows", SHORT[recLabel], (unsigned long)recRows);
    Serial.printf("SAVED,%s,%s,%lu rows,%u preds\n", name + 1, SHORT[recLabel], (unsigned long)recRows, (unsigned)recNPred);
  } else {
    snprintf(recMsg1, sizeof(recMsg1), "SAVE FAILED");
    snprintf(recMsg2, sizeof(recMsg2), "flash full? send X");
    Serial.println("ERR,save failed");
  }
  recMsgUntil = millis() + 30000;
  if (pendLabel >= 0) {                              // chained take: start the next one after the gap
    int l = pendLabel; pendLabel = -1;
    if (ok) recStart(l, pendSec, pendGap);
  }
}
static void recTick() {
  if (recState == REC_COUNTDOWN && (int32_t)(millis() - recStartMs) >= 0) { recRows = 0; recNPred = 0; recState = REC_RUN; }
  else if (recState == REC_RUN && recRows >= recTarget) recSave();
}

// ---------------- flash file helpers (list / dump / wipe) ----------------
static String baseName(File &f) { String n = String(f.name()); int i = n.lastIndexOf('/'); return i >= 0 ? n.substring(i + 1) : n; }
static void fsList() {
  if (!fsOk) { Serial.println("ERR,no filesystem"); return; }
  File root = LittleFS.open("/");
  File f = root.openNextFile();
  while (f) {
    TakeHdr h; int lab = -1; uint32_t rows = 0;
    if (f.read((uint8_t *)&h, sizeof(h)) == sizeof(h) && memcmp(h.magic, "HAR1", 4) == 0 && h.label < HAR_CLASSES) { lab = h.label; rows = h.nRows; }
    Serial.printf("FILE,%s,%u,%s,%lu\n", baseName(f).c_str(), (unsigned)f.size(), lab >= 0 ? SHORT[lab] : "?", (unsigned long)rows);
    f = root.openNextFile();
  }
  Serial.printf("FS,total=%u,used=%u\n", (unsigned)LittleFS.totalBytes(), (unsigned)LittleFS.usedBytes());
  Serial.println("END");
}
static void fsDump(String arg) {
  arg.trim();
  File f = fsOk ? LittleFS.open("/" + arg, "r") : File();
  if (!f) { Serial.println("ERR,no such file"); return; }
  size_t left = f.size();
  Serial.printf("BEGIN,%s,%u\n", arg.c_str(), (unsigned)left);
  uint8_t buf[256];
  while (left) {
    size_t n = f.read(buf, left < sizeof(buf) ? left : sizeof(buf));
    if (!n) break;
    Serial.write(buf, n); left -= n;
  }
  f.close();
  Serial.println(); Serial.println("END");
}
static void fsWipe() {
  if (!fsOk) { Serial.println("ERR,no filesystem"); return; }
  String names[100]; int n = 0;
  File root = LittleFS.open("/");
  File f = root.openNextFile();
  while (f && n < 100) { names[n++] = "/" + baseName(f); f = root.openNextFile(); }
  for (int i = 0; i < n; i++) LittleFS.remove(names[i]);
  Serial.printf("WIPED,%d files\n", n);
}

// ---------------- per-sample / per-result handling ----------------
static void handleSample(const double acc[3], const double gyr[3]) {
  if (streaming) {
    Serial.printf("%lu,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n", (unsigned long)(sampleIdx * 20),
                  acc[0], acc[1], acc[2], gyr[0], gyr[1], gyr[2]);
  }
  if (recState == REC_RUN && recRows < recTarget) { memcpy(recBuf + (size_t)recRows * 12, g_raw, 12); recRows++; }
  sampleIdx++;
  double out[9];
  if (dsp.push(acc, gyr, out) && dsp.windowReady()) {
    if (!g_busy) { dsp.fillInput(g_win); g_busy = true; xSemaphoreGive(g_semGo); }
    else dropped++;
  }
}
static void handleResult() {
  if (!g_done) return;
  g_done = false; g_busy = false;
  if (g_pred < 0) { Serial.println("ERR,invoke failed"); return; }
  nInfer++; lastConf = g_probs[g_pred];
  votes[0] = votes[1]; votes[1] = votes[2]; votes[2] = g_pred;
  if (votes[0] == votes[1] || votes[0] == votes[2]) stableLabel = votes[0];
  else if (votes[1] == votes[2]) stableLabel = votes[1];
  else if (stableLabel < 0) stableLabel = g_pred;
  if (recState == REC_RUN && recNPred < 120) {
    recPred[recNPred][0] = (uint8_t)g_pred;
    recPred[recNPred][1] = (uint8_t)(lastConf * 100.0f + 0.5f);
    recNPred++;
  }
  if (!streaming) {
    Serial.printf("PRED,%lu,%s,%.0f", (unsigned long)millis(), SHORT[g_pred], lastConf * 100);
    for (int k = 0; k < HAR_CLASSES; k++) Serial.printf(",%.2f", g_probs[k]);
    Serial.printf(",%lu us,%.0f mA,%.2f V\n", (unsigned long)g_inferUs, inaMA, inaV);
  }
}
static void handleSerial() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'S') { streaming = !streaming; if (streaming) Serial.println("t_ms,ax_g,ay_g,az_g,gx_rads,gy_rads,gz_rads"); sampleIdx = 0; mpuFlush(); }
    else if (c == 'B') runBenchmark();
    else if (c == 'G') { showMsg("Gyro calibration", "keep still..."); gyroCalibrate(); dsp.reset(); }
    else if (c == 'A') { String s = Serial.readStringUntil('\n'); recArm(s); }
    else if (c == 'Q') { String s = Serial.readStringUntil('\n'); recChain(s); }
    else if (c == 'L') fsList();
    else if (c == 'D') { String s = Serial.readStringUntil('\n'); fsDump(s); }
    else if (c == 'X') fsWipe();
    else if (c == 'I') {
      Serial.printf("INFO,arena_used=%u B,model=%u B,oled=%d,ina=%d,fs=%d,gyro_bias=%.4f/%.4f/%.4f\n",
                    (unsigned)g_arenaUsed, g_har_model_len, oledOk, inaOk, fsOk, gyroBias[0], gyroBias[1], gyroBias[2]);
    }
  }
}
static void handleButton() {
  static uint32_t downMs = 0; static bool wasDown = false, longDone = false;
  bool down = digitalRead(PIN_BTN) == LOW;
  if (down && !wasDown) { downMs = millis(); longDone = false; }
  if (down && !longDone && millis() - downMs > 2000) { longDone = true; if (recState == REC_IDLE) runBenchmark(); }
  if (!down && wasDown && !longDone && millis() - downMs > 40) {
    if (recState == REC_RUN) { if (recRows >= 500) recTarget = recRows; }   // BOOT during a take = stop it now (min 10 s)
    else page = 1 - page;
  }
  wasDown = down;
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(300);
  pinMode(PIN_BTN, INPUT_PULLUP);
  Wire.begin(PIN_SDA, PIN_SCL); Wire.setClock(400000);
  delay(300);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  showMsg("TinyML HAR", "starting...");
  inaOk = inaBegin();
  bool mpuOk = mpuBegin();
  fsOk = LittleFS.begin(true);                   // true = format on first use (takes a few seconds once)
  bool modelOk = false;
  g_semGo = xSemaphoreCreateBinary(); g_mtxInterp = xSemaphoreCreateMutex();
  modelOk = modelBegin();
  Serial.printf("BOOT,oled=%d,mpu=%d,ina=%d,model=%d,fs=%d,arena_used=%u B,model_size=%u B\n",
                oledOk, mpuOk, inaOk, modelOk, fsOk, (unsigned)g_arenaUsed, g_har_model_len);
  if (!mpuOk || !modelOk) { showMsg(mpuOk ? "MODEL FAILED" : "MPU6050 NOT FOUND", "check wiring / libs"); while (true) delay(1000); }
  xTaskCreatePinnedToCore(inferTask, "infer", 16384, nullptr, 1, nullptr, 0);
  showMsg("Keep board still", "gyro calibration");
  gyroCalibrate();
  inaMeasure();
}

void loop() {
  handleButton();
  handleSerial();
  if (!benchRunning) {
    int n = mpuFifoSamples();
    double a[3], g[3];
    while (n-- > 0) if (mpuReadSample(a, g)) handleSample(a, g);
  }
  handleResult();
  recTick();
  uint32_t now = millis();
  if (now - lastInaMs >= 200 && !benchRunning) {
    inaMeasure();
    mAhTotal += inaMA * (now - lastInaMs) / 3.6e6;
    avgMA = 0.98f * avgMA + 0.02f * inaMA;
    lastInaMs = now;
  }
  if (now - lastOledMs >= 250 && !benchRunning) { drawOled(); lastOledMs = now; }
  delay(4);
}