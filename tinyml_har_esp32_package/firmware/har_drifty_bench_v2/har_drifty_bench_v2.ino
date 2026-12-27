/*
  har_drifty_bench_v2.ino - Block A2: Strict Component Benchmark (Untethered Battery Logging)
  -------------------------------------------------------------------------------------------
  NOTE: This is a COMPONENT benchmark (not the live MPU6050 closed loop yet).
  Keep these 4 files together in firmware/har_drifty_bench_v2/:
    - har_drifty_bench_v2.ino
    - extractor_model_data.h
    - extractor_model_data.cpp
    - drifty_params.h

  Board: ESP32S3 Dev Module | Partition: "Default 4MB with spiffs" | Serial: 115200 baud
  Wiring: I2C SDA = GPIO11, SCL = GPIO12; INA219 = 0x40, OLED = 0x3C

  HOW TO MEASURE TRUE UNTETHERED BATTERY ENERGY (NO USB CURRENT SHARING):
    1. Upload sketch.
    2. Turn battery switch ON, then UNPLUG USB cable.
    3. Press RST button. Board waits 3 s, runs all 5 trials on pure battery,
       and saves full report to LittleFS (/bench_v2.txt). OLED says "SAVED! Plug USB".
    4. Plug USB back in, open Serial Monitor (115200), send 'D' to dump the saved log.
       (Send 'R' to run live over Serial, e.g., for debugging.)
*/

#include <Wire.h>
#include <math.h>
#include <LittleFS.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "extractor_model_data.h"
#include "drifty_params.h"

#define PIN_SDA 11
#define PIN_SCL 12
#define INA_ADDR 0x40
#define OLED_ADDR 0x3C
#define INA_SHUNT_OHM 0.1f
#define LOG_PATH "/bench_v2.txt"

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false, inaOk = false, fsOk = false;
static float inaV = 0.0f, inaMA = 0.0f;

// ---------------- TFLite Micro (Shrunk from 40 KiB -> 14 KiB) ----------------
alignas(16) static uint8_t g_arena[14 * 1024];
static tflite::MicroMutableOpResolver<7> g_resolver;
static tflite::MicroInterpreter *g_interp = nullptr;
static TfLiteTensor *g_inTensor = nullptr, *g_outTensor = nullptr;
static size_t g_arenaUsed = 0;

// ---------------- DRIFTY Static RAM ----------------
static float g_W[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_b[DRIFTY_CLASSES];
static float g_mW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_vW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_mb[DRIFTY_CLASSES];
static float g_vb[DRIFTY_CLASSES];
static float g_gW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_gb[DRIFTY_CLASSES];
static uint8_t g_bufQ[DRIFTY_BUF_N][DRIFTY_EMBED_DIM];
static uint8_t g_bufY[DRIFTY_BUF_N];
static float g_emb[DRIFTY_EMBED_DIM];
static float g_probs[DRIFTY_CLASSES];
static String g_logBuf;

static void logLine(const String &s) {
  Serial.println(s);
  g_logBuf += s;
  g_logBuf += "\n";
}

// ---------------- I2C & INA219 ----------------
static bool i2cPing(uint8_t a) { Wire.beginTransmission(a); return Wire.endTransmission() == 0; }
static bool i2cRead(uint8_t a, uint8_t reg, uint8_t *buf, size_t n) {
  Wire.beginTransmission(a); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)a, (int)n, (int)true) != (int)n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}
static uint16_t inaRead16(uint8_t reg) {
  uint8_t b[2] = {0, 0}; i2cRead(INA_ADDR, reg, b, 2);
  return (uint16_t)((b[0] << 8) | b[1]);
}
static bool inaBegin() {
  if (!i2cPing(INA_ADDR)) return false;
  // 0x3E67 = BRNG 32V (1), PGA /8 (11), BADC 16-sample avg (1100, 8.51 ms),
  //          SADC 16-sample avg (1100, 8.51 ms), MODE shunt+bus continuous (111)
  Wire.beginTransmission(INA_ADDR);
  Wire.write(0x00); Wire.write(0x3E); Wire.write(0x67);
  return Wire.endTransmission() == 0;
}
static void inaMeasure() {
  if (!inaOk) return;
  int16_t shunt = (int16_t)inaRead16(0x01);
  uint16_t bus  = inaRead16(0x02);
  inaMA = shunt * 0.01f / INA_SHUNT_OHM;
  inaV  = (bus >> 3) * 0.004f;
}

static void showOled(const char *l1, const char *l2 = "", const char *l3 = "", const char *l4 = "") {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE); oled.setTextSize(1);
  oled.setCursor(0, 0);  oled.println(l1);
  oled.setCursor(0, 16); oled.println(l2);
  oled.setCursor(0, 32); oled.println(l3);
  oled.setCursor(0, 48); oled.println(l4);
  oled.display();
}

// ---------------- Model Setup ----------------
static bool modelBegin() {
  const tflite::Model *m = tflite::GetModel(g_extractor_model);
  if (m->version() != TFLITE_SCHEMA_VERSION) return false;
  g_resolver.AddConv2D(); g_resolver.AddExpandDims(); g_resolver.AddFullyConnected();
  g_resolver.AddMaxPool2D(); g_resolver.AddMean(); g_resolver.AddReshape();
  static tflite::MicroInterpreter interp(m, g_resolver, g_arena, sizeof(g_arena));
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) return false;
  g_inTensor  = g_interp->input(0);
  g_outTensor = g_interp->output(0);
  g_arenaUsed = g_interp->arena_used_bytes();
  return (g_inTensor->type == kTfLiteInt8) && (g_outTensor->bytes == DRIFTY_EMBED_DIM);
}

// ---------------- Core Math ----------------
static int inferHead(const float emb[DRIFTY_EMBED_DIM], float probs[DRIFTY_CLASSES]) {
  float logits[DRIFTY_CLASSES], maxL = -1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float s = g_b[c];
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) s += emb[d] * g_W[d][c];
    logits[c] = s;
    if (s > maxL) maxL = s;
  }
  float sumE = 0.0f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] = expf(logits[c] - maxL); sumE += probs[c]; }
  int best = 0;
  for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] /= sumE; if (probs[c] > probs[best]) best = c; }
  return best;
}

static void quantizeWindowToTensor(const float rawWin[DRIFTY_WIN][DRIFTY_CH], const float R[3][3], bool applyR) {
  int8_t *dst = g_inTensor->data.int8;
  for (int t = 0; t < DRIFTY_WIN; t++) {
    float row[9];
    if (applyR) {
      for (int grp = 0; grp < 3; grp++) {
        int o = grp * 3;
        float x0 = rawWin[t][o], x1 = rawWin[t][o + 1], x2 = rawWin[t][o + 2];
        row[o]     = R[0][0]*x0 + R[0][1]*x1 + R[0][2]*x2;
        row[o + 1] = R[1][0]*x0 + R[1][1]*x1 + R[1][2]*x2;
        row[o + 2] = R[2][0]*x0 + R[2][1]*x1 + R[2][2]*x2;
      }
    } else {
      for (int ch = 0; ch < 9; ch++) row[ch] = rawWin[t][ch];
    }
    for (int ch = 0; ch < 9; ch++) {
      float xn = (row[ch] - DRIFTY_MEAN[ch]) / DRIFTY_STD[ch];
      int q = (int)lroundf(xn / EXT_IN_SCALE) + EXT_IN_ZP;
      if (q < -128) q = -128; else if (q > 127) q = 127;
      dst[t * 9 + ch] = (int8_t)q;
    }
  }
}

static int runExtractorAndHead() {
  g_interp->Invoke();
  for (int d = 0; d < DRIFTY_EMBED_DIM; d++) {
    g_emb[d] = ((int)g_outTensor->data.int8[d] - EXT_OUT_ZP) * EXT_OUT_SCALE;
  }
  return inferHead(g_emb, g_probs);
}

static float nearestCentroidDist(const float emb[DRIFTY_EMBED_DIM]) {
  float bestD2 = 1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float d2 = 0.0f;
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) {
      float diff = emb[d] - DRIFTY_CENTROIDS[c][d];
      d2 += diff * diff;
    }
    if (d2 < bestD2) bestD2 = d2;
  }
  return sqrtf(bestD2);
}

// Fixed Rodrigues alignment (now handles 180 deg upside-down case c < -0.999)
static void computeGravityUntiltR(const float obs_g[3], const float ref_g[3], float R[3][3]) {
  float na = sqrtf(obs_g[0]*obs_g[0] + obs_g[1]*obs_g[1] + obs_g[2]*obs_g[2]) + 1e-12f;
  float nb = sqrtf(ref_g[0]*ref_g[0] + ref_g[1]*ref_g[1] + ref_g[2]*ref_g[2]) + 1e-12f;
  float a[3] = { obs_g[0]/na, obs_g[1]/na, obs_g[2]/na };
  float b[3] = { ref_g[0]/nb, ref_g[1]/nb, ref_g[2]/nb };
  float c = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  if (c > 0.999999f) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = (i == j) ? 1.0f : 0.0f;
    return;
  }
  if (c < -0.999f) {
    // 180 deg rotation around orthogonal unit vector u: R = 2*u*u^T - I
    float orth[3] = { (fabsf(a[0]) < 0.9f) ? 1.0f : 0.0f, (fabsf(a[0]) < 0.9f) ? 0.0f : 1.0f, 0.0f };
    float u[3] = { a[1]*orth[2] - a[2]*orth[1], a[2]*orth[0] - a[0]*orth[2], a[0]*orth[1] - a[1]*orth[0] };
    float nu = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) + 1e-12f;
    u[0] /= nu; u[1] /= nu; u[2] /= nu;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        R[i][j] = 2.0f * u[i] * u[j] - ((i == j) ? 1.0f : 0.0f);
    return;
  }
  float v[3] = { a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0] };
  float s2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + 1e-12f;
  float k = (1.0f - c) / s2;
  float K[3][3] = { {0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0} };
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      float k2 = K[i][0]*K[0][j] + K[i][1]*K[1][j] + K[i][2]*K[2][j];
      R[i][j] = ((i == j) ? 1.0f : 0.0f) + K[i][j] + k * k2;
    }
  }
}

// Full end-to-end Action 1 path: estimate g_obs -> R_fix -> rotate 128 samples -> quantize -> infer -> dist
static float runFullGravityCorrectionPath() {
  float gObs[3] = {0, 0, 0};
  for (int t = 0; t < DRIFTY_WIN; t++) {
    gObs[0] += DRIFTY_SAMPLE_RAW[t][6];
    gObs[1] += DRIFTY_SAMPLE_RAW[t][7];
    gObs[2] += DRIFTY_SAMPLE_RAW[t][8];
  }
  gObs[0] /= DRIFTY_WIN; gObs[1] /= DRIFTY_WIN; gObs[2] /= DRIFTY_WIN;
  float Rfix[3][3];
  computeGravityUntiltR(gObs, DRIFTY_REF_G, Rfix);
  quantizeWindowToTensor(DRIFTY_SAMPLE_RAW, Rfix, true);
  runExtractorAndHead();
  return nearestCentroidDist(g_emb);
}

static void resetDriftyHeadAndBuffer() {
  memcpy(g_W, DRIFTY_W0, sizeof(g_W));
  memcpy(g_b, DRIFTY_B0, sizeof(g_b));
  memcpy(g_bufQ, DRIFTY_BUF_Q, sizeof(g_bufQ));
  memcpy(g_bufY, DRIFTY_BUF_Y, sizeof(g_bufY));
}

// Shuffled QLR Adam (matches export_drifty_esp32_v2.py); optionally samples INA219 EVERY epoch
static void runQlrHeadRetrain(int epochs, float lr, int bs, bool samplePower,
                              double *sumI, int *cntI, float *outLoss) {
  memset(g_mW, 0, sizeof(g_mW)); memset(g_vW, 0, sizeof(g_vW));
  memset(g_mb, 0, sizeof(g_mb)); memset(g_vb, 0, sizeof(g_vb));
  const float scale = DRIFTY_QMAX / 255.0f;
  int t = 0;
  float beta1t = 1.0f, beta2t = 1.0f;

  for (int ep = 0; ep < epochs; ep++) {
    for (int s = 0; s < DRIFTY_TRAIN_N; s += bs) {
      int e = (s + bs < DRIFTY_TRAIN_N) ? (s + bs) : DRIFTY_TRAIN_N;
      int m = e - s;
      memset(g_gW, 0, sizeof(g_gW)); memset(g_gb, 0, sizeof(g_gb));
      for (int pos = s; pos < e; pos++) {
        int i = DRIFTY_SHUF_IDX[pos];
        const uint8_t *qrow = (i < DRIFTY_BUF_N) ? g_bufQ[i] : DRIFTY_NEW_Q[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
        uint8_t yi          = (i < DRIFTY_BUF_N) ? g_bufY[i] : DRIFTY_NEW_Y[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
        float x[DRIFTY_EMBED_DIM];
        for (int d = 0; d < DRIFTY_EMBED_DIM; d++) x[d] = qrow[d] * scale;
        float probs[DRIFTY_CLASSES];
        inferHead(x, probs);
        for (int c = 0; c < DRIFTY_CLASSES; c++) {
          float g = (probs[c] - ((c == yi) ? 1.0f : 0.0f)) / (float)m;
          g_gb[c] += g;
          for (int d = 0; d < DRIFTY_EMBED_DIM; d++) g_gW[d][c] += x[d] * g;
        }
      }
      t++; beta1t *= 0.9f; beta2t *= 0.999f;
      float bc1 = 1.0f - beta1t, bc2 = 1.0f - beta2t;
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++) {
        for (int c = 0; c < DRIFTY_CLASSES; c++) {
          float gr = g_gW[d][c];
          g_mW[d][c] = 0.9f * g_mW[d][c] + 0.1f * gr;
          g_vW[d][c] = 0.999f * g_vW[d][c] + 0.001f * gr * gr;
          g_W[d][c] -= lr * (g_mW[d][c] / bc1) / (sqrtf(g_vW[d][c] / bc2) + 1e-8f);
        }
      }
      for (int c = 0; c < DRIFTY_CLASSES; c++) {
        float gr = g_gb[c];
        g_mb[c] = 0.9f * g_mb[c] + 0.1f * gr;
        g_vb[c] = 0.999f * g_vb[c] + 0.001f * gr * gr;
        g_b[c] -= lr * (g_mb[c] / bc1) / (sqrtf(g_vb[c] / bc2) + 1e-8f);
      }
    }
    if (samplePower && ep >= 1) { inaMeasure(); *sumI += inaMA; (*cntI)++; }
  }

  if (outLoss) {
    float lossSum = 0.0f;
    for (int i = 0; i < DRIFTY_TRAIN_N; i++) {
      const uint8_t *qrow = (i < DRIFTY_BUF_N) ? g_bufQ[i] : DRIFTY_NEW_Q[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
      uint8_t yi          = (i < DRIFTY_BUF_N) ? g_bufY[i] : DRIFTY_NEW_Y[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
      float x[DRIFTY_EMBED_DIM];
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++) x[d] = qrow[d] * scale;
      float probs[DRIFTY_CLASSES];
      inferHead(x, probs);
      float p = (probs[yi] > 1e-7f) ? probs[yi] : 1e-7f;
      lossSum -= logf(p);
    }
    *outLoss = lossSum / (float)DRIFTY_TRAIN_N;
  }
}

static void logStats(const char *name, const char *note,
                     const float *ms, const float *totUJ, const float *incUJ, const float *actMA, int n) {
  float mMs = 0, mTot = 0, mInc = 0, mMA = 0;
  for (int i = 0; i < n; i++) { mMs += ms[i]; mTot += totUJ[i]; mInc += incUJ[i]; mMA += actMA[i]; }
  mMs /= n; mTot /= n; mInc /= n; mMA /= n;
  float sMs = 0, sTot = 0, sInc = 0;
  for (int i = 0; i < n; i++) {
    sMs  += (ms[i] - mMs) * (ms[i] - mMs);
    sTot += (totUJ[i] - mTot) * (totUJ[i] - mTot);
    sInc += (incUJ[i] - mInc) * (incUJ[i] - mInc);
  }
  sMs = sqrtf(sMs / n); sTot = sqrtf(sTot / n); sInc = sqrtf(sInc / n);
  char buf[220];
  snprintf(buf, sizeof(buf),
           "BENCH,%-18s | time=%8.3f +/- %6.3f ms | act=%5.1f mA | total=%9.2f +/- %7.2f uJ | above_idle=%9.2f +/- %7.2f uJ | %s",
           name, mMs, sMs, mMA, mTot, sTot, mInc, sInc, note);
  logLine(buf);
}

static void dumpSavedLog() {
  if (!fsOk || !LittleFS.exists(LOG_PATH)) { Serial.println("NO_SAVED_LOG"); return; }
  File f = LittleFS.open(LOG_PATH, "r");
  Serial.println("\n--- BEGIN SAVED LITTLEFS LOG ---");
  while (f.available()) Serial.write(f.read());
  f.close();
  Serial.println("--- END SAVED LITTLEFS LOG ---");
}

static void runFullSuite(bool saveToFlash) {
  g_logBuf = "";
  logLine("==========================================================================");
  logLine("DRIFTY v2 ESP32-S3 COMPONENT BENCHMARK (Strict Parity + Full Path Energy)");
  logLine("==========================================================================");

  // 0) Memory breakdown (BOTH reserved and used reported honestly)
  size_t ramBuf = sizeof(g_bufQ) + sizeof(g_bufY);
  size_t ramHeadAdam = sizeof(g_W) + sizeof(g_b) + sizeof(g_mW) + sizeof(g_vW) +
                       sizeof(g_mb) + sizeof(g_vb) + sizeof(g_gW) + sizeof(g_gb);
  size_t ramUsedTotal = g_arenaUsed + ramBuf + sizeof(DRIFTY_CENTROIDS) + ramHeadAdam;
  size_t ramResTotal  = sizeof(g_arena) + ramBuf + sizeof(DRIFTY_CENTROIDS) + ramHeadAdam;
  char line[220];
  snprintf(line, sizeof(line),
           "MEMORY | Flash_model=%u B | Arena_used=%u B (reserved=%u B) | uint8_buf=%u B | centroids=%u B | head+Adam=%u B | DRIFTY_RAM_used=%.2f KiB (reserved=%.2f KiB)",
           g_extractor_model_len, (unsigned)g_arenaUsed, (unsigned)sizeof(g_arena),
           (unsigned)ramBuf, (unsigned)sizeof(DRIFTY_CENTROIDS), (unsigned)ramHeadAdam,
           ramUsedTotal / 1024.0f, ramResTotal / 1024.0f);
  logLine(line);

  // 1) 180-deg Rodrigues upside-down self-test
  float negG[3] = { -DRIFTY_REF_G[0], -DRIFTY_REF_G[1], -DRIFTY_REF_G[2] };
  float R180[3][3];
  computeGravityUntiltR(negG, DRIFTY_REF_G, R180);
  float rotBack[3] = {
    R180[0][0]*negG[0] + R180[0][1]*negG[1] + R180[0][2]*negG[2],
    R180[1][0]*negG[0] + R180[1][1]*negG[1] + R180[1][2]*negG[2],
    R180[2][0]*negG[0] + R180[2][1]*negG[1] + R180[2][2]*negG[2]
  };
  float err180 = max(fabsf(rotBack[0]-DRIFTY_REF_G[0]), max(fabsf(rotBack[1]-DRIFTY_REF_G[1]), fabsf(rotBack[2]-DRIFTY_REF_G[2])));
  snprintf(line, sizeof(line), "TEST180| upside-down Rodrigues max_vec_err=%.6e | %s", err180, (err180 < 1e-4f) ? "PASS" : "FAIL");
  logLine(line);

  // 2) Exact weight-by-weight Python <-> C++ Adam Parity Check
  showOled("DRIFTY v2", "1/5 Parity check...");
  resetDriftyHeadAndBuffer();
  float cppLoss = 0.0f;
  uint32_t t0 = micros();
  runQlrHeadRetrain(25, 3e-3f, 32, false, nullptr, nullptr, &cppLoss);
  uint32_t singleUs = micros() - t0;
  float maxWdiff = 0.0f;
  for (int d = 0; d < DRIFTY_EMBED_DIM; d++)
    for (int c = 0; c < DRIFTY_CLASSES; c++)
      maxWdiff = max(maxWdiff, fabsf(g_W[d][c] - DRIFTY_W_REF[d][c]));
  for (int c = 0; c < DRIFTY_CLASSES; c++)
    maxWdiff = max(maxWdiff, fabsf(g_b[c] - DRIFTY_B_REF[c]));
  bool pass = (fabsf(cppLoss - DRIFTY_REF_LOSS) < 1e-4f) && (maxWdiff < 1e-4f);
  snprintf(line, sizeof(line),
           "PARITY | train_loss_cpp=%.6f (py=%.6f) | max_abs_weight_diff=%.6e | single_retrain=%.2f ms | %s",
           cppLoss, DRIFTY_REF_LOSS, maxWdiff, singleUs / 1000.0f, pass ? "PASS" : "FAIL");
  logLine(line);

  // 3) Idle Baseline (2.0 s)
  showOled("DRIFTY v2", "2/5 Idle baseline...");
  double sumI = 0, sumV = 0; int nIdle = 0;
  uint32_t ms0 = millis();
  while (millis() - ms0 < 2000) { delay(20); inaMeasure(); sumI += inaMA; sumV += inaV; nIdle++; }
  float idleMA = nIdle ? (float)(sumI / nIdle) : 0.0f;
  float avgV   = nIdle ? (float)(sumV / nIdle) : 0.0f;
  snprintf(line, sizeof(line), "IDLE   | V=%.3f V | idle_mA=%.2f mA | idle_mW=%.2f mW | inaOk=%d",
           avgV, idleMA, avgV * idleMA, (int)inaOk);
  logLine(line);

  const int TRIALS = 5;
  float tMs[TRIALS], eTot[TRIALS], eInc[TRIALS], aMA[TRIALS];
  float I3[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
  quantizeWindowToTensor(DRIFTY_SAMPLE_RAW, I3, false); // real UCI walking window!

  // 4) Benchmark A: INT8 Extractor + Float32 Head (real UCI window, K=40)
  showOled("DRIFTY v2", "3/5 Extractor+Head");
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 40;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      runExtractorAndHead();
      if (k >= 4) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float act  = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr] = dtMs; aMA[tr] = act;
    eTot[tr] = act * avgV * dtMs;
    eInc[tr] = max(0.0f, act - idleMA) * avgV * dtMs;
    delay(200);
  }
  logStats("Extractor+Head", "INA219_measured", tMs, eTot, eInc, aMA, TRIALS);

  // 5) Benchmark B: CentroidDist (microsecond op -> power*time estimate)
  volatile float sink = 0.0f;
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 5000;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      sink += nearestCentroidDist(g_emb);
      if ((k & 511) == 511) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float act  = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr] = dtMs; aMA[tr] = act;
    eTot[tr] = act * avgV * dtMs;
    eInc[tr] = max(0.0f, act - idleMA) * avgV * dtMs;
    delay(150);
  }
  logStats("CentroidDist", "power_x_time_est", tMs, eTot, eInc, aMA, TRIALS);

  // 6) Benchmark C: FULL Gravity Correction Path (g_obs + R_fix + rotate 128 + quantize + infer + dist)
  showOled("DRIFTY v2", "4/5 Full Grav Fix");
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 40;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      sink += runFullGravityCorrectionPath();
      if (k >= 4) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float act  = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr] = dtMs; aMA[tr] = act;
    eTot[tr] = act * avgV * dtMs;
    eInc[tr] = max(0.0f, act - idleMA) * avgV * dtMs;
    delay(200);
  }
  logStats("Full_Gravity_Fix", "INA219_full_path", tMs, eTot, eInc, aMA, TRIALS);
  float gravMeanMJ = 0; for (int i = 0; i < TRIALS; i++) gravMeanMJ += eTot[i]; gravMeanMJ /= (TRIALS * 1000.0f);

  // 7) Benchmark D: Full QLR Head Retrain (INA219 sampled EVERY epoch, 24 readings/trial)
  showOled("DRIFTY v2", "5/5 QLR Retrain");
  for (int tr = 0; tr < TRIALS; tr++) {
    resetDriftyHeadAndBuffer();
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    runQlrHeadRetrain(25, 3e-3f, 32, true, &sI, &cI, nullptr);
    float dtMs = (micros() - a) / 1000.0f;
    float act  = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr] = dtMs; aMA[tr] = act;
    eTot[tr] = act * avgV * dtMs;
    eInc[tr] = max(0.0f, act - idleMA) * avgV * dtMs;
    snprintf(line, sizeof(line), "TRIAL_QLR,%d | dt=%.2f ms | act=%.2f mA (%d samples) | tot=%.2f mJ | inc=%.2f mJ",
             tr + 1, dtMs, act, cI, eTot[tr] / 1000.0f, eInc[tr] / 1000.0f);
    logLine(line);
    delay(300);
  }
  logStats("QLR_Head_Retrain", "INA219_per_epoch", tMs, eTot, eInc, aMA, TRIALS);
  float qlrMeanMJ = 0; for (int i = 0; i < TRIALS; i++) qlrMeanMJ += eTot[i]; qlrMeanMJ /= (TRIALS * 1000.0f);
  snprintf(line, sizeof(line), "RATIO  | QLR_Head_Retrain / Full_Gravity_Fix = %.2fx (total energy)",
           (gravMeanMJ > 1e-6f) ? (qlrMeanMJ / gravMeanMJ) : 0.0f);
  logLine(line);

  if (saveToFlash && fsOk) {
    File f = LittleFS.open(LOG_PATH, "w");
    if (f) { f.print(g_logBuf); f.close(); logLine("SAVED_OK:" LOG_PATH); }
  }

  char l2[28], l3[28], l4[28];
  snprintf(l2, sizeof(l2), "Par:%s 180:%s", pass ? "OK" : "NO", (err180 < 1e-4f) ? "OK" : "NO");
  snprintf(l3, sizeof(l3), "Grav:%.1f QLR:%.1f", gravMeanMJ, qlrMeanMJ);
  snprintf(l4, sizeof(l4), "SAVED! Plug USB, D");
  showOled("DRIFTY v2 DONE", l2, l3, l4);
  (void)sink;
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  inaOk  = inaBegin();
  fsOk   = LittleFS.begin(true);

  if (!modelBegin()) {
    showOled("MODEL FAILED", "Arena too small?");
    Serial.println("ERR: modelBegin() failed!");
    while (true) delay(1000);
  }

  // Check if running on battery (inaV > 3.5V). Wait 3 s so user can be fully unplugged.
  inaMeasure();
  if (inaOk && inaV > 3.5f) {
    for (int c = 3; c >= 1; c--) {
      char msg[24]; snprintf(msg, sizeof(msg), "Starts in %d s...", c);
      showOled("UNTETHERED BENCH", "Unplug USB now!", msg);
      delay(1000);
    }
    runFullSuite(true);
  } else {
    showOled("USB ONLY MODE", "Send D = dump log", "Send R = run live", "Battery+RST = log");
    Serial.println("USB-only boot (inaV < 3.5V). Send 'D' to dump last untethered battery log, or 'R' to run now.");
  }
}

void loop() {
  if (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'D') dumpSavedLog();
    else if (c == 'R') runFullSuite(false);
  }
  delay(50);
}