/*
  har_drifty_bench.ino - Stage 2 Part 4B: On-Device DRIFTY Parity & INA219 Energy Benchmark
  -----------------------------------------------------------------------------------------
  Separate from har_infer.ino (does NOT touch your working live HAR sketch).
  Keep these 4 files together in firmware/har_drifty_bench/:
    - har_drifty_bench.ino
    - extractor_model_data.h
    - extractor_model_data.cpp
    - drifty_params.h

  Board: ESP32S3 Dev Module | Serial Monitor: 115200 baud
  Wiring (soldered board): I2C SDA = GPIO11, SCL = GPIO12; INA219 = 0x40, OLED = 0x3C
  Press 'R' in Serial Monitor to re-run the full benchmark anytime.
*/

#include <Wire.h>
#include <math.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "extractor_model_data.h"
#include "drifty_params.h"

// ---------------- Hardware Pins & Addresses ----------------
#define PIN_SDA 11
#define PIN_SCL 12
#define INA_ADDR 0x40
#define OLED_ADDR 0x3C
#define INA_SHUNT_OHM 0.1f

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false, inaOk = false;
static float inaV = 0.0f, inaMA = 0.0f;

// ---------------- TFLite Micro (INT8 64-d Extractor) ----------------
alignas(16) static uint8_t g_arena[40 * 1024];
static tflite::MicroMutableOpResolver<7> g_resolver;
static tflite::MicroInterpreter *g_interp = nullptr;
static TfLiteTensor *g_inTensor = nullptr, *g_outTensor = nullptr;
static size_t g_arenaUsed = 0;

// ---------------- DRIFTY On-Device State (Static RAM) ----------------
static float g_W[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_b[DRIFTY_CLASSES];
static float g_mW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_vW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_mb[DRIFTY_CLASSES];
static float g_vb[DRIFTY_CLASSES];
static float g_gW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_gb[DRIFTY_CLASSES];
static uint8_t g_bufQ[DRIFTY_BUF_N][DRIFTY_EMBED_DIM]; // 19,200 B = 18.75 KiB
static uint8_t g_bufY[DRIFTY_BUF_N];                   // 300 B
static float g_emb[DRIFTY_EMBED_DIM];
static float g_probs[DRIFTY_CLASSES];

// ---------------- I2C & INA219 ----------------
static bool i2cPing(uint8_t a) {
  Wire.beginTransmission(a);
  return Wire.endTransmission() == 0;
}
static bool i2cRead(uint8_t a, uint8_t reg, uint8_t *buf, size_t n) {
  Wire.beginTransmission(a); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)a, (int)n, (int)true) != (int)n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}
static uint16_t inaRead16(uint8_t reg) {
  uint8_t b[2] = {0, 0};
  i2cRead(INA_ADDR, reg, b, 2);
  return (uint16_t)((b[0] << 8) | b[1]);
}
static bool inaBegin() {
  if (!i2cPing(INA_ADDR)) return false;
  Wire.beginTransmission(INA_ADDR);
  Wire.write(0x00); Wire.write(0x3E); Wire.write(0xEF); // 32V, PGA/8, 16-sample avg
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
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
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
  g_resolver.AddConv2D();
  g_resolver.AddExpandDims();
  g_resolver.AddFullyConnected();
  g_resolver.AddMaxPool2D();
  g_resolver.AddMean();
  g_resolver.AddReshape();
  static tflite::MicroInterpreter interp(m, g_resolver, g_arena, sizeof(g_arena));
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) return false;
  g_inTensor  = g_interp->input(0);
  g_outTensor = g_interp->output(0);
  g_arenaUsed = g_interp->arena_used_bytes();
  return (g_inTensor->type == kTfLiteInt8) && (g_outTensor->bytes == DRIFTY_EMBED_DIM);
}

// ---------------- DRIFTY Core Operations ----------------
static int inferHead(const float emb[DRIFTY_EMBED_DIM], float probs[DRIFTY_CLASSES]) {
  float logits[DRIFTY_CLASSES];
  float maxL = -1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float s = g_b[c];
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) s += emb[d] * g_W[d][c];
    logits[c] = s;
    if (s > maxL) maxL = s;
  }
  float sumE = 0.0f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    probs[c] = expf(logits[c] - maxL);
    sumE += probs[c];
  }
  int best = 0;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    probs[c] /= sumE;
    if (probs[c] > probs[best]) best = c;
  }
  return best;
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

// Rodrigues minimal rotation R aligning v_from -> v_to
static void computeGravityUntiltR(const float obs_g[3], const float ref_g[3], float R[3][3]) {
  float na = sqrtf(obs_g[0]*obs_g[0] + obs_g[1]*obs_g[1] + obs_g[2]*obs_g[2]) + 1e-12f;
  float nb = sqrtf(ref_g[0]*ref_g[0] + ref_g[1]*ref_g[1] + ref_g[2]*ref_g[2]) + 1e-12f;
  float a[3] = { obs_g[0]/na, obs_g[1]/na, obs_g[2]/na };
  float b[3] = { ref_g[0]/nb, ref_g[1]/nb, ref_g[2]/nb };
  float c = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  if (c > 1.0f - 1e-6f) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = (i == j) ? 1.0f : 0.0f;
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

static void resetDriftyHeadAndBuffer() {
  memcpy(g_W, DRIFTY_W0, sizeof(g_W));
  memcpy(g_b, DRIFTY_B0, sizeof(g_b));
  memcpy(g_bufQ, DRIFTY_BUF_Q, sizeof(g_bufQ));
  memcpy(g_bufY, DRIFTY_BUF_Y, sizeof(g_bufY));
}

// Deterministic QLR Adam (matches export_drifty_esp32.py adam_retrain_deterministic)
static void runQlrHeadRetrain(int epochs, float lr, int bs, int newRepeat, float *outLoss, float *outAcc) {
  memset(g_mW, 0, sizeof(g_mW));
  memset(g_vW, 0, sizeof(g_vW));
  memset(g_mb, 0, sizeof(g_mb));
  memset(g_vb, 0, sizeof(g_vb));

  const int N = DRIFTY_BUF_N + newRepeat * DRIFTY_NEW_N; // 300 + 90 = 390
  const float scale = DRIFTY_QMAX / 255.0f;
  int t = 0;
  float beta1t = 1.0f, beta2t = 1.0f;

  for (int ep = 0; ep < epochs; ep++) {
    for (int s = 0; s < N; s += bs) {
      int e = (s + bs < N) ? (s + bs) : N;
      int m = e - s;
      memset(g_gW, 0, sizeof(g_gW));
      memset(g_gb, 0, sizeof(g_gb));

      for (int i = s; i < e; i++) {
        const uint8_t *qrow;
        uint8_t yi;
        if (i < DRIFTY_BUF_N) {
          qrow = g_bufQ[i];
          yi   = g_bufY[i];
        } else {
          int k = (i - DRIFTY_BUF_N) % DRIFTY_NEW_N;
          qrow = DRIFTY_NEW_Q[k];
          yi   = DRIFTY_NEW_Y[k];
        }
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

      t++;
      beta1t *= 0.9f;
      beta2t *= 0.999f;
      float bc1 = 1.0f - beta1t;
      float bc2 = 1.0f - beta2t;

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
  }

  if (outLoss && outAcc) {
    float lossSum = 0.0f;
    int correct = 0;
    for (int i = 0; i < N; i++) {
      const uint8_t *qrow = (i < DRIFTY_BUF_N) ? g_bufQ[i] : DRIFTY_NEW_Q[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
      uint8_t yi = (i < DRIFTY_BUF_N) ? g_bufY[i] : DRIFTY_NEW_Y[(i - DRIFTY_BUF_N) % DRIFTY_NEW_N];
      float x[DRIFTY_EMBED_DIM];
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++) x[d] = qrow[d] * scale;
      float probs[DRIFTY_CLASSES];
      int pred = inferHead(x, probs);
      if (pred == yi) correct++;
      float p = (probs[yi] > 1e-7f) ? probs[yi] : 1e-7f;
      lossSum -= logf(p);
    }
    *outLoss = lossSum / (float)N;
    *outAcc  = (float)correct / (float)N;
  }
}

// ---------------- Helper: Mean & Std ----------------
static void printStats(const char *name, const float *ms, const float *totUJ, const float *incUJ, int n) {
  float mMs = 0, mTot = 0, mInc = 0;
  for (int i = 0; i < n; i++) { mMs += ms[i]; mTot += totUJ[i]; mInc += incUJ[i]; }
  mMs /= n; mTot /= n; mInc /= n;
  float sMs = 0, sTot = 0, sInc = 0;
  for (int i = 0; i < n; i++) {
    sMs  += (ms[i] - mMs) * (ms[i] - mMs);
    sTot += (totUJ[i] - mTot) * (totUJ[i] - mTot);
    sInc += (incUJ[i] - mInc) * (incUJ[i] - mInc);
  }
  sMs = sqrtf(sMs / n); sTot = sqrtf(sTot / n); sInc = sqrtf(sInc / n);
  Serial.printf("BENCH,%-18s | time=%8.3f +/- %6.3f ms | total=%9.2f +/- %7.2f uJ | above_idle=%9.2f +/- %7.2f uJ\n",
                name, mMs, sMs, mTot, sTot, mInc, sInc);
}

// ---------------- Full Benchmark Suite ----------------
static void runFullSuite() {
  Serial.println("\n======================================================================");
  Serial.println("DRIFTY ESP32-S3 ON-DEVICE PARITY & INA219 ENERGY BENCHMARK");
  Serial.println("======================================================================");
  size_t ramBuf = sizeof(g_bufQ) + sizeof(g_bufY);
  size_t ramHeadAdam = sizeof(g_W) + sizeof(g_b) + sizeof(g_mW) + sizeof(g_vW) + sizeof(g_mb) + sizeof(g_vb) + sizeof(g_gW) + sizeof(g_gb);
  Serial.printf("MEMORY | TFLite_model=%u B | TFLite_arena_used=%u B | uint8_buf=%u B (%.2f KiB) | centroids=%u B | head+Adam=%u B\n",
                g_extractor_model_len, (unsigned)g_arenaUsed, (unsigned)ramBuf, ramBuf / 1024.0f,
                (unsigned)sizeof(DRIFTY_CENTROIDS), (unsigned)ramHeadAdam);

  // 1) Python <-> C++ Adam Parity Check
  showOled("DRIFTY Bench", "1/5 Parity check...");
  resetDriftyHeadAndBuffer();
  float cppLoss = 0, cppAcc = 0;
  uint32_t t0 = micros();
  runQlrHeadRetrain(25, 3e-3f, 32, 3, &cppLoss, &cppAcc);
  uint32_t dtUs = micros() - t0;
  float wsum = 0;
  for (int d = 0; d < DRIFTY_EMBED_DIM; d++) for (int c = 0; c < DRIFTY_CLASSES; c++) wsum += g_W[d][c];
  for (int c = 0; c < DRIFTY_CLASSES; c++) wsum += g_b[c];
  bool pass = (fabsf(cppLoss - DRIFTY_REF_LOSS) < 0.002f) && (fabsf(wsum - DRIFTY_REF_WSUM) < 0.05f);
  Serial.printf("PARITY | C++ loss=%.5f (Py %.5f) | wsum=%.5f (Py %.5f) | acc=%.2f%% | single_retrain=%.2f ms | %s\n",
                cppLoss, DRIFTY_REF_LOSS, wsum, DRIFTY_REF_WSUM, cppAcc * 100.0f, dtUs / 1000.0f,
                pass ? "PASS" : "CHECK");

  // 2) Idle Power Baseline (2 seconds)
  showOled("DRIFTY Bench", "2/5 Idle baseline...");
  double sumI = 0, sumV = 0; int nIdle = 0;
  uint32_t ms0 = millis();
  while (millis() - ms0 < 2000) { delay(20); inaMeasure(); sumI += inaMA; sumV += inaV; nIdle++; }
  float idleMA = nIdle ? (float)(sumI / nIdle) : 0.0f;
  float avgV   = nIdle ? (float)(sumV / nIdle) : 0.0f;
  Serial.printf("IDLE   | V=%.3f V | idle_mA=%.2f mA | idle_mW=%.2f mW (inaOk=%d)\n",
                avgV, idleMA, avgV * idleMA, (int)inaOk);

  const int TRIALS = 5;
  float tMs[TRIALS], eTot[TRIALS], eInc[TRIALS];
  memset(g_inTensor->data.int8, 0, DRIFTY_WIN * DRIFTY_CH);

  // 3) Benchmark A: INT8 Extractor + Float32 Head Inference (K=40 per trial)
  showOled("DRIFTY Bench", "3/5 Inference...");
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 40;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      runExtractorAndHead();
      if (k >= 4) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float actMA = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr]  = dtMs;
    eTot[tr] = actMA * avgV * dtMs;                       // mA * V * ms = uJ
    eInc[tr] = max(0.0f, actMA - idleMA) * avgV * dtMs;
    delay(200);
  }
  printStats("Extractor+Head", tMs, eTot, eInc, TRIALS);

  // 4) Benchmark B: Label-Free CentroidDist Check (K=5000 per trial)
  showOled("DRIFTY Bench", "4/5 Centroid+Grav...");
  volatile float sink = 0.0f;
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 5000;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      sink += nearestCentroidDist(g_emb);
      if ((k & 255) == 255) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float actMA = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr]  = dtMs;
    eTot[tr] = actMA * avgV * dtMs;
    eInc[tr] = max(0.0f, actMA - idleMA) * avgV * dtMs;
    delay(150);
  }
  printStats("CentroidDist", tMs, eTot, eInc, TRIALS);

  // 5) Benchmark C: Gravity_UnTilt Rodrigues 3x3 (K=20000 per trial)
  float obsG[3] = {0.707f, 0.707f, 0.0f}, Rfix[3][3];
  for (int tr = 0; tr < TRIALS; tr++) {
    const int K = 20000;
    double sI = 0; int cI = 0;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      computeGravityUntiltR(obsG, DRIFTY_REF_G, Rfix);
      sink += Rfix[0][0];
      if ((k & 1023) == 1023) { inaMeasure(); sI += inaMA; cI++; }
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float actMA = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr]  = dtMs;
    eTot[tr] = actMA * avgV * dtMs;
    eInc[tr] = max(0.0f, actMA - idleMA) * avgV * dtMs;
    delay(150);
  }
  printStats("Gravity_UnTilt", tMs, eTot, eInc, TRIALS);

  // 6) Benchmark D: Full QLR Head Retrain (25 epochs Adam, 300 uint8 + 30x3 new)
  showOled("DRIFTY Bench", "5/5 QLR Retrain...");
  for (int tr = 0; tr < TRIALS; tr++) {
    resetDriftyHeadAndBuffer();
    double sI = 0; int cI = 0;
    // Measure INA219 across 2 back-to-back retrains so INA averaging captures steady active current
    const int K = 2;
    uint32_t a = micros();
    for (int k = 0; k < K; k++) {
      runQlrHeadRetrain(25, 3e-3f, 32, 3, nullptr, nullptr);
      inaMeasure(); sI += inaMA; cI++;
    }
    float dtMs = (micros() - a) / 1000.0f / (float)K;
    float actMA = cI ? (float)(sI / cI) : 0.0f;
    tMs[tr]  = dtMs;
    eTot[tr] = actMA * avgV * dtMs;
    eInc[tr] = max(0.0f, actMA - idleMA) * avgV * dtMs;
    delay(300);
  }
  printStats("QLR_Head_Retrain", tMs, eTot, eInc, TRIALS);

  char l2[28], l3[28], l4[28];
  snprintf(l2, sizeof(l2), "Parity: %s", pass ? "PASS" : "CHECK");
  snprintf(l3, sizeof(l3), "QLR: %.0f ms", tMs[TRIALS - 1]);
  snprintf(l4, sizeof(l4), "Tot: %.1f mJ", eTot[TRIALS - 1] / 1000.0f);
  showOled("DRIFTY DONE", l2, l3, l4);
  Serial.println("DONE! Send 'R' in Serial Monitor to re-run.");
  (void)sink;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  inaOk  = inaBegin();
  showOled("DRIFTY Bench", "Init model...");

  if (!modelBegin()) {
    Serial.println("ERR: TFLite Micro modelBegin() failed!");
    showOled("MODEL FAILED", "Check arena/ops");
    while (true) delay(1000);
  }
  runFullSuite();
}

void loop() {
  if (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'R') runFullSuite();
  }
  delay(50);
}