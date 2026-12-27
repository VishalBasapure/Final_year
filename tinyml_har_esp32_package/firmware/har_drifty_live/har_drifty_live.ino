/*
  har_drifty_live.ino - Block C1: Full Closed-Loop DRIFTY on ESP32-S3
  -------------------------------------------------------------------
  Closed loop on real hardware:
    MPU6050 (50 Hz FIFO) -> DSP (median3 + LP20 + LP0.3 + dynamic R_cur)
    -> INT8 Extractor (Core 0, 14 KiB arena) -> float32 64->6 Head
    -> Rolling Nearest-Centroid Distance (label-free, 1.5 KiB)
    -> 3-Action Cost-Benefit Gate (using measured 17.69 / 183.81 mJ):
         Action 0: IGNORE (0 mJ)
         Action 1: GRAVITY_UNTILT (walking-magnitude guarded, updates R_cur live)
         Action 2: QLR_HEAD_RETRAIN (live reservoir uint8 buffer update + C++ Adam)

  Keep these 5 files together in firmware/har_drifty_live/:
    - har_drifty_live.ino
    - extractor_model_data.h / extractor_model_data.cpp
    - drifty_params.h
    - har_dsp_config.h

  Wiring: I2C SDA=11, SCL=12 | MPU6050=0x68, INA219=0x40, OLED=0x3C | BOOT=GPIO0
  Serial (115200 baud):
    F        toggle Fast demo window (W=10) vs Paper-exact window (W=30)
    C<0-5>   capture 5 live embeddings for class 0..5 (guided QLR calibration)
    T        run live QLR head retrain + uint8 reservoir buffer update now
    U        reset R_cur and head weights back to factory baseline
    I        print full gate/memory/energy/rotation status
    S        toggle raw CSV stream (for recording with serial_log.py)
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
#include "har_dsp_config.h"

// ---------------- Hardware Pins & Constants ----------------
#define PIN_SDA 11
#define PIN_SCL 12
#define PIN_BTN 0
#define MPU_ADDR 0x68
#define INA_ADDR 0x40
#define OLED_ADDR 0x3C
#define INA_SHUNT_OHM 0.1f

#define HAR_WARMUP 150
#define HAR_STEP   64
#define MAX_ROLL_W 30
#define MAX_CAP_N  30       // up to 30 live captured embeddings for guided QLR

static const float DEG2RAD_F = 0.017453292519943295f;
static const float ACC_LSB_PER_G = 8192.0f;
static const float GYR_LSB_PER_DPS = 65.5f;
static const char *SHORT_LBL[DRIFTY_CLASSES] = {
  "WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"
};

// Measured untethered battery-only energy constants (from har_drifty_bench_v2.ino)
static const float E_GRAV_FULL_MJ   = 17.69f;
static const float E_QLR_RETRAIN_MJ = 183.81f;
static const float GATE_HORIZON     = 200.0f;
static const float GATE_LAMBDA      = 0.05f;
static const float WALK_MAG_STD_TH  = 0.12f; // rotation-invariant walking guard (g)

// ---------------- Dynamic-Rotation DSP (mirrors har_dsp.h) ----------------
struct SosCh {
  const double (*sos)[6];
  const double (*zi)[2];
  double z[2][2];
  void start(double x0) { for (int s = 0; s < 2; s++) for (int k = 0; k < 2; k++) z[s][k] = zi[s][k] * x0; }
  double step(double x) {
    for (int s = 0; s < 2; s++) {
      const double *c = sos[s];
      double y = c[0] * x + z[s][0];
      z[s][0] = c[1] * x - c[4] * y + z[s][1];
      z[s][1] = c[2] * x - c[5] * y;
      x = y;
    }
    return x;
  }
};
static inline double med3(double a, double b, double c) {
  if (a > b) { double t = a; a = b; b = t; }
  if (b > c) { b = c; }
  return a > b ? a : b;
}

class DriftyDsp {
 public:
  DriftyDsp() { resetRotation(); reset(); }

  void resetRotation() {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R_cur_[i][j] = HAR_R[i][j];
  }
  void reset() {
    n_in_ = 0; n_out_ = 0; started_ = false; first_ = true;
    memset(hist_, 0, sizeof(hist_)); memset(ring_, 0, sizeof(ring_));
  }
  void leftMultiplyR(const float Rfix[3][3]) {
    double Rn[3][3];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        Rn[i][j] = Rfix[i][0]*R_cur_[0][j] + Rfix[i][1]*R_cur_[1][j] + Rfix[i][2]*R_cur_[2][j];
    memcpy(R_cur_, Rn, sizeof(R_cur_));
  }
  void getR(double out[3][3]) const { memcpy(out, R_cur_, sizeof(R_cur_)); }

  bool push(const double acc[3], const double gyr[3]) {
    double v[6];
    for (int i = 0; i < 3; i++) { v[i] = (acc[i] - HAR_CAL_OFFSET[i]) / HAR_CAL_GAIN[i]; v[3 + i] = gyr[i]; }
    memcpy(hist_[n_in_ % 3], v, sizeof(v));
    n_in_++;
    if (n_in_ < 3) return false;
    double m[6];
    for (int c = 0; c < 6; c++) m[c] = med3(hist_[0][c], hist_[1][c], hist_[2][c]);
    if (!started_) {
      for (int c = 0; c < 6; c++) { lp_[c].sos = HAR_LP20_SOS; lp_[c].zi = HAR_LP20_ZI; lp_[c].start(m[c]); }
      for (int c = 0; c < 3; c++) { gv_[c].sos = HAR_LP03_SOS; gv_[c].zi = HAR_LP03_ZI; }
      started_ = true; first_ = true;
    }
    double f[6];
    for (int c = 0; c < 6; c++) f[c] = lp_[c].step(m[c]);
    if (first_) { for (int c = 0; c < 3; c++) gv_[c].start(f[c]); first_ = false; }
    double body[3];
    for (int c = 0; c < 3; c++) { double g = gv_[c].step(f[c]); body[c] = f[c] - g; }
    double out9[9];
    for (int r = 0; r < 3; r++) {
      out9[r]     = R_cur_[r][0]*body[0] + R_cur_[r][1]*body[1] + R_cur_[r][2]*body[2];
      out9[3 + r] = R_cur_[r][0]*f[3]    + R_cur_[r][1]*f[4]    + R_cur_[r][2]*f[5];
      out9[6 + r] = R_cur_[r][0]*f[0]    + R_cur_[r][1]*f[1]    + R_cur_[r][2]*f[2];
    }
    for (int c = 0; c < 9; c++) ring_[n_out_ % DRIFTY_WIN][c] = (float)out9[c];
    n_out_++;
    return true;
  }

  bool windowReady() const {
    return n_out_ >= HAR_WARMUP + DRIFTY_WIN && ((n_out_ - HAR_WARMUP - DRIFTY_WIN) % HAR_STEP) == 0;
  }
  bool warmedUp() const { return n_out_ >= HAR_WARMUP + DRIFTY_WIN; }
  uint32_t samplesOut() const { return n_out_; }

  void fillInputAndStats(int8_t *dst, float meanG[3], float *outMagStd) const {
    double sumG[3] = {0, 0, 0}, sumM = 0, sumM2 = 0;
    for (int i = 0; i < DRIFTY_WIN; i++) {
      const float *row = ring_[(n_out_ + i) % DRIFTY_WIN];
      float ax = row[6], ay = row[7], az = row[8];
      sumG[0] += ax; sumG[1] += ay; sumG[2] += az;
      double mag = sqrt((double)ax*ax + (double)ay*ay + (double)az*az);
      sumM += mag; sumM2 += mag * mag;
      for (int c = 0; c < DRIFTY_CH; c++) {
        float xn = (row[c] - DRIFTY_MEAN[c]) / DRIFTY_STD[c];
        int q = (int)lroundf(xn / EXT_IN_SCALE) + EXT_IN_ZP;
        dst[i * DRIFTY_CH + c] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
      }
    }
    for (int k = 0; k < 3; k++) meanG[k] = (float)(sumG[k] / DRIFTY_WIN);
    double mu = sumM / DRIFTY_WIN;
    double var = (sumM2 / DRIFTY_WIN) - mu * mu;
    *outMagStd = (var > 0.0) ? (float)sqrt(var) : 0.0f;
  }

 private:
  uint32_t n_in_, n_out_;
  bool started_, first_;
  double hist_[3][6], R_cur_[3][3];
  SosCh lp_[6], gv_[3];
  float ring_[DRIFTY_WIN][DRIFTY_CH];
};

// ---------------- Global Hardware, Model & DRIFTY State ----------------
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false, inaOk = false, streaming = false;
static float inaV = 0.0f, inaMA = 0.0f, avgMA = 0.0f;
static uint32_t lastInaMs = 0, lastOledMs = 0, sampleIdx = 0, nInfer = 0, dropped = 0;
static double gyroBias[3] = {0, 0, 0};
static int page = 0;

alignas(16) static uint8_t g_arena[14 * 1024];
static tflite::MicroMutableOpResolver<7> g_resolver;
static tflite::MicroInterpreter *g_interp = nullptr;
static TfLiteTensor *g_inTensor = nullptr, *g_outTensor = nullptr;
static size_t g_arenaUsed = 0;
static SemaphoreHandle_t g_semGo, g_mtxModel;

static int8_t g_win[DRIFTY_WIN * DRIFTY_CH];
static volatile bool g_busy = false, g_done = false;
static volatile int g_pred = -1;
static volatile uint32_t g_inferUs = 0;
static float g_emb[DRIFTY_EMBED_DIM], g_probs[DRIFTY_CLASSES], g_lastDist = 0.0f;
static float g_winG[3] = {0, 0, 0}, g_winMagStd = 0.0f;

// Live trainable head + uint8 reservoir buffer + Adam state
static float g_W[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_b[DRIFTY_CLASSES];
static float g_mW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_vW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_mb[DRIFTY_CLASSES], g_vb[DRIFTY_CLASSES];
static float g_gW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_gb[DRIFTY_CLASSES];
static uint8_t g_bufQ[DRIFTY_BUF_N][DRIFTY_EMBED_DIM], g_bufY[DRIFTY_BUF_N];
static uint32_t g_classSeen[DRIFTY_CLASSES];

// Live captured guided-label buffer for Action 2 (QLR)
static uint8_t g_capQ[MAX_CAP_N][DRIFTY_EMBED_DIM], g_capY[MAX_CAP_N];
static int g_capN = 0, g_capTargetClass = -1, g_capRemaining = 0;

// Closed-loop gate state machine
enum GateState { ST_NORMAL, ST_WAIT_WALK, ST_VERIFY_UNTILT, ST_NEED_QLR };
static GateState g_state = ST_NORMAL;
static const char *STATE_NAME[4] = { "NORMAL", "DRIFT:WALK", "VERIFYING", "NEED_QLR" };
static int g_rollW = 30;                  // 30 = paper-exact, 10 = fast demo ('F')
static float g_distRing[MAX_ROLL_W];
static int g_distCnt = 0, g_distHead = 0;
static float g_distMean = 0.0f;
static uint32_t g_nUntilt = 0, g_nRetrain = 0;
static float g_adaptTotalMJ = 0.0f;
static DriftyDsp dsp;

// ---------------- I2C, MPU6050, INA219 ----------------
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

static bool mpuBegin() {
  if (!i2cPing(MPU_ADDR)) return false;
  i2cWrite(MPU_ADDR, 0x6B, 0x80); delay(100);
  i2cWrite(MPU_ADDR, 0x6B, 0x01); delay(10);
  i2cWrite(MPU_ADDR, 0x1A, 0x04); // 21 Hz DLPF
  i2cWrite(MPU_ADDR, 0x19, 19);   // 50 Hz
  i2cWrite(MPU_ADDR, 0x1B, 0x08); // +-500 dps
  i2cWrite(MPU_ADDR, 0x1C, 0x08); // +-4 g
  i2cWrite(MPU_ADDR, 0x6A, 0x04);
  i2cWrite(MPU_ADDR, 0x23, 0x78);
  i2cWrite(MPU_ADDR, 0x6A, 0x40);
  return true;
}
static void mpuFlush() { i2cWrite(MPU_ADDR, 0x6A, 0x44); }
static int mpuFifoSamples() {
  uint8_t b[2]; if (!i2cRead(MPU_ADDR, 0x72, b, 2)) return 0;
  int bytes = (b[0] << 8) | b[1];
  if (bytes >= 1000) { mpuFlush(); dropped++; return 0; }
  return bytes / 12;
}
static bool mpuReadSample(double acc[3], double gyr[3]) {
  uint8_t r[12]; if (!i2cRead(MPU_ADDR, 0x74, r, 12)) return false;
  for (int i = 0; i < 3; i++) {
    int16_t va = (int16_t)((r[2*i] << 8) | r[2*i + 1]);
    int16_t vg = (int16_t)((r[6 + 2*i] << 8) | r[7 + 2*i]);
    acc[i] = va / ACC_LSB_PER_G;
    gyr[i] = (vg / GYR_LSB_PER_DPS) * DEG2RAD_F - gyroBias[i];
  }
  return true;
}
static void gyroCalibrate() {
  for (int i = 0; i < 3; i++) gyroBias[i] = 0;
  mpuFlush(); delay(50);
  double s[3] = {0, 0, 0}, a[3], g[3]; int n = 0; uint32_t t0 = millis();
  while (n < 100 && millis() - t0 < 4000) {
    int k = mpuFifoSamples();
    while (k-- > 0 && n < 100) if (mpuReadSample(a, g)) { for (int i = 0; i < 3; i++) s[i] += g[i]; n++; }
    delay(5);
  }
  if (n > 0) for (int i = 0; i < 3; i++) gyroBias[i] = s[i] / n;
  mpuFlush();
}

static uint16_t inaRead16(uint8_t reg) {
  uint8_t b[2] = {0, 0}; i2cRead(INA_ADDR, reg, b, 2);
  return (uint16_t)((b[0] << 8) | b[1]);
}
static bool inaBegin() {
  if (!i2cPing(INA_ADDR)) return false;
  // 0x3E67 = 32V, PGA/8, 16-sample averaging (8.51 ms), continuous
  Wire.beginTransmission(INA_ADDR); Wire.write(0x00); Wire.write(0x3E); Wire.write(0x67);
  return Wire.endTransmission() == 0;
}
static void inaMeasure() {
  if (!inaOk) return;
  int16_t shunt = (int16_t)inaRead16(0x01);
  uint16_t bus  = inaRead16(0x02);
  inaMA = shunt * 0.01f / INA_SHUNT_OHM;
  inaV  = (bus >> 3) * 0.004f;
}

// ---------------- Model, Centroid, Rodrigues & Live QLR ----------------
static int inferHead(const float emb[DRIFTY_EMBED_DIM], float probs[DRIFTY_CLASSES]) {
  float logits[DRIFTY_CLASSES], maxL = -1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float s = g_b[c];
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) s += emb[d] * g_W[d][c];
    logits[c] = s; if (s > maxL) maxL = s;
  }
  float sumE = 0.0f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] = expf(logits[c] - maxL); sumE += probs[c]; }
  int best = 0;
  for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] /= sumE; if (probs[c] > probs[best]) best = c; }
  return best;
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
    float orth[3] = { (fabsf(a[0]) < 0.9f) ? 1.0f : 0.0f, (fabsf(a[0]) < 0.9f) ? 0.0f : 1.0f, 0.0f };
    float u[3] = { a[1]*orth[2] - a[2]*orth[1], a[2]*orth[0] - a[0]*orth[2], a[0]*orth[1] - a[1]*orth[0] };
    float nu = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) + 1e-12f;
    u[0] /= nu; u[1] /= nu; u[2] /= nu;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) R[i][j] = 2.0f * u[i] * u[j] - ((i == j) ? 1.0f : 0.0f);
    return;
  }
  float v[3] = { a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0] };
  float s2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + 1e-12f;
  float k = (1.0f - c) / s2;
  float K[3][3] = { {0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0} };
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      float k2 = K[i][0]*K[0][j] + K[i][1]*K[1][j] + K[i][2]*K[2][j];
      R[i][j] = ((i == j) ? 1.0f : 0.0f) + K[i][j] + k * k2;
    }
}

static void quantizeEmb(const float emb[DRIFTY_EMBED_DIM], uint8_t outQ[DRIFTY_EMBED_DIM]) {
  for (int d = 0; d < DRIFTY_EMBED_DIM; d++) {
    float v = emb[d] / DRIFTY_QMAX;
    if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
    outQ[d] = (uint8_t)(v * 255.0f + 0.5f);
  }
}

// Live class-balanced reservoir update of the 18.75 KiB uint8 replay buffer on-chip
static void reservoirAddToBuffer(const uint8_t q[DRIFTY_EMBED_DIM], uint8_t cls) {
  if (cls >= DRIFTY_CLASSES) return;
  g_classSeen[cls]++;
  uint32_t j = (uint32_t)esp_random() % g_classSeen[cls];
  if (j < 50) {
    int slot = cls * 50 + (int)j; // buffer organized as 50 slots per class
    memcpy(g_bufQ[slot], q, DRIFTY_EMBED_DIM);
    g_bufY[slot] = cls;
  }
}

static void resetFactoryState() {
  xSemaphoreTake(g_mtxModel, portMAX_DELAY);
  memcpy(g_W, DRIFTY_W0, sizeof(g_W));
  memcpy(g_b, DRIFTY_B0, sizeof(g_b));
  memcpy(g_bufQ, DRIFTY_BUF_Q, sizeof(g_bufQ));
  memcpy(g_bufY, DRIFTY_BUF_Y, sizeof(g_bufY));
  for (int c = 0; c < DRIFTY_CLASSES; c++) g_classSeen[c] = 50;
  dsp.resetRotation(); dsp.reset();
  g_capN = 0; g_capTargetClass = -1; g_capRemaining = 0;
  g_distCnt = 0; g_distHead = 0; g_distMean = 0.0f;
  g_state = ST_NORMAL;
  xSemaphoreGive(g_mtxModel);
  Serial.println("RESET,factory_baseline_restored");
}

// Live on-device QLR head retrain on uint8 buffer + captured live embeddings (measures INA219 mJ)
static void runLiveQlrRetrain() {
  if (g_capN <= 0) { Serial.println("ERR,no_captured_labels_use_C0..C5_first"); return; }
  xSemaphoreTake(g_mtxModel, portMAX_DELAY);
  memset(g_mW, 0, sizeof(g_mW)); memset(g_vW, 0, sizeof(g_vW));
  memset(g_mb, 0, sizeof(g_mb)); memset(g_vb, 0, sizeof(g_vb));

  const int newRepeat = 3;
  const int N = DRIFTY_BUF_N + newRepeat * g_capN;
  const int epochs = 25, bs = 32;
  const float lr = 3e-3f, scale = DRIFTY_QMAX / 255.0f;
  static uint16_t order[DRIFTY_BUF_N + 3 * MAX_CAP_N];
  for (int i = 0; i < N; i++) order[i] = i;
  for (int i = N - 1; i > 0; i--) {
    int j = (int)(esp_random() % (uint32_t)(i + 1));
    uint16_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
  }

  double sumI = 0, sumV = 0; int cntI = 0;
  uint32_t t0 = micros();
  int t = 0; float beta1t = 1.0f, beta2t = 1.0f;
  for (int ep = 0; ep < epochs; ep++) {
    for (int s = 0; s < N; s += bs) {
      int e = (s + bs < N) ? (s + bs) : N;
      int m = e - s;
      memset(g_gW, 0, sizeof(g_gW)); memset(g_gb, 0, sizeof(g_gb));
      for (int pos = s; pos < e; pos++) {
        int i = order[pos];
        const uint8_t *qrow = (i < DRIFTY_BUF_N) ? g_bufQ[i] : g_capQ[(i - DRIFTY_BUF_N) % g_capN];
        uint8_t yi          = (i < DRIFTY_BUF_N) ? g_bufY[i] : g_capY[(i - DRIFTY_BUF_N) % g_capN];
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
    inaMeasure(); sumI += inaMA; sumV += inaV; cntI++;
  }
  float dtMs = (micros() - t0) / 1000.0f;
  float eMJ = (cntI > 0 && sumV > 0) ? (float)((sumI / cntI) * (sumV / cntI) * dtMs / 1000.0) : E_QLR_RETRAIN_MJ;

  // Reservoir-update the uint8 buffer with the newly captured embeddings!
  for (int i = 0; i < g_capN; i++) reservoirAddToBuffer(g_capQ[i], g_capY[i]);
  int usedCap = g_capN;
  g_capN = 0;
  g_nRetrain++;
  g_adaptTotalMJ += eMJ;
  g_distCnt = 0; g_distHead = 0; g_distMean = 0.0f;
  g_state = ST_NORMAL;
  mpuFlush();
  xSemaphoreGive(g_mtxModel);

  Serial.printf("ACTION,QLR_RETRAIN,new_samples=%d,time_ms=%.1f,energy_mJ=%.2f,total_adapt_mJ=%.2f\n",
                usedCap, dtMs, eMJ, g_adaptTotalMJ);
}

// ---------------- Inference Task (Core 0) ----------------
static void inferTask(void *) {
  for (;;) {
    xSemaphoreTake(g_semGo, portMAX_DELAY);
    xSemaphoreTake(g_mtxModel, portMAX_DELAY);
    memcpy(g_inTensor->data.int8, g_win, sizeof(g_win));
    uint32_t t0 = micros();
    TfLiteStatus st = g_interp->Invoke();
    uint32_t dt = micros() - t0;
    if (st == kTfLiteOk) {
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++)
        g_emb[d] = ((int)g_outTensor->data.int8[d] - EXT_OUT_ZP) * EXT_OUT_SCALE;
      g_pred = inferHead(g_emb, g_probs);
      g_lastDist = nearestCentroidDist(g_emb);
      g_inferUs = dt;
    } else g_pred = -2;
    xSemaphoreGive(g_mtxModel);
    g_done = true;
  }
}

static bool modelBegin() {
  const tflite::Model *m = tflite::GetModel(g_extractor_model);
  if (m->version() != TFLITE_SCHEMA_VERSION) return false;
  g_resolver.AddConv2D(); g_resolver.AddExpandDims(); g_resolver.AddFullyConnected();
  g_resolver.AddMaxPool2D(); g_resolver.AddMean(); g_resolver.AddReshape();
  static tflite::MicroInterpreter interp(m, g_resolver, g_arena, sizeof(g_arena));
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) return false;
  g_inTensor = g_interp->input(0); g_outTensor = g_interp->output(0);
  g_arenaUsed = g_interp->arena_used_bytes();
  return (g_inTensor->type == kTfLiteInt8) && (g_outTensor->bytes == DRIFTY_EMBED_DIM);
}

// ---------------- Closed-Loop Gate Step ----------------
static void updateGate() {
  g_distRing[g_distHead] = g_lastDist;
  g_distHead = (g_distHead + 1) % g_rollW;
  if (g_distCnt < g_rollW) g_distCnt++;
  float s = 0;
  for (int i = 0; i < g_distCnt; i++) s += g_distRing[i];
  g_distMean = s / (float)g_distCnt;

  if (g_state == ST_NORMAL) {
    if (g_distCnt >= g_rollW && g_distMean > DRIFTY_DIST_THRESH) {
      g_state = ST_WAIT_WALK;
      Serial.printf("GATE,DRIFT_DETECTED,d_roll=%.3f,thresh=%.3f -> waiting_for_walk(mag_std>%.2f)\n",
                    g_distMean, DRIFTY_DIST_THRESH, WALK_MAG_STD_TH);
    }
  } else if (g_state == ST_WAIT_WALK) {
    // True 0-label walking-magnitude guard (refuses to un-tilt while lying down / still!)
    if (g_winMagStd > WALK_MAG_STD_TH) {
      float Rfix[3][3];
      computeGravityUntiltR(g_winG, DRIFTY_REF_G, Rfix);
      dsp.leftMultiplyR(Rfix);
      dsp.reset();
      g_nUntilt++;
      g_adaptTotalMJ += E_GRAV_FULL_MJ;
      g_distCnt = 0; g_distHead = 0; g_distMean = 0.0f;
      g_state = ST_VERIFY_UNTILT;
      Serial.printf("ACTION,GRAVITY_UNTILT,mag_std=%.3f,g_obs=(%.2f,%.2f,%.2f),est_mJ=%.2f -> VERIFYING\n",
                    g_winMagStd, g_winG[0], g_winG[1], g_winG[2], E_GRAV_FULL_MJ);
    }
  } else if (g_state == ST_VERIFY_UNTILT) {
    if (g_distCnt >= g_rollW) {
      if (g_distMean <= DRIFTY_DIST_THRESH) {
        g_state = ST_NORMAL;
        Serial.printf("GATE,UNTILT_SUCCESSED,d_roll=%.3f <= %.3f -> SKIP_QLR (saved %.1f mJ!)\n",
                      g_distMean, DRIFTY_DIST_THRESH, E_QLR_RETRAIN_MJ);
      } else {
        // Causal cost-benefit check using measured ESP32-S3 QLR energy
        float excess = g_distMean - DRIFTY_DIST_THRESH;
        float expGain = min(0.35f, max(0.0f, 0.04f * excess));
        bool worth = (expGain * GATE_HORIZON) > (GATE_LAMBDA * E_QLR_RETRAIN_MJ);
        if (worth) {
          g_state = ST_NEED_QLR;
          Serial.printf("GATE,ESCALATE_QLR,d_roll=%.3f,expGain=%.3f -> send C<0-5> then T\n",
                        g_distMean, expGain);
        } else {
          g_state = ST_NORMAL;
          Serial.printf("GATE,COST_BLOCKED_QLR,d_roll=%.3f,expGain=%.3f < bar -> IGNORE\n",
                        g_distMean, expGain);
        }
      }
    }
  }
}

// ---------------- Display & Serial ----------------
static void drawOled() {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE); oled.setTextSize(1);
  if (page == 0) {
    oled.setCursor(0, 0);  oled.printf("DRIFTY [%s]", STATE_NAME[g_state]);
    oled.setTextSize(2); oled.setCursor(0, 14);
    oled.println((g_pred >= 0) ? SHORT_LBL[g_pred] : "WARMUP");
    oled.setTextSize(1);
    oled.setCursor(0, 36); oled.printf("d=%.1f/%.1f (W=%d)", g_distMean, DRIFTY_DIST_THRESH, g_rollW);
    oled.setCursor(0, 48);
    if (g_capRemaining > 0) oled.printf("CAP %s left=%d", SHORT_LBL[g_capTargetClass], g_capRemaining);
    else if (g_state == ST_WAIT_WALK) oled.printf("Walk 3s (std=%.2f)", g_winMagStd);
    else if (g_state == ST_NEED_QLR) oled.printf("Need QLR: C0..5 + T");
    else oled.printf("%.1fV %.0fmA n=%lu", inaV, inaMA, (unsigned long)nInfer);
  } else {
    oled.setCursor(0, 0);  oled.println("DRIFTY STATS");
    oled.setCursor(0, 14); oled.printf("Untilt:%lu Retrn:%lu", (unsigned long)g_nUntilt, (unsigned long)g_nRetrain);
    oled.setCursor(0, 26); oled.printf("AdaptE: %.1f mJ", g_adaptTotalMJ);
    oled.setCursor(0, 38); oled.printf("Cap:%d/%d Arena:%uB", g_capN, MAX_CAP_N, (unsigned)g_arenaUsed);
    oled.setCursor(0, 50); oled.printf("%.2fV %.0fmA avg%.0f", inaV, inaMA, avgMA);
  }
  oled.display();
}

static void handleSerial() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'F') {
      g_rollW = (g_rollW == 30) ? 10 : 30;
      g_distCnt = 0; g_distHead = 0;
      Serial.printf("MODE,roll_window=%d\n", g_rollW);
    } else if (c == 'C') {
      int cls = Serial.parseInt();
      if (cls >= 0 && cls < DRIFTY_CLASSES) {
        g_capTargetClass = cls; g_capRemaining = 5;
        Serial.printf("CAP_START,class=%s,count=5\n", SHORT_LBL[cls]);
      }
    } else if (c == 'T') {
      runLiveQlrRetrain();
    } else if (c == 'U') {
      resetFactoryState();
    } else if (c == 'S') {
      streaming = !streaming; sampleIdx = 0; mpuFlush();
      if (streaming) Serial.println("t_ms,ax_g,ay_g,az_g,gx_rads,gy_rads,gz_rads");
    } else if (c == 'I') {
      double R[3][3]; dsp.getR(R);
      Serial.printf("INFO,state=%s,d_roll=%.3f,W=%d,untilt=%lu,retrain=%lu,adapt_mJ=%.2f,cap=%d,arena=%uB,V=%.2f,mA=%.1f\n",
                    STATE_NAME[g_state], g_distMean, g_rollW, (unsigned long)g_nUntilt,
                    (unsigned long)g_nRetrain, g_adaptTotalMJ, g_capN, (unsigned)g_arenaUsed, inaV, inaMA);
      Serial.printf("R_CUR,[%.3f,%.3f,%.3f; %.3f,%.3f,%.3f; %.3f,%.3f,%.3f]\n",
                    R[0][0],R[0][1],R[0][2], R[1][0],R[1][1],R[1][2], R[2][0],R[2][1],R[2][2]);
    }
  }
}

static void handleButton() {
  static uint32_t downMs = 0; static bool wasDown = false;
  bool down = digitalRead(PIN_BTN) == LOW;
  if (down && !wasDown) downMs = millis();
  if (!down && wasDown && millis() - downMs > 40) page = 1 - page;
  wasDown = down;
}

void setup() {
  Serial.begin(115200); delay(500);
  pinMode(PIN_BTN, INPUT_PULLUP);
  Wire.begin(PIN_SDA, PIN_SCL); Wire.setClock(400000);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  inaOk  = inaBegin();
  bool mpuOk = mpuBegin();
  g_semGo = xSemaphoreCreateBinary(); g_mtxModel = xSemaphoreCreateMutex();
  bool modelOk = modelBegin();
  resetFactoryState();

  Serial.printf("BOOT_LIVE,oled=%d,mpu=%d,ina=%d,model=%d,arena_used=%uB/%uB\n",
                oledOk, mpuOk, inaOk, modelOk, (unsigned)g_arenaUsed, (unsigned)sizeof(g_arena));
  if (!mpuOk || !modelOk) { while (true) delay(1000); }
  xTaskCreatePinnedToCore(inferTask, "infer", 16384, nullptr, 1, nullptr, 0);
  gyroCalibrate();
  inaMeasure();
}

void loop() {
  handleButton();
  handleSerial();
  int n = mpuFifoSamples();
  double a[3], g[3];
  while (n-- > 0) {
    if (mpuReadSample(a, g)) {
      if (streaming) Serial.printf("%lu,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                                   (unsigned long)(sampleIdx * 20), a[0],a[1],a[2], g[0],g[1],g[2]);
      sampleIdx++;
      if (dsp.push(a, g) && dsp.windowReady()) {
        if (!g_busy) {
          dsp.fillInputAndStats(g_win, g_winG, &g_winMagStd);
          g_busy = true;
          xSemaphoreGive(g_semGo);
        } else dropped++;
      }
    }
  }

  if (g_done) {
    g_done = false; g_busy = false;
    if (g_pred >= 0) {
      nInfer++;
      if (g_capRemaining > 0 && g_capN < MAX_CAP_N) {
        quantizeEmb(g_emb, g_capQ[g_capN]);
        g_capY[g_capN] = (uint8_t)g_capTargetClass;
        g_capN++; g_capRemaining--;
        Serial.printf("CAP,%s,captured=%d,left=%d\n", SHORT_LBL[g_capTargetClass], g_capN, g_capRemaining);
      }
      updateGate();
      if (!streaming) {
        Serial.printf("LIVE,%lu,%s,conf=%.0f%%,d=%.2f,d_roll=%.2f,std=%.2f,st=%s,%luus\n",
                      (unsigned long)millis(), SHORT_LBL[g_pred], g_probs[g_pred]*100.0f,
                      g_lastDist, g_distMean, g_winMagStd, STATE_NAME[g_state], (unsigned long)g_inferUs);
      }
    }
  }

  uint32_t now = millis();
  if (now - lastInaMs >= 200) {
    inaMeasure();
    avgMA = (avgMA == 0) ? inaMA : (0.95f * avgMA + 0.05f * inaMA);
    lastInaMs = now;
  }
  if (now - lastOledMs >= 250) { drawOled(); lastOledMs = now; }
  delay(4);
}