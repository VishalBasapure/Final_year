/*
  har_drifty_live_v2.ino - Fix 2: Hardened Closed-Loop DRIFTY on ESP32-S3
  -----------------------------------------------------------------------
  Fixes all Review V2 firmware issues:
    - Mutable g_centroids[6][64] updated after QLR + adaptive threshold & 60-win
      cooldown after COST_BLOCKED (eliminates infinite alarm loop).
    - Auto-rollback of R_cur if Gravity_UnTilt fails to cut d_roll by >= 5%.
    - 3-consecutive-window walking gravity (std > 0.12 g & mean_mag in [0.85,1.20] g).
    - Train-fitted 2-feature Ridge gate + physical cost equation (synced with exp5 / gate_params.json):
      0.0156 + 0.0191*excess_d + 0.0210*entropy > computeGainBar() (= 0.0770 at lambda*=0.12).
    - Safer QLR capture: skips 1 transition window, requires all 6 classes before retrain
      (prevents stale centroids on uncaptured classes); auto-restores g_curThresh on return to normal.
    - Untethered battery mode: hold BOOT 2s to capture / trigger QLR without USB;
      all gate events logged to LittleFS (/live_v2.txt, send 'L' over USB to dump).

  Keep 5 files together in firmware/har_drifty_live_v2/:
    har_drifty_live_v2.ino, extractor_model_data.h/.cpp, drifty_params.h, har_dsp_config.h
  Board: ESP32S3 Dev Module | Partition: "Default 4MB with spiffs" | Serial: 115200
  Serial: C<0-5> capture 5 wins | T retrain | U factory reset | L dump flash log | X wipe log | I info | F W=10/30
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
#include "har_dsp_config.h"

#define PIN_SDA 11
#define PIN_SCL 12
#define PIN_BTN 0
#define MPU_ADDR 0x68
#define INA_ADDR 0x40
#define OLED_ADDR 0x3C
#define INA_SHUNT_OHM 0.1f
#define LIVE_LOG_PATH "/live_v2.txt"

#define HAR_WARMUP 150
#define HAR_STEP   64
#define MAX_ROLL_W 30
#define MAX_CAP_N  30

static const float DEG2RAD_F = 0.017453292519943295f;
static const float ACC_LSB_PER_G = 8192.0f;
static const float GYR_LSB_PER_DPS = 65.5f;
static const char *SHORT_LBL[DRIFTY_CLASSES] = {
  "WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"
};

// Train-fitted 2-feature Ridge gate + explicit physical cost equation (synced with exp5 / gate_params.json)
static const float RIDGE_B0       = 0.015562f;
static const float RIDGE_W_DIST   = 0.019101f;
static const float RIDGE_W_ENT    = 0.021017f;
static const float E_GRAV_INC_MJ  = 7.66f;   // measured untethered above-idle (mJ)
static const float E_QLR_INC_MJ   = 68.31f;  // measured untethered above-idle (mJ)
static const float GATE_LAMBDA    = 0.12f;   // selected strictly on 21 UCI train subjects
static const float GATE_GAMMA_LBL = 2.0f;    // 1 user label = 2.0 mJ equivalent cost
static const float GATE_N_LABELS  = 30.0f;   // 5 windows x 6 classes
static const float GATE_HORIZON   = 200.0f;  // expected future windows
static const float WALK_STD_TH    = 0.12f;
static const int   WALK_CONSEC_N  = 3;
static const int   COOLDOWN_WINS  = 60;

static inline float computeGainBar() {
  return GATE_LAMBDA * (E_QLR_INC_MJ + GATE_GAMMA_LBL * GATE_N_LABELS) / GATE_HORIZON;
}

// ---------------- Dynamic-Rotation DSP ----------------
struct SosCh {
  const double (*sos)[6]; const double (*zi)[2]; double z[2][2];
  void start(double x0) { for (int s = 0; s < 2; s++) for (int k = 0; k < 2; k++) z[s][k] = zi[s][k] * x0; }
  double step(double x) {
    for (int s = 0; s < 2; s++) {
      const double *c = sos[s];
      double y = c[0]*x + z[s][0];
      z[s][0] = c[1]*x - c[4]*y + z[s][1];
      z[s][1] = c[2]*x - c[5]*y;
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
  void resetRotation() { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R_cur_[i][j] = HAR_R[i][j]; }
  void reset() { n_in_ = 0; n_out_ = 0; started_ = false; first_ = true; memset(hist_, 0, sizeof(hist_)); memset(ring_, 0, sizeof(ring_)); }
  void getR(double out[3][3]) const { memcpy(out, R_cur_, sizeof(R_cur_)); }
  void setR(const double in[3][3]) { memcpy(R_cur_, in, sizeof(R_cur_)); }
  void leftMultiplyR(const float Rfix[3][3]) {
    double Rn[3][3];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        Rn[i][j] = Rfix[i][0]*R_cur_[0][j] + Rfix[i][1]*R_cur_[1][j] + Rfix[i][2]*R_cur_[2][j];
    memcpy(R_cur_, Rn, sizeof(R_cur_));
  }

  bool push(const double acc[3], const double gyr[3]) {
    double v[6];
    for (int i = 0; i < 3; i++) { v[i] = (acc[i] - HAR_CAL_OFFSET[i]) / HAR_CAL_GAIN[i]; v[3 + i] = gyr[i]; }
    memcpy(hist_[n_in_ % 3], v, sizeof(v)); n_in_++;
    if (n_in_ < 3) return false;
    double m[6]; for (int c = 0; c < 6; c++) m[c] = med3(hist_[0][c], hist_[1][c], hist_[2][c]);
    if (!started_) {
      for (int c = 0; c < 6; c++) { lp_[c].sos = HAR_LP20_SOS; lp_[c].zi = HAR_LP20_ZI; lp_[c].start(m[c]); }
      for (int c = 0; c < 3; c++) { gv_[c].sos = HAR_LP03_SOS; gv_[c].zi = HAR_LP03_ZI; }
      started_ = true; first_ = true;
    }
    double f[6]; for (int c = 0; c < 6; c++) f[c] = lp_[c].step(m[c]);
    if (first_) { for (int c = 0; c < 3; c++) gv_[c].start(f[c]); first_ = false; }
    double body[3]; for (int c = 0; c < 3; c++) { double g = gv_[c].step(f[c]); body[c] = f[c] - g; }
    double out9[9];
    for (int r = 0; r < 3; r++) {
      out9[r]     = R_cur_[r][0]*body[0] + R_cur_[r][1]*body[1] + R_cur_[r][2]*body[2];
      out9[3 + r] = R_cur_[r][0]*f[3]    + R_cur_[r][1]*f[4]    + R_cur_[r][2]*f[5];
      out9[6 + r] = R_cur_[r][0]*f[0]    + R_cur_[r][1]*f[1]    + R_cur_[r][2]*f[2];
    }
    for (int c = 0; c < 9; c++) ring_[n_out_ % DRIFTY_WIN][c] = (float)out9[c];
    n_out_++; return true;
  }

  bool windowReady() const {
    return n_out_ >= HAR_WARMUP + DRIFTY_WIN && ((n_out_ - HAR_WARMUP - DRIFTY_WIN) % HAR_STEP) == 0;
  }
  void fillInputAndStats(int8_t *dst, float meanG[3], float *outMagMean, float *outMagStd) const {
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
    double mu = sumM / DRIFTY_WIN, var = (sumM2 / DRIFTY_WIN) - mu * mu;
    *outMagMean = (float)mu;
    *outMagStd  = (var > 0.0) ? (float)sqrt(var) : 0.0f;
  }

 private:
  uint32_t n_in_, n_out_; bool started_, first_;
  double hist_[3][6], R_cur_[3][3]; SosCh lp_[6], gv_[3]; float ring_[DRIFTY_WIN][DRIFTY_CH];
};

// ---------------- Global State ----------------
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false, inaOk = false, fsOk = false;
static float inaV = 0, inaMA = 0, avgMA = 0;
static uint32_t lastInaMs = 0, lastOledMs = 0, nInfer = 0, dropped = 0;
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
static float g_emb[DRIFTY_EMBED_DIM], g_probs[DRIFTY_CLASSES], g_lastDist = 0, g_lastEnt = 0;
static float g_winG[3] = {0,0,0}, g_winMagMean = 0, g_winMagStd = 0;

// Mutable RAM head, centroids, uint8 buffer & Adam
static float g_W[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_b[DRIFTY_CLASSES];
static float g_centroids[DRIFTY_CLASSES][DRIFTY_EMBED_DIM]; // MUTABLE: updated after QLR!
static float g_mW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_vW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES];
static float g_mb[DRIFTY_CLASSES], g_vb[DRIFTY_CLASSES];
static float g_gW[DRIFTY_EMBED_DIM][DRIFTY_CLASSES], g_gb[DRIFTY_CLASSES];
static uint8_t g_bufQ[DRIFTY_BUF_N][DRIFTY_EMBED_DIM], g_bufY[DRIFTY_BUF_N];
static uint32_t g_classSeen[DRIFTY_CLASSES];

// Guided capture (skips 1 transition window, tracks distinct classes)
static uint8_t g_capQ[MAX_CAP_N][DRIFTY_EMBED_DIM], g_capY[MAX_CAP_N];
static int g_capN = 0, g_capTargetClass = -1, g_capRemaining = 0, g_capSkip = 0;
static int g_btnGuideClass = 0; // untethered BOOT long-press cycles classes 0..5 then retrains

// Gate state machine (anti-loop + rollback + 3-window walking gravity)
enum GateState { ST_NORMAL, ST_WAIT_WALK, ST_VERIFY_UNTILT, ST_NEED_QLR };
static GateState g_state = ST_NORMAL;
static const char *STATE_NAME[4] = { "NORMAL", "DRIFT:WALK", "VERIFYING", "NEED_QLR" };
static int g_rollW = 30, g_distCnt = 0, g_distHead = 0, g_cooldown = 0;
static float g_distRing[MAX_ROLL_W], g_entRing[MAX_ROLL_W];
static float g_distMean = 0, g_entMean = 0, g_curThresh = DRIFTY_DIST_THRESH;
static float g_dBeforeUntilt = 0;
static double g_Rprev[3][3];
static int g_walkStreak = 0;
static float g_walkGsum[3] = {0, 0, 0};
static uint32_t g_nUntilt = 0, g_nRollback = 0, g_nRetrain = 0;
static float g_adaptIncMJ = 0.0f;
static DriftyDsp dsp;

static void appendLog(const String &line) {
  Serial.println(line);
  if (!fsOk) return;
  File f = LittleFS.open(LIVE_LOG_PATH, "a");
  if (f) { f.println(line); f.close(); }
}

// ---------------- I2C, MPU6050, INA219 ----------------
static bool i2cWrite(uint8_t a, uint8_t reg, uint8_t v) {
  Wire.beginTransmission(a); Wire.write(reg); Wire.write(v); return Wire.endTransmission() == 0;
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
  i2cWrite(MPU_ADDR, 0x6B, 0x80); delay(100); i2cWrite(MPU_ADDR, 0x6B, 0x01); delay(10);
  i2cWrite(MPU_ADDR, 0x1A, 0x04); i2cWrite(MPU_ADDR, 0x19, 19);
  i2cWrite(MPU_ADDR, 0x1B, 0x08); i2cWrite(MPU_ADDR, 0x1C, 0x08);
  i2cWrite(MPU_ADDR, 0x6A, 0x04); i2cWrite(MPU_ADDR, 0x23, 0x78); i2cWrite(MPU_ADDR, 0x6A, 0x40);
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
    acc[i] = (int16_t)((r[2*i] << 8) | r[2*i + 1]) / ACC_LSB_PER_G;
    gyr[i] = ((int16_t)((r[6 + 2*i] << 8) | r[7 + 2*i]) / GYR_LSB_PER_DPS) * DEG2RAD_F - gyroBias[i];
  }
  return true;
}
static void gyroCalibrate() {
  for (int i = 0; i < 3; i++) gyroBias[i] = 0;
  mpuFlush(); delay(50);
  double s[3] = {0,0,0}, a[3], g[3]; int n = 0; uint32_t t0 = millis();
  while (n < 100 && millis() - t0 < 4000) {
    int k = mpuFifoSamples();
    while (k-- > 0 && n < 100) if (mpuReadSample(a, g)) { for (int i = 0; i < 3; i++) s[i] += g[i]; n++; }
    delay(5);
  }
  if (n > 0) for (int i = 0; i < 3; i++) gyroBias[i] = s[i] / n;
  mpuFlush();
}
static uint16_t inaRead16(uint8_t reg) { uint8_t b[2]={0,0}; i2cRead(INA_ADDR, reg, b, 2); return (b[0]<<8)|b[1]; }
static bool inaBegin() {
  if (!i2cPing(INA_ADDR)) return false;
  Wire.beginTransmission(INA_ADDR); Wire.write(0x00); Wire.write(0x3E); Wire.write(0x67); // 16-sample avg (8.51 ms)
  return Wire.endTransmission() == 0;
}
static void inaMeasure() {
  if (!inaOk) return;
  inaMA = (int16_t)inaRead16(0x01) * 0.01f / INA_SHUNT_OHM;
  inaV  = (inaRead16(0x02) >> 3) * 0.004f;
}

// ---------------- Model, Centroids, Rodrigues & Live QLR ----------------
static int inferHead(const float emb[DRIFTY_EMBED_DIM], float probs[DRIFTY_CLASSES]) {
  float logits[DRIFTY_CLASSES], maxL = -1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float s = g_b[c]; for (int d = 0; d < DRIFTY_EMBED_DIM; d++) s += emb[d] * g_W[d][c];
    logits[c] = s; if (s > maxL) maxL = s;
  }
  float sumE = 0; for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] = expf(logits[c] - maxL); sumE += probs[c]; }
  int best = 0; for (int c = 0; c < DRIFTY_CLASSES; c++) { probs[c] /= sumE; if (probs[c] > probs[best]) best = c; }
  return best;
}
static float normEntropy(const float probs[DRIFTY_CLASSES]) {
  float h = 0; for (int c = 0; c < DRIFTY_CLASSES; c++) { float p = max(probs[c], 1e-7f); h -= p * logf(p); }
  return h / logf((float)DRIFTY_CLASSES);
}
static float nearestCentroidDist(const float emb[DRIFTY_EMBED_DIM]) {
  float bestD2 = 1e30f;
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    float d2 = 0;
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) { float diff = emb[d] - g_centroids[c][d]; d2 += diff * diff; }
    if (d2 < bestD2) bestD2 = d2;
  }
  return sqrtf(bestD2);
}
static void computeGravityUntiltR(const float obs_g[3], const float ref_g[3], float R[3][3]) {
  float na = sqrtf(obs_g[0]*obs_g[0]+obs_g[1]*obs_g[1]+obs_g[2]*obs_g[2]) + 1e-12f;
  float nb = sqrtf(ref_g[0]*ref_g[0]+ref_g[1]*ref_g[1]+ref_g[2]*ref_g[2]) + 1e-12f;
  float a[3]={obs_g[0]/na,obs_g[1]/na,obs_g[2]/na}, b[3]={ref_g[0]/nb,ref_g[1]/nb,ref_g[2]/nb};
  float c = a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  if (c > 0.999999f) { for (int i=0;i<3;i++) for (int j=0;j<3;j++) R[i][j]=(i==j)?1:0; return; }
  if (c < -0.999f) {
    float orth[3]={(fabsf(a[0])<0.9f)?1.0f:0.0f,(fabsf(a[0])<0.9f)?0.0f:1.0f,0.0f};
    float u[3]={a[1]*orth[2]-a[2]*orth[1],a[2]*orth[0]-a[0]*orth[2],a[0]*orth[1]-a[1]*orth[0]};
    float nu=sqrtf(u[0]*u[0]+u[1]*u[1]+u[2]*u[2])+1e-12f; u[0]/=nu; u[1]/=nu; u[2]/=nu;
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) R[i][j]=2.0f*u[i]*u[j]-((i==j)?1.0f:0.0f);
    return;
  }
  float v[3]={a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
  float k = (1.0f - c) / (v[0]*v[0]+v[1]*v[1]+v[2]*v[2] + 1e-12f);
  float K[3][3]={{0,-v[2],v[1]},{v[2],0,-v[0]},{-v[1],v[0],0}};
  for (int i=0;i<3;i++) for (int j=0;j<3;j++)
    R[i][j]=((i==j)?1.0f:0.0f)+K[i][j]+k*(K[i][0]*K[0][j]+K[i][1]*K[1][j]+K[i][2]*K[2][j]);
}
static void quantizeEmb(const float emb[DRIFTY_EMBED_DIM], uint8_t outQ[DRIFTY_EMBED_DIM]) {
  for (int d = 0; d < DRIFTY_EMBED_DIM; d++) {
    float v = emb[d] / DRIFTY_QMAX; if (v < 0) v = 0; else if (v > 1) v = 1;
    outQ[d] = (uint8_t)(v * 255.0f + 0.5f);
  }
}
static void reservoirAddToBuffer(const uint8_t q[DRIFTY_EMBED_DIM], uint8_t cls) {
  if (cls >= DRIFTY_CLASSES) return;
  g_classSeen[cls]++;
  uint32_t j = (uint32_t)esp_random() % g_classSeen[cls];
  if (j < 50) { memcpy(g_bufQ[cls * 50 + (int)j], q, DRIFTY_EMBED_DIM); g_bufY[cls * 50 + (int)j] = cls; }
}
static int countCapturedClasses() {
  bool seen[DRIFTY_CLASSES] = {false}; int cnt = 0;
  for (int i = 0; i < g_capN; i++) if (g_capY[i] < DRIFTY_CLASSES && !seen[g_capY[i]]) { seen[g_capY[i]] = true; cnt++; }
  return cnt;
}
static void clearRoll() { g_distCnt = 0; g_distHead = 0; g_distMean = 0; g_entMean = 0; }

static void resetFactoryState() {
  xSemaphoreTake(g_mtxModel, portMAX_DELAY);
  memcpy(g_W, DRIFTY_W0, sizeof(g_W)); memcpy(g_b, DRIFTY_B0, sizeof(g_b));
  memcpy(g_centroids, DRIFTY_CENTROIDS, sizeof(g_centroids));
  memcpy(g_bufQ, DRIFTY_BUF_Q, sizeof(g_bufQ)); memcpy(g_bufY, DRIFTY_BUF_Y, sizeof(g_bufY));
  for (int c = 0; c < DRIFTY_CLASSES; c++) g_classSeen[c] = 50;
  dsp.resetRotation(); dsp.reset();
  g_capN = 0; g_capTargetClass = -1; g_capRemaining = 0; g_capSkip = 0; g_btnGuideClass = 0;
  g_curThresh = DRIFTY_DIST_THRESH; g_cooldown = 0; g_walkStreak = 0;
  clearRoll(); g_state = ST_NORMAL;
  xSemaphoreGive(g_mtxModel);
  appendLog("RESET,factory_baseline_restored");
}

static void runLiveQlrRetrain() {
  int nCls = countCapturedClasses();
  if (nCls < DRIFTY_CLASSES) {
    char emsg[96];
    snprintf(emsg, sizeof(emsg), "ERR,need_all_%d_classes_captured_got_%d_(prevents_stale_centroids)", DRIFTY_CLASSES, nCls);
    appendLog(emsg);
    return;
  }
  xSemaphoreTake(g_mtxModel, portMAX_DELAY);

  // Measure BEFORE-adaptation accuracy on captured live batch
  const float scale = DRIFTY_QMAX / 255.0f;
  int corBefore = 0;
  for (int i = 0; i < g_capN; i++) {
    float x[DRIFTY_EMBED_DIM], pr[DRIFTY_CLASSES];
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) x[d] = g_capQ[i][d] * scale;
    if (inferHead(x, pr) == g_capY[i]) corBefore++;
  }

  memset(g_mW, 0, sizeof(g_mW)); memset(g_vW, 0, sizeof(g_vW));
  memset(g_mb, 0, sizeof(g_mb)); memset(g_vb, 0, sizeof(g_vb));
  const int N = DRIFTY_BUF_N + 3 * g_capN;
  static uint16_t order[DRIFTY_BUF_N + 3 * MAX_CAP_N];
  for (int i = 0; i < N; i++) order[i] = i;
  for (int i = N - 1; i > 0; i--) {
    int j = (int)(esp_random() % (uint32_t)(i + 1)); uint16_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
  }

  uint32_t t0 = micros();
  int t = 0; float beta1t = 1.0f, beta2t = 1.0f;
  for (int ep = 0; ep < 25; ep++) {
    for (int s = 0; s < N; s += 32) {
      int e = (s + 32 < N) ? (s + 32) : N, m = e - s;
      memset(g_gW, 0, sizeof(g_gW)); memset(g_gb, 0, sizeof(g_gb));
      for (int pos = s; pos < e; pos++) {
        int i = order[pos];
        const uint8_t *qrow = (i < DRIFTY_BUF_N) ? g_bufQ[i] : g_capQ[(i - DRIFTY_BUF_N) % g_capN];
        uint8_t yi          = (i < DRIFTY_BUF_N) ? g_bufY[i] : g_capY[(i - DRIFTY_BUF_N) % g_capN];
        float x[DRIFTY_EMBED_DIM], pr[DRIFTY_CLASSES];
        for (int d = 0; d < DRIFTY_EMBED_DIM; d++) x[d] = qrow[d] * scale;
        inferHead(x, pr);
        for (int c = 0; c < DRIFTY_CLASSES; c++) {
          float g = (pr[c] - ((c == yi) ? 1.0f : 0.0f)) / (float)m;
          g_gb[c] += g; for (int d = 0; d < DRIFTY_EMBED_DIM; d++) g_gW[d][c] += x[d] * g;
        }
      }
      t++; beta1t *= 0.9f; beta2t *= 0.999f; float bc1 = 1 - beta1t, bc2 = 1 - beta2t;
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++) for (int c = 0; c < DRIFTY_CLASSES; c++) {
        float gr = g_gW[d][c];
        g_mW[d][c] = 0.9f*g_mW[d][c] + 0.1f*gr; g_vW[d][c] = 0.999f*g_vW[d][c] + 0.001f*gr*gr;
        g_W[d][c] -= 3e-3f * (g_mW[d][c] / bc1) / (sqrtf(g_vW[d][c] / bc2) + 1e-8f);
      }
      for (int c = 0; c < DRIFTY_CLASSES; c++) {
        float gr = g_gb[c];
        g_mb[c] = 0.9f*g_mb[c] + 0.1f*gr; g_vb[c] = 0.999f*g_vb[c] + 0.001f*gr*gr;
        g_b[c] -= 3e-3f * (g_mb[c] / bc1) / (sqrtf(g_vb[c] / bc2) + 1e-8f);
      }
    }
  }
  float dtMs = (micros() - t0) / 1000.0f;

  // Measure AFTER-adaptation accuracy on captured live batch & UPDATE CENTROIDS (fixes 3.1 loop!)
  int corAfter = 0;
  float cSum[DRIFTY_CLASSES][DRIFTY_EMBED_DIM] = {{0}}; int cCnt[DRIFTY_CLASSES] = {0};
  for (int i = 0; i < g_capN; i++) {
    float x[DRIFTY_EMBED_DIM], pr[DRIFTY_CLASSES];
    for (int d = 0; d < DRIFTY_EMBED_DIM; d++) { x[d] = g_capQ[i][d] * scale; cSum[g_capY[i]][d] += x[d]; }
    cCnt[g_capY[i]]++;
    if (inferHead(x, pr) == g_capY[i]) corAfter++;
    reservoirAddToBuffer(g_capQ[i], g_capY[i]);
  }
  for (int c = 0; c < DRIFTY_CLASSES; c++) {
    if (cCnt[c] > 0) for (int d = 0; d < DRIFTY_EMBED_DIM; d++) g_centroids[c][d] = cSum[c][d] / cCnt[c];
  }

  int usedCap = g_capN; g_capN = 0; g_btnGuideClass = 0;
  g_nRetrain++; g_adaptIncMJ += E_QLR_INC_MJ;
  g_curThresh = DRIFTY_DIST_THRESH; g_cooldown = COOLDOWN_WINS;
  clearRoll(); g_state = ST_NORMAL; mpuFlush();
  xSemaphoreGive(g_mtxModel);

  char msg[160];
  snprintf(msg, sizeof(msg),
           "ACTION,QLR_RETRAIN,n=%d,cls=%d,time_ms=%.1f,cap_acc=%.0f%%->%.0f%%,centroids_updated=1,inc_mJ=%.2f",
           usedCap, nCls, dtMs, 100.0f*corBefore/usedCap, 100.0f*corAfter/usedCap, g_adaptIncMJ);
  appendLog(msg);
}

static void inferTask(void *) {
  for (;;) {
    xSemaphoreTake(g_semGo, portMAX_DELAY);
    xSemaphoreTake(g_mtxModel, portMAX_DELAY);
    memcpy(g_inTensor->data.int8, g_win, sizeof(g_win));
    uint32_t t0 = micros();
    TfLiteStatus st = g_interp->Invoke();
    uint32_t dt = micros() - t0;
    if (st == kTfLiteOk) {
      for (int d = 0; d < DRIFTY_EMBED_DIM; d++) g_emb[d] = ((int)g_outTensor->data.int8[d] - EXT_OUT_ZP) * EXT_OUT_SCALE;
      g_pred = inferHead(g_emb, g_probs);
      g_lastDist = nearestCentroidDist(g_emb);
      g_lastEnt  = normEntropy(g_probs);
      g_inferUs  = dt;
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

// ---------------- Hardened Closed-Loop Gate (Anti-Loop + Rollback + 3-Win Walk) ----------------
static void updateGate() {
  if (g_cooldown > 0) { g_cooldown--; return; }
  g_distRing[g_distHead] = g_lastDist;
  g_entRing[g_distHead]  = g_lastEnt;
  g_distHead = (g_distHead + 1) % g_rollW;
  if (g_distCnt < g_rollW) g_distCnt++;
  float sd = 0, se = 0;
  for (int i = 0; i < g_distCnt; i++) { sd += g_distRing[i]; se += g_entRing[i]; }
  g_distMean = sd / g_distCnt; g_entMean = se / g_distCnt;

  char msg[160];
  if (g_state == ST_NORMAL) {
    // Auto-restore normal threshold if signal returns cleanly below baseline (fixes Review 3.5 stuck-threshold bug!)
    if (g_distCnt >= g_rollW && g_curThresh > DRIFTY_DIST_THRESH && g_distMean < DRIFTY_DIST_THRESH) {
      g_curThresh = DRIFTY_DIST_THRESH;
      snprintf(msg, sizeof(msg), "GATE,THRESH_RESTORED,d_roll=%.3f < %.3f -> thresh=%.3f", g_distMean, DRIFTY_DIST_THRESH, g_curThresh);
      appendLog(msg);
    }
    if (g_distCnt >= g_rollW && g_distMean > g_curThresh) {
      g_dBeforeUntilt = g_distMean;
      g_walkStreak = 0; g_walkGsum[0] = g_walkGsum[1] = g_walkGsum[2] = 0;
      g_state = ST_WAIT_WALK;
      snprintf(msg, sizeof(msg), "GATE,DRIFT_DETECTED,d_roll=%.3f,thresh=%.3f -> WAIT_3_WALK_WINS", g_distMean, g_curThresh);
      appendLog(msg);
    }
  } else if (g_state == ST_WAIT_WALK) {
    bool isWalk = (g_winMagStd > WALK_STD_TH) && (g_winMagMean >= 0.85f) && (g_winMagMean <= 1.20f);
    if (isWalk) {
      g_walkStreak++;
      for (int k = 0; k < 3; k++) g_walkGsum[k] += g_winG[k];
      if (g_walkStreak >= WALK_CONSEC_N) {
        float gAvg[3] = { g_walkGsum[0]/WALK_CONSEC_N, g_walkGsum[1]/WALK_CONSEC_N, g_walkGsum[2]/WALK_CONSEC_N };
        float Rfix[3][3];
        dsp.getR(g_Rprev); // save for rollback!
        computeGravityUntiltR(gAvg, DRIFTY_REF_G, Rfix);
        dsp.leftMultiplyR(Rfix); dsp.reset();
        g_nUntilt++; g_adaptIncMJ += E_GRAV_INC_MJ;
        clearRoll(); g_state = ST_VERIFY_UNTILT;
        snprintf(msg, sizeof(msg), "ACTION,GRAVITY_UNTILT_3WIN,g=(%.2f,%.2f,%.2f),inc_mJ=%.2f -> VERIFYING",
                 gAvg[0], gAvg[1], gAvg[2], g_adaptIncMJ);
        appendLog(msg);
      }
    } else {
      g_walkStreak = 0; g_walkGsum[0] = g_walkGsum[1] = g_walkGsum[2] = 0;
    }
  } else if (g_state == ST_VERIFY_UNTILT) {
    if (g_distCnt >= g_rollW) {
      // Auto-rollback if un-tilt failed to lower centroid distance by >= 5%
      bool didRollback = (g_distMean >= 0.95f * g_dBeforeUntilt);
      if (didRollback) {
        dsp.setR(g_Rprev); dsp.reset(); g_nRollback++;
        snprintf(msg, sizeof(msg), "ACTION,ROLLBACK_R,d_after=%.3f >= 0.95*%.3f -> restored_Rprev", g_distMean, g_dBeforeUntilt);
        appendLog(msg);
      }
      float dPost = didRollback ? g_dBeforeUntilt : g_distMean;
      if (dPost <= DRIFTY_DIST_THRESH) {
        g_curThresh = DRIFTY_DIST_THRESH; clearRoll(); g_state = ST_NORMAL;
        snprintf(msg, sizeof(msg), "GATE,UNTILT_SUCCEEDED,d_post=%.3f <= %.3f -> SKIP_QLR", dPost, DRIFTY_DIST_THRESH);
        appendLog(msg);
      } else {
        float excess = max(0.0f, dPost - DRIFTY_DIST_THRESH);
        float predGain = RIDGE_B0 + RIDGE_W_DIST * excess + RIDGE_W_ENT * g_entMean;
        float gainBar = computeGainBar();
        if (predGain > gainBar) {
          g_state = ST_NEED_QLR;
          snprintf(msg, sizeof(msg), "GATE,ESCALATE_QLR,d=%.3f,ent=%.3f,predGain=%.4f>%.4f -> HOLD_BOOT_OR_C0..5",
                   dPost, g_entMean, predGain, gainBar);
          appendLog(msg);
        } else {
          // Anti-loop fix: clear history + raise adaptive threshold + 60-window cooldown
          g_curThresh = dPost + 1.0f;
          g_cooldown = COOLDOWN_WINS;
          clearRoll(); g_state = ST_NORMAL;
          snprintf(msg, sizeof(msg), "GATE,COST_BLOCKED,d=%.3f,predGain=%.4f<=%.4f -> new_thresh=%.2f,cd=%d",
                   dPost, predGain, gainBar, g_curThresh, g_cooldown);
          appendLog(msg);
        }
      }
    }
  }
}

static void drawOled() {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE); oled.setTextSize(1);
  if (page == 0) {
    oled.setCursor(0, 0);  oled.printf("DRIFTY2 [%s]", STATE_NAME[g_state]);
    oled.setTextSize(2); oled.setCursor(0, 14);
    oled.println((g_pred >= 0) ? SHORT_LBL[g_pred] : "WARMUP");
    oled.setTextSize(1);
    oled.setCursor(0, 36); oled.printf("d=%.1f/%.1f cd=%d", g_distMean, g_curThresh, g_cooldown);
    oled.setCursor(0, 48);
    if (g_capRemaining > 0) oled.printf("CAP %s (%d)", SHORT_LBL[g_capTargetClass], g_capRemaining);
    else if (g_state == ST_WAIT_WALK) oled.printf("Walk %d/3 std=%.2f", g_walkStreak, g_winMagStd);
    else if (g_state == ST_NEED_QLR) {
      if (g_btnGuideClass < DRIFTY_CLASSES) oled.printf("HoldBOOT:%s", SHORT_LBL[g_btnGuideClass]);
      else oled.print("HoldBOOT:RETRAIN");
    }
    else oled.printf("%.1fV %.0fmA n=%lu", inaV, inaMA, (unsigned long)nInfer);
  } else {
    oled.setCursor(0, 0);  oled.println("DRIFTY v2 STATS");
    oled.setCursor(0, 14); oled.printf("Unt:%lu Rbk:%lu Ret:%lu", (unsigned long)g_nUntilt, (unsigned long)g_nRollback, (unsigned long)g_nRetrain);
    oled.setCursor(0, 26); oled.printf("IncE:%.1fmJ Drop:%lu", g_adaptIncMJ, (unsigned long)dropped);
    oled.setCursor(0, 38); oled.printf("Cap:%d (%d cls)", g_capN, countCapturedClasses());
    oled.setCursor(0, 50); oled.printf("Arena:%u/%u B", (unsigned)g_arenaUsed, (unsigned)sizeof(g_arena));
  }
  oled.display();
}

static void startCapture(int cls) {
  if (cls < 0 || cls >= DRIFTY_CLASSES) return;
  g_capTargetClass = cls; g_capRemaining = 5; g_capSkip = 1; // skip 1 transition window!
  char msg[80]; snprintf(msg, sizeof(msg), "CAP_START,class=%s,count=5,skip=1", SHORT_LBL[cls]);
  appendLog(msg);
}

static void handleSerial() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'F') { g_rollW = (g_rollW == 30) ? 10 : 30; clearRoll(); Serial.printf("MODE,W=%d\n", g_rollW); }
    else if (c == 'C') startCapture(Serial.parseInt());
    else if (c == 'T') runLiveQlrRetrain();
    else if (c == 'U') resetFactoryState();
    else if (c == 'L') {
      if (fsOk && LittleFS.exists(LIVE_LOG_PATH)) {
        File f = LittleFS.open(LIVE_LOG_PATH, "r");
        Serial.println("--- BEGIN LIVE_V2 LOG ---");
        while (f.available()) Serial.write(f.read());
        f.close(); Serial.println("--- END LIVE_V2 LOG ---");
      } else Serial.println("NO_LIVE_LOG");
    } else if (c == 'X') { if (fsOk) LittleFS.remove(LIVE_LOG_PATH); Serial.println("LOG_WIPED"); }
    else if (c == 'I') {
      Serial.printf("INFO,st=%s,d=%.2f,th=%.2f,cd=%d,W=%d,unt=%lu,rbk=%lu,ret=%lu,inc_mJ=%.2f,drop=%lu,cap=%d(%dcls),arena=%u/%uB\n",
                    STATE_NAME[g_state], g_distMean, g_curThresh, g_cooldown, g_rollW,
                    (unsigned long)g_nUntilt, (unsigned long)g_nRollback, (unsigned long)g_nRetrain,
                    g_adaptIncMJ, (unsigned long)dropped, g_capN, countCapturedClasses(),
                    (unsigned)g_arenaUsed, (unsigned)sizeof(g_arena));
    }
  }
}

static void handleButton() {
  static uint32_t downMs = 0; static bool wasDown = false, longDone = false;
  bool down = digitalRead(PIN_BTN) == LOW;
  if (down && !wasDown) { downMs = millis(); longDone = false; }
  // Hold BOOT 2s = untethered battery capture/retrain (no USB needed!)
  if (down && !longDone && millis() - downMs > 2000) {
    longDone = true;
    if (g_capRemaining > 0) {
      // Wait for current 5-window class capture to finish before advancing
    } else if (countCapturedClasses() >= DRIFTY_CLASSES) {
      runLiveQlrRetrain();
    } else if (g_btnGuideClass < DRIFTY_CLASSES) {
      startCapture(g_btnGuideClass);
      g_btnGuideClass++;
    }
  }
  if (!down && wasDown && !longDone && millis() - downMs > 40) page = 1 - page;
  wasDown = down;
}

void setup() {
  Serial.begin(115200); delay(500);
  pinMode(PIN_BTN, INPUT_PULLUP);
  Wire.begin(PIN_SDA, PIN_SCL); Wire.setClock(400000);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  inaOk  = inaBegin();
  fsOk   = LittleFS.begin(true);
  bool mpuOk = mpuBegin();
  g_semGo = xSemaphoreCreateBinary(); g_mtxModel = xSemaphoreCreateMutex();
  bool modelOk = modelBegin();
  resetFactoryState();
  if (!mpuOk || !modelOk) { while (true) delay(1000); }
  xTaskCreatePinnedToCore(inferTask, "infer", 16384, nullptr, 1, nullptr, 0);
  gyroCalibrate(); inaMeasure();
}

void loop() {
  handleButton(); handleSerial();
  int n = mpuFifoSamples(); double a[3], g[3];
  while (n-- > 0) {
    if (mpuReadSample(a, g) && dsp.push(a, g) && dsp.windowReady()) {
      if (!g_busy) { dsp.fillInputAndStats(g_win, g_winG, &g_winMagMean, &g_winMagStd); g_busy = true; xSemaphoreGive(g_semGo); }
      else dropped++;
    }
  }
  if (g_done) {
    g_done = false; g_busy = false;
    if (g_pred >= 0) {
      nInfer++;
      if (g_capRemaining > 0 && g_capN < MAX_CAP_N) {
        if (g_capSkip > 0) { g_capSkip--; }
        else {
          quantizeEmb(g_emb, g_capQ[g_capN]); g_capY[g_capN] = (uint8_t)g_capTargetClass;
          g_capN++; g_capRemaining--;
          Serial.printf("CAP,%s,n=%d,left=%d\n", SHORT_LBL[g_capTargetClass], g_capN, g_capRemaining);
        }
      }
      updateGate();
      Serial.printf("LIVE,%lu,%s,d=%.2f,dr=%.2f,ent=%.2f,std=%.2f,st=%s\n",
                    (unsigned long)millis(), SHORT_LBL[g_pred], g_lastDist, g_distMean, g_lastEnt, g_winMagStd, STATE_NAME[g_state]);
    }
  }
  uint32_t now = millis();
  if (now - lastInaMs >= 200) { inaMeasure(); avgMA = avgMA ? (0.95f*avgMA + 0.05f*inaMA) : inaMA; lastInaMs = now; }
  if (now - lastOledMs >= 250) { drawOled(); lastOledMs = now; }
  delay(4);
}