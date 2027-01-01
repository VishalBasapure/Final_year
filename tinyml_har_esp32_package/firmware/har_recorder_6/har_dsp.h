#pragma once
// har_dsp.h - streaming version of hardware/prep.py (no Arduino dependencies,
// so the same code is tested on a laptop and runs on the ESP32-S3).
//
// per sample:  calibrate -> median(3) -> low-pass 20 Hz -> gravity low-pass 0.3 Hz
//              body = acc - gravity -> rotate axes -> channels [body(3) gyro(3) total(3)]
// per window:  128 samples, step 64 (50 % overlap), first 3 s skipped (filter settling)
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "model_config.h"
#include "har_dsp_config.h"

#define HAR_WARMUP 150   // 3 s at 50 Hz, same trim as prep.py
#define HAR_STEP   64

struct SosCh {                      // 3rd-order Butterworth = 2 biquads, direct form II transposed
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

static inline double har_med3(double a, double b, double c) {
  if (a > b) { double t = a; a = b; b = t; }
  if (b > c) { b = c; }
  return a > b ? a : b;
}

class HarDsp {
 public:
  HarDsp() { reset(); }

  void reset() {
    n_in_ = 0; n_out_ = 0; started_ = false;
    memset(hist_, 0, sizeof(hist_)); memset(ring_, 0, sizeof(ring_));
  }

  // acc in g, gyr in rad/s (raw sensor axes). Returns true when a new channel vector is produced
  // (it lags the input by one sample because the median filter is centred, like medfilt in prep.py).
  bool push(const double acc[3], const double gyr[3], double out9[9]) {
    double v[6];
    for (int i = 0; i < 3; i++) { v[i] = (acc[i] - HAR_CAL_OFFSET[i]) / HAR_CAL_GAIN[i]; v[3 + i] = gyr[i]; }
    int slot = n_in_ % 3;
    memcpy(hist_[slot], v, sizeof(v));
    n_in_++;
    if (n_in_ < 3) return false;
    double m[6];
    for (int c = 0; c < 6; c++) m[c] = har_med3(hist_[0][c], hist_[1][c], hist_[2][c]);
    if (!started_) {
      for (int c = 0; c < 6; c++) { lp_[c].sos = HAR_LP20_SOS; lp_[c].zi = HAR_LP20_ZI; lp_[c].start(m[c]); }
      for (int c = 0; c < 3; c++) { gv_[c].sos = HAR_LP03_SOS; gv_[c].zi = HAR_LP03_ZI; }
      started_ = true;
      first_ = true;
    }
    double f[6];
    for (int c = 0; c < 6; c++) f[c] = lp_[c].step(m[c]);
    if (first_) { for (int c = 0; c < 3; c++) gv_[c].start(f[c]); first_ = false; }
    double body[3], g;
    for (int c = 0; c < 3; c++) { g = gv_[c].step(f[c]); body[c] = f[c] - g; }
    for (int r = 0; r < 3; r++) {
      out9[r]     = HAR_R[r][0] * body[0] + HAR_R[r][1] * body[1] + HAR_R[r][2] * body[2];
      out9[3 + r] = HAR_R[r][0] * f[3]    + HAR_R[r][1] * f[4]    + HAR_R[r][2] * f[5];
      out9[6 + r] = HAR_R[r][0] * f[0]    + HAR_R[r][1] * f[1]    + HAR_R[r][2] * f[2];
    }
    for (int c = 0; c < 9; c++) ring_[n_out_ % HAR_WIN][c] = (float)out9[c];
    n_out_++;
    return true;
  }

  bool windowReady() const {
    return n_out_ >= HAR_WARMUP + HAR_WIN && ((n_out_ - HAR_WARMUP - HAR_WIN) % HAR_STEP) == 0;
  }
  bool warmedUp() const { return n_out_ >= HAR_WARMUP + HAR_WIN; }
  uint32_t samplesOut() const { return n_out_; }

  // normalise + quantise the last 128 samples into the model input tensor (int8, [128][9])
  void fillInput(int8_t *dst) const {
    for (int i = 0; i < HAR_WIN; i++) {
      const float *row = ring_[(n_out_ + i) % HAR_WIN];
      for (int c = 0; c < HAR_CH; c++) {
        float xn = (row[c] - HAR_MEAN[c]) / HAR_STD[c];
        int q = (int)nearbyintf(xn / HAR_IN_SCALE) + HAR_IN_ZP;
        dst[i * HAR_CH + c] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
      }
    }
  }

 private:
  uint32_t n_in_, n_out_;
  bool started_, first_;
  double hist_[3][6];
  SosCh lp_[6], gv_[3];
  float ring_[HAR_WIN][HAR_CH];
};
