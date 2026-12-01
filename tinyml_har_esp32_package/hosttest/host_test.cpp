// Feeds a CSV (t_ms,ax,ay,az,gx,gy,gz) through HarDsp exactly as the ESP32 does.
// writes channels (one row per produced sample) and int8 windows (n x 128 x 9)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../har_infer/har_dsp.h"
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: host_test in.csv channels.csv windows.bin\n"); return 1; }
  FILE* f = fopen(argv[1], "r"); FILE* fc = fopen(argv[2], "w"); FILE* fw = fopen(argv[3], "wb");
  char line[512]; fgets(line, sizeof line, f);
  static HarDsp dsp; double a[3], g[3], t, out[9]; int nwin = 0;
  std::vector<int8_t> buf(HAR_WIN * HAR_CH);
  while (fgets(line, sizeof line, f)) {
    if (sscanf(line, "%lf,%lf,%lf,%lf,%lf,%lf,%lf", &t, &a[0], &a[1], &a[2], &g[0], &g[1], &g[2]) != 7) continue;
    if (dsp.push(a, g, out)) {
      for (int c = 0; c < 9; c++) fprintf(fc, c ? ",%.9g" : "%.9g", out[c]); fprintf(fc, "\n");
      if (dsp.windowReady()) { dsp.fillInput(buf.data()); fwrite(buf.data(), 1, buf.size(), fw); nwin++; }
    }
  }
  fprintf(stderr, "windows: %d\n", nwin);
  return 0;
}
