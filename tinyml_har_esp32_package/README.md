# TinyML HAR on the ESP32-S3 - run steps

Copy into your repo:  `firmware/har_infer/` -> `Final_year/firmware/har_infer/`,  `hardware/*.py` -> `Final_year/hardware/`.

## 1. Flash (about 15 min)
1. Arduino IDE -> Library Manager: install **Adafruit SSD1306**, **Adafruit GFX Library**, **Chirale_TensorFlowLite**.
2. Open `firmware/har_infer/har_infer.ino` (keep every file of the folder together). Board = ESP32S3 Dev Module, upload.
3. Serial Monitor 115200. Expected first line:
   `BOOT,oled=1,mpu=1,ina=1,model=1,arena_used=... B,model_size=26736 B`
4. Keep the board still for 2 s (gyro calibration), then wait ~5 s (warm-up bar). OLED shows the activity.
   - Short BOOT press = switch to power page. Hold BOOT 2 s = energy benchmark (idle vs inference, in uJ).
   - If the compile stops on a TFLM line, tell me the exact error text (I could not compile for the ESP32 in my sandbox).

## 2. Re-fit the axes for the NEW fixed mount (this decides your accuracy)
The model only knows UCI-HAR axes. Your old axis_map.json belongs to the old taped mount.
1. Strap the finished box on the waist the way you will wear it on Dec 2. Do not move it afterwards.
2. `python hardware/serial_log.py COM8 STANDING --seconds 120 --out data/s3` (same for SITTING and LAYING)
3. `python hardware/check.py ...`  (your QC script), then `cd hardware && python prep.py axes --raw data/s3 --axes axis_map.json`
4. `python tools/gen_dsp_config.py --cal hardware/accel_cal.json --axes hardware/axis_map.json --out firmware/har_infer`
5. Re-upload. (accel_cal.json is the MPU chip's own calibration - keep it unless the MPU6050 itself was replaced.)

## 3. Live test + numbers for the slides
For each activity:  `python hardware/serial_log.py COM8 WALKING --mode pred --seconds 90 --out data/live`
Then `python hardware/score_pred.py data/live` -> on-device accuracy, confusion matrix, ms per inference, mA.
Screenshot: OLED, the Serial lines, the confusion matrix, the benchmark line (BENCH,...).

## What was verified without the board
- INT8 model: 26.7 KB, estimated tensor arena ~10 KB (40 KB reserved; the BOOT line prints the real figure), 7 ops only.
- C++ preprocessing vs prep.py: identical predictions on 763 windows (hosttest/verify_dsp.py).
- Firmware: syntax-checked against stub headers only. NOT compiled with the ESP32 toolchain, NOT flashed.
