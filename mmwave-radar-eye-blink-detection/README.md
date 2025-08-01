# MmWave Radar Eye Blink Detection

This directory contains the final implementation of the developed real-time eye blink detection system `eye_blink_detection_real-time.py` as well as some of the Jupyter Notebooks used during its development in the `research/` directory.

For the data acquisition component required to run the real-time implementation, please refer to the `xWRL6432-adc-reader` directory on the USB drive.


## File list

| File / Directory | Description |
| :--- | :--- |
| **research/capture_files/** | |
| `eye_blink_03_60cm_blink_3s_11_30s_bin11.npz` | Example eye blink recording|
| **research/** | Contains Jupyter Notebooks used for research and development|
| `eval_range_bin_detection.ipynb` | Evaluation of the range bin detection per frame|
| `eye_blink_detection_eval.py` | Evaluation of the implementation of the eye blink detection system by using recordings as input|
| `test_preprocessing.ipynb` | Was used to develop the range bin detection part|
| `tests_on_mag_signal.ipynb` | Was used to test solutions based on magnitude signal|
| `tests_on_phase_signal.ipynb` | Was used to test solutions based on phase signal|
| `tests_on_slowtime_raw_signal.ipynb` | Was used to test solutions based on complex signal|
| **utils/** | Contains the two-pulse and three-pulse canceller which was evaluated for clutter removal|
| `preprocessing/` | |
| `__init__.py` | |
| `eye_blink_detection_real-time.py` | |