# ThermoTrace · Thermal peak forecasting for electronics

[Русская версия](../README.md) · [Dataset attribution](../data/README.md)

ThermoTrace estimates the highest temperature in the next six infrared frames from the last seven low-resolution maps. At the nominal 60 Hz acquisition rate, the forecast covers 100 ms. A small neural regressor uses six spatial and temporal features. A separate rule always flags a measured threshold crossing, even during model warm-up.

![ThermoTrace viewer at frame 47](screen.png)

## Reproduce the demo

Download [the standalone HTML viewer](../ThermoTrace.html) and open it locally. To rebuild it from the project root, run the following commands with Python 3.11 or 3.12.

```bash
python -m pip install -r requirements.txt
python -m thermotrace --cpu i7 --run encode-flac --limit 90
python tools/build_demo.py
python -m unittest discover -s tests -v
```

Open `out/ThermoTrace.html` locally. The viewer includes all 24 recordings, two example cases and CSV import/export. The UI is in Russian. No server is required.

## Findings

| Mean absolute error (°C) | i7-8650U | i5-3337U |
|---|---:|---:|
| Persistence | 1.06 | 1.43 |
| Mean offset learned on training data | 1.21 | **0.71** |
| Positive linear trend | 0.96 | 0.97 |
| Small MLP | **0.86** | 0.77 |

Development used 19 leave-one-workload-out folds on the i7. We compared model designs using those folds, so the i7 scores are exploratory. The i5 test uses five previously unseen recordings with a fixed i7 model. Windows overlap. Only 18 of 40 eligible pre-crossing i7 windows were flagged at an illustrative 90 °C limit. Two alerts were false. No eligible i5 crossings occurred at that threshold.

Four i7 crossings followed six consecutive subthreshold frames with complete evaluation windows. The MLP alerted 17–33 ms before the crossings. A linear trend warned earlier in two cases and matched the MLP in two. These lead times exclude processing and transfer delays.

This is a software experiment on measured die temperatures, with a simulated 32 × 24 input grid. The dataset has no hardware-failure labels. Sensor capture is optional and has only been tested with a mock. Do not use this prototype for thermal protection.

Thermal measurements © 2024–2026 The Regents of the University of California, UC Riverside. Original dataset by J. Lu and S. X.-D. Tan, [MLCAD 2024](https://doi.org/10.1145/3670474.3685963). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
