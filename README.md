# RealTimeDigitalTwin

A progression from offline AR/ARMA theory to live online prediction on real ECG signals from an Arduino-connected AD8232 sensor.

## Contents

| File | Description |
|------|-------------|
| `1_arma_tutorial.ipynb` | Didactic notebook: AR/ARMA theory from scratch — sine waves → multi-frequency → chirp → synthetic ECG → Lorenz attractor. Includes linear VAR and Echo State Network (nonlinear AR). |
| `2_online_ar_ecg.py` | Online AR on a **synthetic** ECG (McSharry 2003 model). RLS-updated AR(25), 20-step strided forecast, live animation with RMSE and phase portrait panels. No hardware needed. |
| `3_ecg_reader.py` | Real-time ECG **visualizer** for Arduino + AD8232. Reads raw ADC values over serial, z-scores with a rolling window, applies interactive bandpass filter, shows signal + live spectrum. |
| `4_online_ar_ecg_live.py` | Online AR prediction on **live ECG** from Arduino + AD8232. Normalised LMS AR(200), decimated to ~200 Hz, 20-step strided forecast overlaid on the rolling trace with RMSE and delay-portrait panels. |

## Hardware (files 3 & 4)

- Arduino (Uno or similar) with AD8232 ECG module
- AD8232 wired to Arduino analog pin A0; electrodes on chest/arms
- Arduino sketch: reads A0 at ~1300 Hz, prints raw ADC value over serial at 115200 baud
- Connect USB, auto-detection finds the port; or pass it explicitly:

```bash
python 4_online_ar_ecg_live.py /dev/cu.usbmodem...
```

## Requirements

```bash
pip install numpy matplotlib scipy pyserial
```

Jupyter and a `cleanenv` kernel are needed to run the tutorial notebook (`1_arma_tutorial.ipynb`).

## Quick start (no hardware)

```bash
python 2_online_ar_ecg.py
```

This runs the full online-AR demo on a generated synthetic ECG — no Arduino required.

## What is a Digital Twin here?

Each script fits a linear AR model to the ECG signal in real time and uses it to predict a short window into the future. The predicted trace is the *digital twin* of the heart's electrical activity: a low-dimensional model that tracks and anticipates the true signal. The tutorial notebook (`1_`) explains the theory; the live scripts (`3_`, `4_`) close the loop with real biosignals.
