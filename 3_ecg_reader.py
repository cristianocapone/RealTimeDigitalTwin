#!/usr/bin/env python3
"""
AD8232 ECG Real-Time Visualizer
Reads raw ADC values from Arduino, z-scores with a 5-second rolling window,
applies an interactive bandpass filter, and shows signal + live spectrum.

Usage:
    python3 ecg_reader.py              # auto-detect port
    python3 ecg_reader.py /dev/ttyUSB0
"""

import sys
import time
import threading
import argparse
import collections

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider
from scipy.signal import butter, sosfilt
import serial
import serial.tools.list_ports


# ── Config ────────────────────────────────────────────────────────────────────
BAUD_RATE   = 115200
SAMPLE_RATE = 300         # Hz — sized for ~5 s buffer at actual Arduino rate
WINDOW_SEC  = 5           # seconds of history displayed + used for stats
BUF_SIZE    = SAMPLE_RATE * WINDOW_SEC
VREF        = 3.3
ADC_BITS    = 10

F_LOW_INIT  = 6.0    # Hz — default low-cut
F_HIGH_INIT = 15.0   # Hz — default high-cut


# ── Auto-detect port ──────────────────────────────────────────────────────────
def find_arduino_port():
    keywords = ["arduino", "uno", "ch340", "cp210", "ftdi", "acm", "usbserial"]
    for p in serial.tools.list_ports.comports():
        desc = (p.description + (p.manufacturer or "") + p.device).lower()
        if any(k in desc for k in keywords):
            return p.device
    ports = serial.tools.list_ports.comports()
    return ports[0].device if ports else None


# ── Thread-safe buffer ────────────────────────────────────────────────────────
class ECGBuffer:
    def __init__(self, maxlen):
        self.data         = collections.deque([0.0] * maxlen, maxlen=maxlen)
        self.leads_off    = False
        self.lock         = threading.Lock()
        self.sample_count = 0
        self.start_time   = time.time()

    def push(self, value):
        with self.lock:
            self.data.append(value)
            self.sample_count += 1

    def set_leads_off(self, state):
        with self.lock:
            self.leads_off = state

    def snapshot(self):
        with self.lock:
            return list(self.data), self.leads_off, self.sample_count

    def effective_fs(self):
        elapsed = time.time() - self.start_time
        return self.sample_count / elapsed if elapsed > 0 else 0


# ── Serial reader thread ──────────────────────────────────────────────────────
def serial_reader(port, buf: ECGBuffer, stop_event: threading.Event):
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=1)
        print(f"[serial] connected on {port} @ {BAUD_RATE} baud")
    except serial.SerialException as e:
        print(f"[error] cannot open {port}: {e}")
        stop_event.set()
        return

    time.sleep(2.0)   # let Arduino finish DTR-reset before reading
    print("[serial] waiting for Arduino reset…")
    t0 = time.time()
    ser.reset_input_buffer()
    while not stop_event.is_set() and (time.time() - t0) < 3.0:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line == "ECG_START":
            print("[serial] ECG_START received")
            break
    else:
        print("[serial] no ECG_START — reading directly")

    ser.reset_input_buffer()

    while not stop_event.is_set():
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if line in ("!", "LO+", "LO-"):
                buf.set_leads_off(True)
            else:
                raw = int(line)
                if 0 <= raw <= (2 ** ADC_BITS - 1):
                    mv = (raw / (2 ** ADC_BITS - 1)) * VREF * 1000.0
                    buf.set_leads_off(False)
                    buf.push(mv)
        except ValueError:
            pass
        except serial.SerialException as e:
            print(f"[serial] error: {e}")
            break

    ser.close()
    print("[serial] port closed")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AD8232 ECG Viewer")
    parser.add_argument("port", nargs="?", default=None)
    args = parser.parse_args()

    port = args.port or find_arduino_port()
    if not port:
        print("[error] no Arduino port found")
        sys.exit(1)
    print(f"[info] using port: {port}")

    buf        = ECGBuffer(BUF_SIZE)
    stop_event = threading.Event()

    reader = threading.Thread(target=serial_reader, args=(port, buf, stop_event),
                              daemon=True)
    reader.start()

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig, (ax_sig, ax_spec) = plt.subplots(2, 1, figsize=(12, 8),
                                          gridspec_kw={"height_ratios": [2, 1]})
    fig.patch.set_facecolor("#1a1a2e")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.22, hspace=0.45)

    for ax in (ax_sig, ax_spec):
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="#aaaacc")
        for sp in ax.spines.values():
            sp.set_edgecolor("#334466")
        ax.grid(True, color="#1e3a5f", lw=0.5, alpha=0.8)

    # signal panel
    t_axis = np.linspace(-WINDOW_SEC, 0, BUF_SIZE)
    (line_ecg,) = ax_sig.plot(t_axis, np.zeros(BUF_SIZE),
                               color="#00d4ff", lw=1.2, label="custom bandpass", zorder=3)
    (line_std,) = ax_sig.plot(t_axis, np.zeros(BUF_SIZE),
                               color="#ff9944", lw=1.0, alpha=0.7,
                               label="standard (0.5–40 Hz)", zorder=2)
    ax_sig.legend(loc="upper left", fontsize=8, facecolor="#1a1a2e",
                  edgecolor="#334466", labelcolor="#aaaacc")
    ax_sig.set_xlim(-WINDOW_SEC, 0)
    ax_sig.set_ylim(-4, 4)
    ax_sig.set_xlabel("time (s)", color="#aaaacc")
    ax_sig.set_ylabel("amplitude (mV)", color="#aaaacc")
    ax_sig.set_title("ECG — AD8232   (blue = custom bandpass,  orange = standard 0.5–40 Hz)",
                     color="#ffffff", fontsize=11, pad=6)
    ax_sig.minorticks_on()
    ax_sig.grid(True, color="#0d2040", ls="--", lw=0.3, which="minor")

    # spectrum panel
    (line_spec,)  = ax_spec.plot([], [], color="#ffa726", lw=1.0)
    vline_lo = ax_spec.axvline(F_LOW_INIT,  color="#ff4081", lw=1.2, ls="--", alpha=0.8)
    vline_hi = ax_spec.axvline(F_HIGH_INIT, color="#69f0ae", lw=1.2, ls="--", alpha=0.8)
    ax_spec.set_xlabel("frequency (Hz)", color="#aaaacc")
    ax_spec.set_ylabel("magnitude", color="#aaaacc")
    ax_spec.set_title("spectrum  (pink = low cut, green = high cut)",
                      color="#ffffff", fontsize=10, pad=4)
    ax_spec.set_xlim(0, 150)

    info_text = ax_sig.text(0.01, 0.95, "", transform=ax_sig.transAxes,
                            color="#ff6b6b", fontsize=9, va="top",
                            bbox=dict(boxstyle="round,pad=0.3",
                                      facecolor="#1a1a2e", alpha=0.7))
    fs_text = ax_sig.text(0.99, 0.95, "", transform=ax_sig.transAxes,
                          color="#88aacc", fontsize=9, va="top", ha="right")

    # ── Sliders ───────────────────────────────────────────────────────────────
    sl_color  = "#0d1b2a"
    sl_handle = "#00d4ff"

    ax_sl_lo = fig.add_axes([0.12, 0.10, 0.76, 0.03], facecolor=sl_color)
    ax_sl_hi = fig.add_axes([0.12, 0.05, 0.76, 0.03], facecolor=sl_color)

    sl_lo = Slider(ax_sl_lo, "Low cut (Hz)",  0.1, 80.0,
                   valinit=F_LOW_INIT,  valstep=0.5, color=sl_handle)
    sl_hi = Slider(ax_sl_hi, "High cut (Hz)", 1.0, 150.0,
                   valinit=F_HIGH_INIT, valstep=1.0, color=sl_handle)

    for sl in (sl_lo, sl_hi):
        sl.label.set_color("#aaaacc")
        sl.valtext.set_color("#aaaacc")

    filt_params = [F_LOW_INIT, F_HIGH_INIT]  # [low_hz, high_hz]

    def on_slider(_):
        filt_params[0] = sl_lo.val
        filt_params[1] = sl_hi.val
        vline_lo.set_xdata([sl_lo.val, sl_lo.val])
        vline_hi.set_xdata([sl_hi.val, sl_hi.val])

    sl_lo.on_changed(on_slider)
    sl_hi.on_changed(on_slider)

    # ── Animation ─────────────────────────────────────────────────────────────
    def update(_frame):
        samples, leads_off, _ = buf.snapshot()
        arr = np.array(samples)
        fs_meas = buf.effective_fs()

        custom = arr.copy()
        std_sig = arr.copy()

        # custom bandpass from sliders
        flo, fhi = filt_params
        if fs_meas > 10 and flo < fhi and fhi < fs_meas / 2.0:
            try:
                sos    = butter(2, [flo, fhi], btype="bandpass", fs=fs_meas, output="sos")
                custom = sosfilt(sos, custom)
            except Exception:
                pass

        # standard ECG bandpass: 0.5–40 Hz
        if fs_meas > 10 and fs_meas / 2.0 > 40.0:
            try:
                sos_std = butter(2, [0.5, 40.0], btype="bandpass", fs=fs_meas, output="sos")
                std_sig = sosfilt(sos_std, std_sig)
            except Exception:
                pass

        # update time axis
        if fs_meas > 10:
            actual_window = BUF_SIZE / fs_meas
            t_ax = np.linspace(-actual_window, 0, BUF_SIZE)
            line_ecg.set_xdata(t_ax)
            line_std.set_xdata(t_ax)
            ax_sig.set_xlim(-actual_window, 0)

        line_ecg.set_ydata(custom)
        line_std.set_ydata(std_sig)
        ymax = max(float(np.abs(custom).max()) * 1.2,
                   float(np.abs(std_sig).max()) * 1.2, 1.0)
        ax_sig.set_ylim(-ymax, ymax)

        # spectrum (Hann-windowed rfft)
        if fs_meas > 10:
            n     = len(custom)
            win   = np.hanning(n)
            mag   = np.abs(np.fft.rfft(custom * win)) * 2.0 / win.sum()
            freqs = np.fft.rfftfreq(n, d=1.0 / fs_meas)
            mask  = freqs <= 150
            line_spec.set_data(freqs[mask], mag[mask])
            ax_spec.set_ylim(0, float(mag[mask].max()) * 1.2 + 0.01)

        if leads_off:
            info_text.set_text("⚠ leads off")
            line_ecg.set_color("#ff6b6b")
        else:
            info_text.set_text("")
            line_ecg.set_color("#00d4ff")

        fs_text.set_text(f"fs ≈ {fs_meas:.0f} Hz")

        return line_ecg, line_std, line_spec, info_text, fs_text

    ani = animation.FuncAnimation(fig, update, interval=50,   # 20 fps
                                  blit=True, cache_frame_data=False)

    try:
        plt.show()
    finally:
        stop_event.set()
        reader.join(timeout=2)
        print("[info] done")


if __name__ == "__main__":
    main()
