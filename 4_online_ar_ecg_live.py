#!/usr/bin/env python3
"""
Online AR prediction on live ECG from Arduino (AD8232).

The Arduino sends raw 10-bit ADC values over serial at ~1300 Hz.
The signal is decimated to ~200 Hz, DC-removed, and normalised.
An AR(200) model (Normalised LMS) is updated at every sample and
makes 20-step strided predictions, shown in-place on the rolling trace.

Panels:
  top          — rolling ECG + past 20-step forecast blocks (orange)
                 + current pending forecast (pink)
  bot-left     — RMSE per completed block
  bot-centre   — delay portrait  z(t) vs z(t-30)
  bot-right    — per-step error of the last completed block

Run:
    python online_ar_ecg_live.py                       # auto-detect port
    python online_ar_ecg_live.py /dev/cu.usbmodem...   # explicit port

Dependencies: numpy matplotlib pyserial
"""

import sys
import threading
import time
import argparse
import collections

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import matplotlib
matplotlib.use("TkAgg")      # blocking backend — required when plt.show() must block
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from collections import deque
import serial
import serial.tools.list_ports


# ── Serial helpers ────────────────────────────────────────────────────────────

BAUD_RATE = 115200
VREF      = 3.3
ADC_BITS  = 10



def find_arduino_port():
    keywords = ["arduino", "uno", "ch340", "cp210", "ftdi", "acm", "usbserial"]
    for p in serial.tools.list_ports.comports():
        desc = (p.description + (p.manufacturer or "") + p.device).lower()
        if any(k in desc for k in keywords):
            return p.device
    ports = serial.tools.list_ports.comports()
    return ports[0].device if ports else None


class RawBuffer:
    """Thread-safe queue for raw ADC samples from the serial thread."""
    def __init__(self):
        self._q     = collections.deque()
        self._lock  = threading.Lock()
        self.leads_off = False

    def push(self, value):
        with self._lock:
            self._q.append(value)

    def set_leads_off(self, state):
        with self._lock:
            self.leads_off = state

    def drain(self):
        """Return (samples, leads_off, backlog) and reset the queue."""
        with self._lock:
            items = list(self._q)
            self._q.clear()
            return items, self.leads_off, len(items)


def serial_reader(port, raw_buf: RawBuffer, stop_event: threading.Event):
    ser = None
    for attempt in range(5):
        try:
            ser = serial.Serial(port, BAUD_RATE, timeout=1,
                                dsrdtr=False, rtscts=False)
            print(f"[serial] connected on {port} (attempt {attempt+1})")
            time.sleep(2.5)   # let any DTR-reset cycle finish
            ser.reset_input_buffer()
            break
        except serial.SerialException as e:
            print(f"[serial] attempt {attempt+1} failed: {e}")
            if ser:
                ser.close()
            if attempt == 4:
                stop_event.set()
                return
            time.sleep(1.5)

    print("[serial] waiting for ECG_START…")
    t0 = time.time()
    while not stop_event.is_set() and (time.time() - t0) < 3.0:
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
        except serial.SerialException:
            break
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
                raw_buf.set_leads_off(True)
            else:
                raw = int(line)
                if 0 <= raw <= (2 ** ADC_BITS - 1):
                    mv = (raw / (2 ** ADC_BITS - 1)) * VREF * 1000.0
                    raw_buf.set_leads_off(False)
                    raw_buf.push(mv)
        except ValueError:
            pass
        except serial.SerialException as e:
            print(f"[serial] SerialException: {e}")
            break
        except Exception as e:
            print(f"[serial] unexpected error: {type(e).__name__}: {e}")
            break

    ser.close()
    print("[serial] port closed")


# ── Signal conditioning ───────────────────────────────────────────────────────

SERIAL_FS       = 250.0   # actual Arduino serial rate (~250 Hz) — used for filter design
DISPLAY_BUF_SEC = 5       # seconds of raw samples kept for batch filtering
DISPLAY_BUF_SZ  = int(SERIAL_FS * DISPLAY_BUF_SEC)  # ~6500 samples


class RunningNorm:
    """Divides by running RMS — keeps signal in ±1 range so NLMS step size is sane."""
    def __init__(self, alpha: float = 0.005):
        self.alpha = alpha
        self._var  = 1.0

    def process(self, x: float) -> float:
        self._var += self.alpha * (x * x - self._var)
        return x / max(float(np.sqrt(self._var)), 1e-3)

    def scale(self) -> float:
        return max(float(np.sqrt(self._var)), 1e-3)


# ── Online AR model — Normalised LMS ─────────────────────────────────────────

class OnlineAR:
    def __init__(self, order: int = 200, mu: float = 0.4):
        self.p   = order
        self.mu  = mu
        self.w   = np.zeros(order)
        self.buf = deque([0.0] * order, maxlen=order)

    def update(self, y: float):
        x     = np.array(self.buf)
        y_hat = float(x @ self.w)
        e     = y - y_hat
        self.w += (self.mu / (x @ x + 1e-6)) * e * x
        self.buf.appendleft(y)
        return y_hat, e

    def predict(self, horizon: int = 20) -> np.ndarray:
        buf = list(self.buf)
        out = []
        for _ in range(horizon):
            x     = np.array(buf[:self.p])
            y_hat = float(np.clip(x @ self.w, -5.0, 5.0))
            out.append(y_hat)
            buf.insert(0, y_hat)
        return np.array(out)


# ── Config ────────────────────────────────────────────────────────────────────

DECIMATE      = 1     # no decimation — full ~250 Hz effective
WINDOW        = 1250  # ~10 s of signal shown at ~250 Hz
HORIZON       = 200   # forecast horizon in decimated samples (~3 s)
STRIDE        = 400   # AR prediction every 400 decimated samples (~6 s)
AR_ORDER      = 200   # covers ~3 s ≈ 2–3 heartbeats at 78 bpm
INTERVAL      = 40    # ms between animation frames  (~25 fps)
MAX_PER_FRAME = 300   # cap on raw samples processed per frame — prevents backlog cascade

# ── Colour palette ────────────────────────────────────────────────────────────

BG      = "#050510"
PANEL   = "#080818"
ECG_COL = "#00e676"
ORANGE  = "#ffa726"
PINK    = "#ff4081"
GREEN   = "#69f0ae"
YELLOW  = "#ffee58"
RED     = "#ff5252"
GRID    = "#0a1a0a"
TICK    = "#448844"

_PHASE_LAG = 30


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Online AR — live ECG")
    parser.add_argument("port", nargs="?", default=None)
    args = parser.parse_args()

    port = args.port or find_arduino_port()
    if not port:
        print("[error] no Arduino port found — plug in the device or pass the port")
        sys.exit(1)
    print(f"[info] using port: {port}")

    raw_buf     = RawBuffer()
    stop_event  = threading.Event()
    sos_bp      = butter(2, [3., 40.0], btype="bandpass", fs=SERIAL_FS, output="sos")
    filt_zi     = [sosfilt_zi(sos_bp)]            # persistent filter state (list for mutability)
    norm        = RunningNorm(alpha=0.005)        # keeps AR input in ±1 range
    model       = OnlineAR(order=AR_ORDER)

    reader = threading.Thread(target=serial_reader,
                              args=(port, raw_buf, stop_event), daemon=True)
    reader.start()

    # ── rolling display buffers ───────────────────────────────────────────────
    y_buf    = deque(maxlen=WINDOW)
    phase_x  = deque(maxlen=800)
    phase_y  = deque(maxlen=800)

    pred_blocks: list = []
    block_rmses = deque(maxlen=60)

    t_global     = [0]
    decimate_ctr = [0]
    leads_off    = [False]
    dropped      = [0]          # raw samples discarded due to MAX_PER_FRAME cap
    backlog_max  = [0]          # largest backlog seen across frames

    # ── figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 8), facecolor=BG)
    try:
        fig.canvas.manager.set_window_title("Online AR — Live ECG (Arduino)")
    except Exception:
        pass

    gs = GridSpec(2, 3, figure=fig,
                  hspace=0.50, wspace=0.32,
                  left=0.06, right=0.97, top=0.91, bottom=0.09)

    ax_main  = fig.add_subplot(gs[0, :])
    ax_rmse  = fig.add_subplot(gs[1, 0])
    ax_phase = fig.add_subplot(gs[1, 1])
    ax_diff  = fig.add_subplot(gs[1, 2])

    for ax in (ax_main, ax_rmse, ax_phase, ax_diff):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TICK, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#112211")
        ax.grid(color=GRID, lw=0.6, zorder=0)

    ax_main.set_title(
        f"live ECG (green)  ·  past {HORIZON}-step forecasts (orange)  ·  pending (pink)",
        color="#88cc88", fontsize=9, pad=5)
    ax_main.set_xlim(0, WINDOW + HORIZON)
    ax_main.set_ylim(-4, 4)
    ax_main.set_xlabel("sample  (~200 Hz)", color=TICK, fontsize=8)
    ax_main.set_ylabel("normalised amplitude", color=TICK, fontsize=8)

    ax_rmse.set_title(f"RMSE per {HORIZON}-step block", color="#88cc88", fontsize=9, pad=4)
    ax_rmse.set_xlabel("block index", color=TICK, fontsize=8)
    _MAX_RMSE = 60
    rmse_bars = ax_rmse.bar(range(_MAX_RMSE), np.zeros(_MAX_RMSE),
                            color=GREEN, edgecolor="#224422", width=0.8, zorder=3)
    rmse_mean_line = ax_rmse.axhline(0, color="#aaffaa", lw=0.8, ls="--", zorder=4)
    ax_rmse.set_xlim(-0.5, _MAX_RMSE - 0.5)
    ax_rmse.set_ylim(0, 1)

    ax_phase.set_title(f"Delay portrait  z(t) vs z(t−{_PHASE_LAG})",
                       color="#88cc88", fontsize=9, pad=4)
    ax_phase.set_xlim(-4, 4)
    ax_phase.set_ylim(-4, 4)
    ax_phase.set_xlabel("z(t)", color=TICK, fontsize=8)
    ax_phase.set_ylabel(f"z(t−{_PHASE_LAG})", color=TICK, fontsize=8)

    ax_diff.set_title("Per-step error — last block", color="#88cc88", fontsize=9, pad=4)
    ax_diff.set_xlabel(f"step ahead (1…{HORIZON})", color=TICK, fontsize=8)
    ax_diff.axhline(0, color="#224422", lw=0.8, ls="--", zorder=2)
    ax_diff.set_xlim(-0.5, HORIZON - 0.5)

    ln_true,     = ax_main.plot([], [], color=ECG_COL, lw=1.2, zorder=3)
    ln_forecast, = ax_main.plot([], [], color=PINK, lw=1.8, ls="--", zorder=5)
    leads_text   = ax_main.text(0.5, 0.5, "", transform=ax_main.transAxes,
                                color="#ff4444", fontsize=14, ha="center", va="center",
                                fontweight="bold")

    _MAX_PAST  = WINDOW // STRIDE + 4
    past_lines = [ax_main.plot([], [], color=ORANGE, lw=1.5, ls="--",
                               alpha=0.72, zorder=4)[0]
                  for _ in range(_MAX_PAST)]

    vlines = [ax_main.axvline(x=-999, color=ECG_COL, lw=0.4, alpha=0.12,
                              ls=":", zorder=2)
              for _ in range(WINDOW // STRIDE + 4)]

    diff_bars = ax_diff.bar(range(HORIZON), np.zeros(HORIZON),
                            color=ORANGE, edgecolor="#996600", width=0.7, zorder=3)

    # phase portrait — persistent artists updated in-place (no cla every frame)
    _DENS_BINS = 40
    _DENS_LIM  = 5.0
    _xe = np.linspace(-_DENS_LIM, _DENS_LIM, _DENS_BINS + 1)
    _ye = np.linspace(-_DENS_LIM, _DENS_LIM, _DENS_BINS + 1)
    mesh_phase = ax_phase.pcolormesh(_xe, _ye,
                                     np.zeros((_DENS_BINS, _DENS_BINS)).T,
                                     cmap="hot", alpha=0.55, vmin=0, vmax=1, zorder=1)
    ln_phase,  = ax_phase.plot([], [], color=ECG_COL, lw=0.6, alpha=0.3, zorder=2)
    dot_phase, = ax_phase.plot([], [], "o", color=PINK, ms=6, zorder=4)
    ax_phase.set_xlim(-_DENS_LIM, _DENS_LIM)
    ax_phase.set_ylim(-_DENS_LIM, _DENS_LIM)

    frame_ctr = [0]   # for throttling histogram recomputation

    title_txt = fig.suptitle(
        "Online AR — live ECG   |   waiting for data…",
        color="#aaffaa", fontsize=12, fontweight="bold", y=0.975)

    # ── animation update ──────────────────────────────────────────────────────
    def update(_):
        samples, lo, backlog = raw_buf.drain()
        leads_off[0] = lo

        if lo:
            leads_text.set_text("⚠ leads off")
        else:
            leads_text.set_text("")

        # track worst-case backlog and dropped samples
        if backlog > backlog_max[0]:
            backlog_max[0] = backlog
        if backlog > MAX_PER_FRAME:
            dropped[0] += backlog - MAX_PER_FRAME

        # filter only the new batch with persistent zi — O(batch) not O(5s buffer)
        new_raw = samples[:MAX_PER_FRAME]
        if len(new_raw) == 0:
            new_sig = []
        else:
            new_sig, filt_zi[0] = sosfilt(sos_bp,
                                          np.array(new_raw, dtype=float),
                                          zi=filt_zi[0])

        for y in new_sig:
            decimate_ctr[0] += 1
            if decimate_ctr[0] % DECIMATE != 0:
                continue
            yn = norm.process(y)          # ±1 scaled — only for AR internals
            model.update(yn)
            t  = t_global[0]
            sc = norm.scale()             # current RMS scale factor

            y_buf.append(y)               # display in filtered mV (same as ecg_reader)
            phase_x.append(yn)
            if len(phase_x) > _PHASE_LAG:
                phase_y.append(phase_x[-1 - _PHASE_LAG])
            else:
                phase_y.append(0.0)

            if t % STRIDE == 0:
                # scale predictions back to mV so they overlay the mV signal
                pred_blocks.append({'t0': t,
                                    'forecast': model.predict(HORIZON) * sc,
                                    'actual': []})

            for blk in pred_blocks:
                k = t - blk['t0']
                if 0 <= k < HORIZON:
                    blk['actual'].append(y)   # mV to match forecast units
                    if len(blk['actual']) == HORIZON:
                        rmse = float(np.sqrt(np.mean(
                            (blk['forecast'] - np.array(blk['actual'])) ** 2)))
                        block_rmses.append(rmse)

            t_global[0] += 1

        if not y_buf:
            return (ln_true, ln_forecast, *diff_bars)

        t   = t_global[0] - 1
        n   = len(y_buf)
        ts  = np.arange(n)
        t_offset = t + 1 - n

        def r(t_abs):
            return t_abs - t_offset

        # main signal
        ln_true.set_data(ts, list(y_buf))
        ax_main.set_xlim(0, n + HORIZON)

        # auto-scale y
        arr = np.array(y_buf)
        ymax = max(float(np.abs(arr).max()) * 1.3, 1.0)
        ax_main.set_ylim(-ymax, ymax)

        # pending forecast
        if pred_blocks:
            last   = pred_blocks[-1]
            filled = len(last['actual'])
            rem    = HORIZON - filled
            if rem > 0:
                fc_x = r(last['t0'] + filled) + np.arange(rem)
                ln_forecast.set_data(fc_x, last['forecast'][filled:])
            else:
                ln_forecast.set_data([], [])
        else:
            ln_forecast.set_data([], [])

        # past completed blocks
        completed = [b for b in pred_blocks
                     if len(b['actual']) == HORIZON
                     and r(b['t0'] + HORIZON) >= 0
                     and r(b['t0']) <= n + HORIZON]

        for i, line in enumerate(past_lines):
            if i < len(completed):
                blk = completed[-(i + 1)]
                bx  = r(blk['t0']) + np.arange(HORIZON)
                line.set_data(bx, blk['forecast'])
                line.set_visible(True)
            else:
                line.set_data([], [])
                line.set_visible(False)

        # block boundary lines
        bounds = [r(b['t0']) for b in pred_blocks if 0 <= r(b['t0']) <= n + HORIZON]
        for i, vl in enumerate(vlines):
            if i < len(bounds):
                vl.set_xdata([bounds[i], bounds[i]])
                vl.set_visible(True)
            else:
                vl.set_visible(False)

        # RMSE bars — in-place update, no cla()
        if block_rmses:
            mean   = float(np.mean(block_rmses))
            rlist  = list(block_rmses)
            ymax   = max(rlist) * 1.5 + 0.05
            ax_rmse.set_ylim(0, ymax)
            rmse_mean_line.set_ydata([mean, mean])
            for i, bar in enumerate(rmse_bars):
                if i < len(rlist):
                    bar.set_height(rlist[i])
                    bar.set_color(GREEN if rlist[i] < mean else YELLOW)
                    bar.set_visible(True)
                else:
                    bar.set_height(0)
                    bar.set_visible(False)

        # per-step error
        done = [b for b in pred_blocks if len(b['actual']) == HORIZON]
        if done:
            errs = done[-1]['forecast'] - np.array(done[-1]['actual'])
            for bar, h in zip(diff_bars, errs):
                bar.set_height(abs(h))
                bar.set_y(min(h, 0.0))
                bar.set_color(ORANGE if h >= 0 else RED)
            emax = max(float(np.abs(errs).max()) * 1.5, 0.2)
            ax_diff.set_ylim(-emax, emax)

        # delay portrait — in-place updates, histogram throttled to every 10 frames
        frame_ctr[0] += 1
        if len(phase_x) > 10:
            px = np.array(phase_x)
            py = np.array(phase_y)
            ln_phase.set_data(px, py)
            dot_phase.set_data([px[-1]], [py[-1]])
            if frame_ctr[0] % 10 == 0:
                H, _, _ = np.histogram2d(px, py, bins=[_xe, _ye], density=True)
                mesh_phase.set_array(H.T.ravel())
                vmax = float(H.max()) if H.max() > 0 else 1.0
                mesh_phase.set_clim(0, vmax)

        # title
        n_done    = len(done) if done else 0
        last_rmse = f"{block_rmses[-1]:.4f}" if block_rmses else "—"
        title_txt.set_text(
            f"Online AR({AR_ORDER}) — live ECG   |   "
            f"t = {t}   |   blocks = {n_done}   |   last RMSE = {last_rmse}   |   "
            f"lag = {backlog_max[0]}  dropped = {dropped[0]}")

        return (ln_true, ln_forecast, *diff_bars)

    ani = animation.FuncAnimation(fig, update, interval=INTERVAL,
                                  blit=False, cache_frame_data=False)

    try:
        plt.show(block=True)
    finally:
        stop_event.set()
        reader.join(timeout=2)
        print("[info] done")


if __name__ == "__main__":
    main()
