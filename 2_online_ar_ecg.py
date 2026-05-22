#!/usr/bin/env python3
"""
Online AR — ECG-like signal (McSharry 2003 model), 20-step strided prediction.

Signal : McSharry et al. (2003) synthetic ECG — realistic P-QRS-T morphology
         sampled at 250 Hz + Gaussian noise.
Speed  : SAMPLES_PER_FRAME steps are simulated per animation frame so the
         trace scrolls at accelerated speed (easy to tune).
Predict: AR(25) updated at every sample via RLS; a 20-step forecast is made
         every STRIDE=20 steps and overlaid on the true signal once elapsed.

Panels:
  top          — scrolling ECG + past forecast blocks (orange) + pending (pink)
  bot-left     — RMSE per completed block
  bot-centre   — Lissajous x-y plane of the ECG oscillator (heart "orbit")
  bot-right    — per-step signed error of the last completed block

Dependencies: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from collections import deque


# ── Synthetic ECG model (phase-based Gaussian mixture) ───────────────────────

class SyntheticECG:
    """
    Direct waveform synthesis: ECG = Σ Gaussian bumps evaluated at the
    current phase angle θ.  Amplitude is fully controlled by the parameters
    and is independent of integration accuracy.

    Each entry: (θ_centre, amplitude, σ_width)  — all angles in radians.
    """

    # (θ_centre,    amplitude,  σ)
    _WAVES = [
        (-np.pi / 3,    0.15,  0.10),   # P wave   — small positive
        (-np.pi / 10,  -0.08,  0.025),  # Q wave   — tiny negative dip
        ( 0.0,          1.00,  0.035),  # R wave   — tall sharp spike
        ( np.pi / 11,  -0.28,  0.025),  # S wave   — negative after R
        ( np.pi / 2,    0.32,  0.14),   # T wave   — broad positive
    ]

    def __init__(self, hr_bpm: float = 78, fs: float = 250, noise_std: float = 0.04):
        self.omega     = 2.0 * np.pi * hr_bpm / 60.0
        self.dt        = 1.0 / fs
        self.noise_std = noise_std
        self.theta     = 0.0   # current phase

    def step(self) -> float:
        self.theta += self.omega * self.dt
        # wrap to [0, 2π)
        self.theta %= (2.0 * np.pi)
        # centre on [−π, π) for the Gaussian distance computation
        t = self.theta if self.theta <= np.pi else self.theta - 2.0 * np.pi
        z = 0.0
        for tc, a, sigma in self._WAVES:
            dt = t - tc
            # wrap angular distance to (−π, π)
            if dt >  np.pi: dt -= 2.0 * np.pi
            if dt < -np.pi: dt += 2.0 * np.pi
            z += a * np.exp(-dt * dt / (2.0 * sigma * sigma))
        return z + np.random.normal(0.0, self.noise_std)

    @property
    def phase_xy(self):
        return np.cos(self.theta), np.sin(self.theta)

    @property
    def hr_bpm(self):
        return self.omega * 60.0 / (2.0 * np.pi)


# ── Online AR model — Normalised LMS ─────────────────────────────────────────
#
# Why NLMS instead of RLS:
#   RLS blows up during the ECG flat baseline because x≈0 causes covariance
#   wind-up (P grows unboundedly), then one R-peak spike sends the gain
#   to infinity and flips the coefficients.
#   NLMS has no covariance matrix.  The update magnitude is bounded by μ·|e|
#   regardless of signal power, so it is unconditionally stable.
#
# Why order = 200:
#   The ECG period is ~192 samples (78 bpm at 250 Hz).  With order < period
#   the model cannot see the previous beat and has no information about when
#   the next R peak will arrive.  With order ≥ period it can learn to
#   anticipate the next beat from the one it has already seen.

class OnlineAR:
    def __init__(self, order: int = 200, mu: float = 0.4):
        self.p   = order
        self.mu  = mu          # step size  (stable for 0 < μ < 2)
        self.w   = np.zeros(order)
        self.buf = deque([0.0] * order, maxlen=order)   # newest first

    def update(self, y: float):
        x     = np.array(self.buf)
        y_hat = float(x @ self.w)
        e     = y - y_hat
        # normalised gradient step
        self.w += (self.mu / (x @ x + 1e-6)) * e * x
        self.buf.appendleft(y)
        return y_hat, e

    def predict(self, horizon: int = 20) -> np.ndarray:
        buf = list(self.buf)
        out = []
        for _ in range(horizon):
            x     = np.array(buf[:self.p])
            # clip each step to prevent runaway in the iterative forecast
            y_hat = float(np.clip(x @ self.w, -2.5, 2.5))
            out.append(y_hat)
            buf.insert(0, y_hat)
        return np.array(out)


# ── Config ────────────────────────────────────────────────────────────────────

HR_BPM          = 150    # heart rate
DT              = 0.004  # seconds per sample (250 Hz)
NOISE_STD       = 0.04
WINDOW          = 350   # samples shown in the rolling window  (~1.4 s)
HORIZON         = 20    # prediction horizon  (= 80 ms)
STRIDE          = 20    # new prediction every STRIDE samples
AR_ORDER        = 200
SAMPLES_PER_FRAME = 5   # ← increase to scroll faster, decrease to slow down
INTERVAL_MS     = 30    # animation timer  (~33 fps)

# ── State ─────────────────────────────────────────────────────────────────────

system = SyntheticECG(hr_bpm=HR_BPM, fs=int(1/DT), noise_std=NOISE_STD)
model  = OnlineAR(order=AR_ORDER)

t_global = [0]
y_buf    = deque(maxlen=WINDOW)
phase_x  = deque(maxlen=800)   # z[t]
phase_y  = deque(maxlen=800)   # z[t − LAG]
_PHASE_LAG = 30                # samples ≈ 120 ms

pred_blocks: list = []
block_rmses = deque(maxlen=60)

# ── Colour palette — cardiac-monitor style ────────────────────────────────────

BG      = "#050510"
PANEL   = "#080818"
ECG_COL = "#00e676"    # bright green trace
ORANGE  = "#ffa726"    # past forecast
PINK    = "#ff4081"    # pending forecast
GREEN   = "#69f0ae"    # good RMSE bar
YELLOW  = "#ffee58"    # bad RMSE bar
RED     = "#ff5252"
GRID    = "#0a1a0a"    # dark green grid (ECG paper feel)
TICK    = "#448844"

# ── Figure ────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(15, 8), facecolor=BG)
try:
    fig.canvas.manager.set_window_title("Online AR — ECG signal, 20-step prediction")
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
    f"ECG (green)  ·  past {HORIZON}-step forecasts (orange dashed, in-place)  ·  "
    f"pending forecast (pink)   ← every {STRIDE} samples = {STRIDE*DT*1000:.0f} ms",
    color="#88cc88", fontsize=9, pad=5)
ax_main.set_xlim(0, WINDOW + HORIZON)
ax_main.set_ylim(-0.5, 1.3)
ax_main.set_xlabel("sample", color=TICK, fontsize=8)
ax_main.set_ylabel("ECG  [a.u.]", color=TICK, fontsize=8)

ax_rmse.set_title(f"RMSE per {HORIZON}-step block", color="#88cc88", fontsize=9, pad=4)
ax_rmse.set_xlabel("block index", color=TICK, fontsize=8)
ax_rmse.set_ylabel("RMSE", color=TICK, fontsize=8)

ax_phase.set_title(f"Delay portrait  z(t) vs z(t−{_PHASE_LAG})", color="#88cc88", fontsize=9, pad=4)
ax_phase.set_xlim(-0.5, 1.3)
ax_phase.set_ylim(-0.5, 1.3)
ax_phase.set_xlabel("z(t)", color=TICK, fontsize=8)
ax_phase.set_ylabel(f"z(t−{_PHASE_LAG})", color=TICK, fontsize=8)

ax_diff.set_title("Per-step error — last block", color="#88cc88", fontsize=9, pad=4)
ax_diff.set_xlabel(f"step ahead (1 … {HORIZON})", color=TICK, fontsize=8)
ax_diff.set_ylabel("forecast − actual", color=TICK, fontsize=8)
ax_diff.axhline(0, color="#224422", lw=0.8, ls="--", zorder=2)
ax_diff.set_xlim(-0.5, HORIZON - 0.5)

# ── Static artists ────────────────────────────────────────────────────────────

ln_true,     = ax_main.plot([], [], color=ECG_COL, lw=1.3, zorder=3)
ln_forecast, = ax_main.plot([], [], color=PINK,    lw=1.8, ls="--", zorder=5)

_MAX_PAST   = WINDOW // STRIDE + 4
past_lines  = [ax_main.plot([], [], color=ORANGE, lw=1.5, ls="--",
                             alpha=0.75, zorder=4)[0]
               for _ in range(_MAX_PAST)]

vlines = [ax_main.axvline(x=-999, color=ECG_COL, lw=0.4, alpha=0.12,
                           ls=":", zorder=2)
          for _ in range(WINDOW // STRIDE + 4)]

ln_phase,  = ax_phase.plot([], [], color=ECG_COL, lw=0.8, alpha=0.45, zorder=2)
dot_phase, = ax_phase.plot([], [], "o", color=PINK, ms=7, zorder=4)

diff_bars = ax_diff.bar(range(HORIZON), np.zeros(HORIZON),
                        color=ORANGE, edgecolor="#996600", width=0.7, zorder=3)

title_txt = fig.suptitle(
    f"Online AR({AR_ORDER}) — ECG  {HR_BPM} bpm   |   t = 0",
    color="#aaffaa", fontsize=12, fontweight="bold", y=0.975)

# ── Animation update ──────────────────────────────────────────────────────────

def update(_):
    # ── simulate SAMPLES_PER_FRAME steps per frame ───────────────────────────
    for _ in range(SAMPLES_PER_FRAME):
        t  = t_global[0]
        y  = system.step()
        model.update(y)

        y_buf.append(y)
        phase_x.append(y)
        # lag: use value _PHASE_LAG steps ago (or 0 while buffer fills)
        if len(phase_x) > _PHASE_LAG:
            phase_y.append(phase_x[-1 - _PHASE_LAG])
        else:
            phase_y.append(0.0)

        if t % STRIDE == 0:
            pred_blocks.append({'t0': t, 'forecast': model.predict(HORIZON), 'actual': []})

        for blk in pred_blocks:
            k = t - blk['t0']
            if 0 <= k < HORIZON:
                blk['actual'].append(y)
                if len(blk['actual']) == HORIZON:
                    rmse = float(np.sqrt(np.mean(
                        (blk['forecast'] - np.array(blk['actual'])) ** 2)))
                    block_rmses.append(rmse)

        t_global[0] += 1

    t = t_global[0] - 1
    n        = len(y_buf)
    ts       = np.arange(n)
    t_offset = t + 1 - n

    def r(t_abs):
        return t_abs - t_offset

    # ── main: true signal ────────────────────────────────────────────────────
    ln_true.set_data(ts, list(y_buf))
    ax_main.set_xlim(0, n + HORIZON)

    # ── pending forecast ─────────────────────────────────────────────────────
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

    # ── past completed blocks (in-place overlay) ─────────────────────────────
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

    # ── block boundary markers ────────────────────────────────────────────────
    bounds = [r(b['t0']) for b in pred_blocks if 0 <= r(b['t0']) <= n + HORIZON]
    for i, vl in enumerate(vlines):
        if i < len(bounds):
            vl.set_xdata([bounds[i], bounds[i]])
            vl.set_visible(True)
        else:
            vl.set_visible(False)

    # ── RMSE bar chart ────────────────────────────────────────────────────────
    ax_rmse.cla()
    ax_rmse.set_facecolor(PANEL)
    ax_rmse.tick_params(colors=TICK, labelsize=8)
    ax_rmse.grid(color=GRID, lw=0.6, zorder=0)
    ax_rmse.set_title(f"RMSE per {HORIZON}-step block", color="#88cc88", fontsize=9, pad=4)
    ax_rmse.set_xlabel("block index", color=TICK, fontsize=8)
    for sp in ax_rmse.spines.values():
        sp.set_edgecolor("#112211")
    if block_rmses:
        mean = float(np.mean(block_rmses))
        cols = [GREEN if v < mean else YELLOW for v in block_rmses]
        xs   = np.arange(len(block_rmses))
        ax_rmse.bar(xs, list(block_rmses), color=cols, edgecolor="#224422", width=0.8, zorder=3)
        ax_rmse.axhline(mean, color="#aaffaa", lw=0.8, ls="--", zorder=4)
        ax_rmse.set_ylim(0, max(block_rmses) * 1.5 + 0.02)
        ax_rmse.set_xlim(-0.5, len(block_rmses) - 0.5)

    # ── per-step error of last completed block ────────────────────────────────
    done = [b for b in pred_blocks if len(b['actual']) == HORIZON]
    if done:
        errs = done[-1]['forecast'] - np.array(done[-1]['actual'])
        for bar, h in zip(diff_bars, errs):
            bar.set_height(abs(h))
            bar.set_y(min(h, 0.0))
            bar.set_color(ORANGE if h >= 0 else RED)
        emax = max(float(np.abs(errs).max()) * 1.5, 0.1)
        ax_diff.set_ylim(-emax, emax)

    # ── phase / Lissajous ────────────────────────────────────────────────────
    ln_phase.set_data(list(phase_x), list(phase_y))
    dot_phase.set_data([phase_x[-1]], [phase_y[-1]])

    # ── title ─────────────────────────────────────────────────────────────────
    n_done    = len(done) if done else 0
    last_rmse = f"{block_rmses[-1]:.4f}" if block_rmses else "—"
    title_txt.set_text(
        f"Online AR({AR_ORDER}) — ECG  {HR_BPM} bpm   |   "
        f"t = {t}   |   blocks = {n_done}   |   last RMSE = {last_rmse}")


ani = animation.FuncAnimation(
    fig, update,
    interval=INTERVAL_MS,
    blit=False,
    cache_frame_data=False,
)

plt.show()
