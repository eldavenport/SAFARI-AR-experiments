"""S11: the forecast-clock oscillation of JCM |IVT| (user, 2026-11-30), from jcm/oscillation_probe.py's hourly fields
and oscillation_series.py's series. (a) 20-60 N mean |IVT| minus its 19-h running mean in the two probe forecasts;
(b) amplitude and (c) phase of the zonal-mean surface pressure and meridional vapour transport at the fitted period.
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROBE = ROOT / "output" / "oscillation_probe"
CASES = ("npac_2014-12-18_00", "npac_2019-12-28_12")
PERIOD_H = 19.0     # fitted: 18.98 h and 18.87 h (README, S11); also the running-mean length of the high-pass
COLORS = ("#0072B2", "#D55E00")   # Okabe-Ito blue and vermillion


def high_pass(x: np.ndarray) -> np.ndarray:
    """x (time, ...) minus its centred PERIOD_H running mean (NaN where the window is incomplete)."""
    flat = pd.DataFrame(x.reshape(len(x), -1))
    return x - flat.rolling(int(PERIOD_H), center=True, min_periods=int(PERIOD_H)).mean().to_numpy().reshape(x.shape)


def harmonic(x: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Complex amplitude of the PERIOD_H harmonic of the high-passed x (time, ...)."""
    a = high_pass(x)
    ok = np.isfinite(a.reshape(len(a), -1)[:, 0])
    return 2 * np.tensordot(np.exp(-2j * np.pi * hours[ok] / PERIOD_H), a[ok], 1) / ok.sum()


def main() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=(2.2, 1, 1)))
    for case, color in zip(CASES, COLORS):
        s = pd.read_csv(PROBE / case / "series.csv")
        ax[0].plot(s.hour, high_pass(s.ivt_NH.to_numpy()), color=color, lw=1.6, label=f"start {case[5:15]} − 144 h ({case[-2:]} UTC)")
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].set(xlabel="forecast hour", ylabel="kg m$^{-1}$ s$^{-1}$", xlim=(0, 240), ylim=(-7.5, 5.5), xticks=range(0, 241, 24),
              title="(a) 20–60° N mean |IVT|, 19-h high-pass")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    z = np.load(PROBE / CASES[0] / "hourly.npz")
    lat, hours = z["lat"].astype(float), z["hours"].astype(float)
    ps = harmonic(z["surface_pressure"].mean(2).astype(float), hours)
    v = harmonic(z["ivt_v"].mean(2).astype(float), hours)
    ax[1].plot(np.abs(ps), lat, color="k", lw=1.6, label="surface pressure (Pa)")
    ax[1].plot(np.abs(v), lat, color="#009E73", lw=1.6, label="meridional IVT (kg m$^{-1}$ s$^{-1}$)")
    ax[1].set(xlabel="amplitude", ylabel="latitude (° N)", ylim=(-90, 90), yticks=range(-90, 91, 30),
              title="(b) zonal mean, 19-h harmonic")
    ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    ax[2].plot(np.degrees(np.angle(ps)), lat, ".", color="k", ms=3)
    ax[2].plot(np.degrees(np.angle(v)), lat, ".", color="#009E73", ms=3)
    ax[2].set(xlabel="phase (°)", xlim=(-180, 180), xticks=range(-180, 181, 90), ylim=(-90, 90),
              yticks=range(-90, 91, 30), title="(c) phase")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(pathlib.Path(__file__).with_name(f"S11_oscillation.{ext}"), dpi=200)
    print("wrote S11_oscillation")


if __name__ == "__main__":
    main()
