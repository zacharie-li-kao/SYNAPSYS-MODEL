"""Figures for the timing guide (English and Japanese).

The NPLC chart is drawn from the rule the software applies
(synapse_engine.derive_measurement_averaging): N readings at NPLC n fit a
Read Pulse Width W when N * n / f_mains <= W. Hardware limits: 0.001 <= NPLC <= 25.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1B1F24", "#5B6670", "#D9DEE2"
READ, STIM, REFUSED = "#1F8A8A", "#E07A1F", "#C0392B"
SAMPLES = [(1, "#0E5C5C"), (5, "#1F8A8A"), (10, "#4FB3A9"), (50, "#9AD3CB")]

TEXT = {
    "en": dict(
        font="Calibri",
        x="Read window (ms): Read Pulse Width, or in Visual mode Light Pulse Width − Start Delay − End Margin", y="NPLC",
        line="{n} sample" , lines="{n} samples",
        refused="Refused whatever the number of samples\n(one integration is longer than the read window)",
        hw_low="Below the 2600 minimum (NPLC 0.001)",
        hw_high="Above the 2600 maximum (NPLC 25)",
        mains="Integer NPLC: mains pickup rejected",
        jitter="Times of 1 ms or less: drift alerts appear (field tests)",
        note="50 Hz mains (1 NPLC = 20 ms). At 60 Hz (1 NPLC = 16.7 ms) every line moves up by 1.2x.",
        rule="Below a line: accepted. Above it: refused for that number of samples.",
        best="Each line is the longest NPLC that fits: the quietest choice for that number of samples",
    ),
    "ja": dict(
        font="Yu Gothic",
        x="読み出し窓 (ms):Read Pulse Width、Visualモードでは Light Pulse Width − Start Delay − End Margin", y="NPLC",
        line="サンプル数 {n}", lines="サンプル数 {n}",
        refused="サンプル数に関係なく拒否\n(1回の積分が読み出し窓より長い)",
        hw_low="2600の下限 (NPLC 0.001) 未満",
        hw_high="2600の上限 (NPLC 25) 超",
        mains="整数NPLC：電源ノイズを除去",
        jitter="1 ms以下の設定：ドリフト警告が出る (実測)",
        note="電源周波数50 Hz (1 NPLC = 20 ms)。60 Hz (1 NPLC = 16.7 ms) では各線が1.2倍上へ移動。",
        rule="線より下：実行可能。線より上：そのサンプル数では拒否。",
        best="各線は収まる最長のNPLC：そのサンプル数で最も低ノイズの設定",
    ),
}


def nplc_chart(lang):
    t = TEXT[lang]
    plt.rcParams["font.family"] = t["font"]
    period_ms = 20.0                          # 50 Hz
    w = np.logspace(np.log10(0.02), 3, 400)   # Read Pulse Width, ms
    fig, ax = plt.subplots(figsize=(9.6, 5.72), dpi=220)

    nplc_lo, nplc_hi = 0.001, 25.0
    y_lo, y_hi = 4e-4, 60
    one = w / period_ms                        # N = 1 limit
    ax.fill_between(w, np.clip(one, y_lo, y_hi), y_hi, color=REFUSED, alpha=0.13, lw=0)
    ax.axhspan(y_lo, nplc_lo, color=MUTED, alpha=0.18, lw=0)
    ax.axhspan(nplc_hi, y_hi, color=MUTED, alpha=0.18, lw=0)
    ax.axvspan(0.02, 1.0, color=STIM, alpha=0.08, lw=0)

    for n, col in SAMPLES:
        y = w / (n * period_ms)
        ok = (y >= nplc_lo) & (y <= nplc_hi)
        ax.plot(w[ok], y[ok], color=col, lw=2.6)
        xi = {1: 180, 5: 110, 10: 300, 50: 120}[n]
        yi = xi / (n * period_ms)
        if yi > nplc_hi:
            xi = nplc_hi * n * period_ms * 0.55
            yi = xi / (n * period_ms)
        ax.annotate((t["line"] if n == 1 else t["lines"]).format(n=n), (xi, yi),
                    xytext=(6, -14), textcoords="offset points", color=col,
                    fontsize=11, fontweight="bold", rotation=33)

    for k in (1, 2, 5, 10, 25):
        ax.axhline(k, color=READ, lw=0.6, ls=":", alpha=0.7)
    ax.text(0.025, 1.12, t["mains"], color=READ, fontsize=9.5)

    ax.text(0.03, 8, t["refused"], color=REFUSED, fontsize=11, fontweight="bold", va="center")
    ax.text(30, 6.5e-4, t["hw_low"], color=MUTED, fontsize=9.5)
    ax.text(60, 32, t["hw_high"], color=MUTED, fontsize=9.5)
    ax.text(0.025, 32, t["jitter"], color=STIM, fontsize=10, fontweight="bold")
    ax.text(3, 1.6e-3, t["rule"], color=INK, fontsize=10)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.02, 1000); ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(t["x"], fontsize=12, color=INK)
    ax.set_ylabel(t["y"], fontsize=12, color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.tick_params(colors=INK, labelsize=10.5)
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.set_title(t["best"], fontsize=11, color=MUTED, loc="left")
    fig.text(0.01, 0.005, t["note"], fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = OUT / f"nplc_chart_{lang}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for lang in (sys.argv[1:] or ["en", "ja"]):
        print(nplc_chart(lang))
