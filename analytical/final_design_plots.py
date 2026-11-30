#!/usr/bin/env python3
"""Key plots for the final 28 GHz, 100 kW, 100 ms dummy load (paper Eq. 4 method).

Loading is the Eq. 4 axial power-flow gradient over cylinder circumference, an
axisymmetric proxy. Return is Eq. 5 expressed as a share of power captured by
the mirror, so clipped power does not masquerade as low return.
"""
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_paper_method_sweeps import flow_profile, metrics
from short_pulse_load_scoper_tkinter import Inputs, calculate_model

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent / "generated_data" / "analytical"
GUIDES = ((63.5e-3, "tab:blue"), (80e-3, "tab:green"), (100e-3, "tab:red"))
NIB_D, NIB_ROC = 0.300, 0.500
LIMITS = ((0.150, "Ives CW absorbed limit, 150 W/cm²", "tab:orange"),
          (0.178, "Xiong peak density judged safe (500 kW), 0.178 kW/cm²", "tab:purple"))


def design(guide_d, **changes):
    a = guide_d / 2
    p = Inputs(power_w=100e3, pulse_s=0.1, frequency_hz=28e9, waveguide_radius_m=a,
               waist_radius_m=0.63 * a, waist_z_m=0.0, length_m=1.5, load_radius_m=0.4,
               mirror_roc_m=2.0, mirror_clear_radius_m=0.39)
    return replace(p, **changes)


def valid(p, nib_d, nib_roc):
    w_m = calculate_model(p)["w_mirror_m"]
    ok = w_m / p.mirror_roc_m <= 0.15 and p.mirror_clear_radius_m / p.mirror_roc_m <= 0.35
    return ok and (nib_d is None or (nib_d / 2) / nib_roc <= 0.35)


def sweep(values, make):
    out = {}
    for guide, _ in GUIDES:
        rows = []
        for v in values:
            p, nd, nr = make(guide, v)
            m = metrics(p, nd, nr)
            rows.append((100.0 * m["return_pct"] / m["mirror_capture_pct"],
                         m["peak_proxy_kw_cm2"], m["mirror_capture_pct"], valid(p, nd, nr)))
        out[guide] = np.array(rows, dtype=float)
    return out


def sweep_figure(specs, title, filename):
    fig, axes = plt.subplots(3, len(specs), figsize=(5 * len(specs), 9), sharex="col",
                             constrained_layout=True)
    for col, (values, make, xlabel, scale) in enumerate(specs):
        data = sweep(values, make)
        x = np.asarray(values) * scale
        for guide, color in GUIDES:
            d = data[guide]
            for row, idx in enumerate((0, 1, 2)):
                axes[row, col].plot(x, d[:, idx], color=color, lw=1.8,
                                    label=f"{guide * 1e3:g} mm guide" if col == 0 else None)
                bad = d[:, 3] == 0
                axes[row, col].plot(x[bad], d[bad, idx], "x", color="black", ms=5,
                                    label="outside model validity" if (guide == GUIDES[0][0] and row == 0 and col == 0) else None)
        axes[2, col].set_xlabel(xlabel)
        for row in range(3):
            axes[row, col].grid(alpha=0.25)
    for row, label in enumerate(("Return [% of captured power]", "Peak loading proxy [kW/cm²]",
                                 "Input × mirror capture [%]")):
        axes[row, 0].set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.savefig(OUTPUT_DIR / filename, dpi=170)
    plt.close(fig)


def wall_loading_figure():
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.3, 1.0], hspace=0.38, left=0.09, right=0.86,
                          top=0.93, bottom=0.06)
    heat, prof, flow_ax = (fig.add_subplot(gs[i]) for i in range(3))

    guide = GUIDES[0][0]
    p = design(guide)
    _, z, flow = flow_profile(p, NIB_D, NIB_ROC)
    q = np.gradient(flow, z) / (2 * np.pi * p.load_radius_m) / 1e7
    theta = np.linspace(0, 360, 181)
    mesh = heat.pcolormesh(z, theta, np.tile(q, (len(theta), 1)), shading="auto", cmap="inferno")
    fig.colorbar(mesh, cax=fig.add_axes([0.89, 0.72, 0.02, 0.2])).set_label("kW/cm²")
    heat.set(ylabel="Angle [deg]", title="Unwrapped wall loading, 63.5 mm guide (axisymmetric proxy; angular hot spots unresolved)")
    heat.set_yticks(range(0, 361, 90))

    for guide, color in GUIDES:
        p = design(guide)
        for nib, ls in ((True, "-"), (False, "--")):
            _, z, flow = flow_profile(p, NIB_D if nib else None, NIB_ROC if nib else None)
            q = np.gradient(flow, z) / (2 * np.pi * p.load_radius_m) / 1e7
            label = f"{guide * 1e3:g} mm guide" + (", with nib" if nib else ", no nib")
            prof.semilogy(z, np.maximum(q, 1e-7), color=color, ls=ls, lw=1.5, label=label)
            flow_ax.plot(z, flow / 1e3, color=color, ls=ls, lw=1.5)
    for value, label, color in LIMITS:
        prof.axhline(value, color=color, ls=":", lw=1.5, label=label)
    prof.set(ylabel="Loading proxy [kW/cm²]", ylim=(1e-5, 0.5), title="Axial wall loading against literature limits")
    prof.legend(fontsize=7, ncol=2, loc="lower right")
    flow_ax.set(xlabel="Axial position from entrance [m]", ylabel="Eq. 4 power flow [kW]")
    for ax in (heat, prof, flow_ax):
        ax.grid(alpha=0.25)
    fig.suptitle("Final design: 1.5 m × 800 mm, 2.0 m ROC mirror, 300 mm / 500 mm ROC nib | 100 kW, 100 ms, 28 GHz", fontsize=12)
    fig.savefig(OUTPUT_DIR / "design_01_wall_loading.png", dpi=170)
    plt.close(fig)


def frequency_figure():
    freqs = np.linspace(28e9, 200e9, 40)
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, constrained_layout=True)
    for guide, color in GUIDES[::2]:
        rows = []
        for f in freqs:
            p = design(guide, frequency_hz=f)
            m = metrics(p, NIB_D, NIB_ROC)
            rows.append((100.0 * m["return_pct"] / m["mirror_capture_pct"], m["peak_proxy_kw_cm2"], m["mirror_capture_pct"]))
        rows = np.array(rows)
        for ax, col in zip(axes, rows.T):
            ax.plot(freqs / 1e9, col, color=color, lw=1.8, label=f"{guide * 1e3:g} mm guide")
    for ax, label in zip(axes, ("Return [% of captured power]", "Peak loading proxy [kW/cm²]", "Input × mirror capture [%]")):
        ax.set_ylabel(label); ax.grid(alpha=0.25); ax.axvline(28, color="black", ls="--", lw=0.8)
    axes[0].legend(); axes[-1].set_xlabel("Frequency [GHz]")
    fig.suptitle("Frequency sweep, fixed final hardware (waist = 0.63a); wall reflectance 0.15, no material dispersion", fontsize=11)
    fig.savefig(OUTPUT_DIR / "design_04_frequency_28_to_200GHz.png", dpi=170)
    plt.close(fig)


def summary():
    print("guide_mm  return%_captured  peak_kW_cm2  capture%  valid")
    for guide, _ in GUIDES:
        p = design(guide)
        m = metrics(p, NIB_D, NIB_ROC)
        print(f"{guide * 1e3:7.1f}  {100 * m['return_pct'] / m['mirror_capture_pct']:15.2f}  "
              f"{m['peak_proxy_kw_cm2']:10.5f}  {m['mirror_capture_pct']:8.2f}  {valid(p, NIB_D, NIB_ROC)}")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary()
    wall_loading_figure()
    sweep_figure([
        (np.linspace(1.0, 2.5, 16), lambda g, v: (design(g, length_m=v), NIB_D, NIB_ROC), "Length [m]", 1.0),
        (np.linspace(0.8, 1.4, 13), lambda g, v: (design(g, load_radius_m=v / 2), NIB_D, NIB_ROC), "Bore diameter [m]", 1.0),
        (np.linspace(1.2, 4.0, 15), lambda g, v: (design(g, mirror_roc_m=v), NIB_D, NIB_ROC), "Main mirror ROC [m]", 1.0),
    ], "Geometry sweeps, hardware otherwise fixed at the final design", "design_02_geometry_sweeps.png")
    sweep_figure([
        (np.linspace(0.10, 0.60, 16), lambda g, v: (design(g), v, NIB_ROC), "Nib diameter [mm]", 1000.0),
        (np.linspace(0.20, 1.00, 17), lambda g, v: (design(g), NIB_D, v), "Nib ROC [mm]", 1000.0),
        (np.linspace(0.05, 0.30, 14), lambda g, v: (design(g, effective_wall_reflectance=v), NIB_D, NIB_ROC), "Wall power reflectance [-]", 1.0),
    ], "Nib and wall-reflectance sweeps, hardware otherwise fixed at the final design", "design_03_nib_and_reflectance_sweeps.png")
    frequency_figure()
