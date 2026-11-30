#!/usr/bin/env python3
"""Generate 100 kW short-pulse geometry and frequency sweeps.

The paper-method loading curve is the axial gradient of the Eq. (4) annular
power-flow series, divided by cylinder circumference. Treat it as a comparison
proxy, not a validated thermal solution.
"""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from short_pulse_load_scoper_tkinter import (
    C0,
    Inputs,
    beam_radius_from_q,
    calculate_model,
    calculate_paper_quasi_optical,
    centered_aperture_transmission,
    transform_convex_mirror,
)


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent / "generated_data" / "analytical"
BASE = Inputs(power_w=100e3, pulse_s=0.100, frequency_hz=28e9)
BOUNCES = BASE.max_interactions


def annular_power_flow(power_w, beam_radius_m, cylinder_radius_m, reflectance):
    bounce = np.arange(1, BOUNCES + 1, dtype=float)[:, None]
    inner = (bounce - 1.0) * cylinder_radius_m
    outer = bounce * cylinder_radius_m
    annulus = np.exp(-2.0 * (inner / beam_radius_m[None, :]) ** 2) - np.exp(
        -2.0 * (outer / beam_radius_m[None, :]) ** 2
    )
    return power_w * np.sum(reflectance ** (bounce - 1.0) * annulus, axis=0)


def flow_profile(p, nib_diameter_m=None, nib_roc_m=None):
    optics = calculate_model(p)
    z = optics["z_m"]

    if nib_diameter_m is None:
        paper = calculate_paper_quasi_optical(p)
        flow = paper["power_flow_w"]
    else:
        if nib_roc_m is None:
            raise ValueError("A nib ROC is required when a nib diameter is set.")
        nib_radius = nib_diameter_m / 2.0
        if not 0.0 < nib_radius < p.mirror_clear_radius_m:
            raise ValueError("Nib radius must be positive and smaller than the main mirror aperture.")
        if p.beam_offset_m != 0.0:
            raise ValueError("The two-branch nib approximation requires a centered beam.")

        wavelength = C0 / p.frequency_hz
        # The nib sits on the main surface and its apex protrudes toward the entrance.
        protrusion = ((nib_roc_m - np.sqrt(nib_roc_m**2 - nib_radius**2))
                      - (p.mirror_roc_m - np.sqrt(p.mirror_roc_m**2 - nib_radius**2)))
        reflected_distance = np.maximum(p.length_m - protrusion - z, 0.0)
        nib_q0 = transform_convex_mirror(optics["q_mirror"] - protrusion, nib_roc_m)
        nib_w = beam_radius_from_q(nib_q0 + reflected_distance, wavelength)
        mirror_spot = optics["w_mirror_m"]
        transmitted_at_mirror = p.power_w * optics["input_transmission"]
        mirror_fraction = centered_aperture_transmission(
            p.mirror_clear_radius_m, mirror_spot
        )
        nib_fraction = centered_aperture_transmission(nib_radius, mirror_spot)
        main_power = transmitted_at_mirror * (mirror_fraction - nib_fraction)
        nib_power = transmitted_at_mirror * nib_fraction
        main_flow = annular_power_flow(
            main_power, optics["w_ref_m"], p.load_radius_m,
            p.effective_wall_reflectance,
        )
        nib_flow = annular_power_flow(
            nib_power, nib_w, p.load_radius_m, p.effective_wall_reflectance
        )
        flow = main_flow + nib_flow
    return optics, z, flow


def metrics(p, nib_diameter_m=None, nib_roc_m=None):
    optics, z, flow = flow_profile(p, nib_diameter_m, nib_roc_m)
    loading = np.gradient(flow, z) / (2.0 * np.pi * p.load_radius_m)
    return {
        "return_pct": 100.0 * flow[0] / p.power_w,
        "flow_mirror_kw": flow[-1] / 1e3,
        "flow_change_kw": (flow[-1] - flow[0]) / 1e3,
        "peak_proxy_kw_cm2": float(np.max(loading)) / 1e7,
        "min_proxy_kw_cm2": float(np.min(loading)) / 1e7,
        "mirror_capture_pct": 100.0 * optics["input_transmission"] * optics["mirror_transmission"],
    }


def sweep_rows():
    rows = []

    def add(name, values, make_input, unit):
        for value in values:
            p = make_input(float(value))
            result = metrics(p)
            rows.append({"sweep": name, "value": value, "unit": unit,
                         "nib_roc_m": None, **result})

    add("cylinder_diameter", np.linspace(0.25, 0.80, 24),
        lambda value: replace(BASE, load_radius_m=value / 2), "m")
    add("length", np.linspace(0.50, 3.00, 26),
        lambda value: replace(BASE, length_m=value), "m")
    add("main_mirror_roc", np.linspace(0.25, 1.00, 24),
        lambda value: replace(BASE, mirror_roc_m=value), "m")
    add("main_mirror_clear_diameter", np.linspace(0.20, 0.50, 24),
        lambda value: replace(BASE, mirror_clear_radius_m=value / 2), "m")
    add("wall_reflectance", np.linspace(0.03, 0.30, 24),
        lambda value: replace(BASE, effective_wall_reflectance=value), "fraction")
    add("frequency", np.linspace(28e9, 200e9, 40),
        lambda value: replace(BASE, frequency_hz=value), "Hz")
    for nib_roc in (0.050, 0.100, 0.200, 0.400):
        max_diameter = min(0.140, 1.9 * nib_roc)
        for diameter in np.linspace(0.010, max_diameter, 27):
            rows.append({
                "sweep": "nib_diameter",
                "value": diameter,
                "unit": "m",
                "nib_roc_m": nib_roc,
                **metrics(BASE, diameter, nib_roc),
            })
    return rows


def plot_sweep(ax, x, rows, xlabel, title):
    returns = [row["return_pct"] for row in rows]
    peaks = [row["peak_proxy_kw_cm2"] for row in rows]
    ax.plot(x, returns, color="tab:blue", lw=1.8, label="Eq. 5 entrance return [%]")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Entrance return [%]", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.25)
    ax.set_title(title)
    right = ax.twinx()
    right.plot(x, peaks, color="tab:red", lw=1.8, label="Peak loading proxy")
    right.set_ylabel("Peak loading proxy [kW/cm²]", color="tab:red")
    right.tick_params(axis="y", labelcolor="tab:red")


def make_geometry_plot(rows):
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    cases = [
        ("cylinder_diameter", "Diameter [mm]", "Cylinder diameter"),
        ("length", "Length [m]", "Cylinder length"),
        ("main_mirror_roc", "Main mirror ROC [mm]", "Main mirror curvature"),
        ("main_mirror_clear_diameter", "Mirror clear diameter [mm]", "Main mirror aperture"),
        ("wall_reflectance", "Wall power reflectance [-]", "Equivalent wall reflectance"),
    ]
    for ax, (name, label, title) in zip(axes.flat, cases):
        subset = [row for row in rows if row["sweep"] == name]
        x = np.asarray([row["value"] for row in subset], dtype=float)
        if name in ("cylinder_diameter", "main_mirror_roc", "main_mirror_clear_diameter"):
            x *= 1000.0
        if name == "main_mirror_clear_diameter":
            ax.plot(x, [row["mirror_capture_pct"] for row in subset], color="tab:green",
                    label="Input × mirror capture")
            spot_diameter = 2000.0 * calculate_model(BASE)["w_mirror_m"]
            ax.axvline(spot_diameter, color="black", ls="--", lw=1,
                       label="Clear diameter = 2w at mirror")
            ax.set(xlabel=label, ylabel="Captured input power [%]", title=title)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            continue
        plot_sweep(ax, x, subset, label, title)
    ax = axes.flat[-1]
    subset = [row for row in rows if row["sweep"] == "cylinder_diameter"]
    x = np.asarray([row["value"] for row in subset]) * 1000.0
    ax.plot(x, [row["flow_change_kw"] for row in subset], color="tab:green")
    ax.set(xlabel="Cylinder diameter [mm]", ylabel="Eq. 4 axial flow change [kW]",
           title="Flow change along body (not total absorbed power)")
    ax.grid(alpha=0.25)
    fig.suptitle("Paper quasi-optical sweeps | 100 kW, 100 ms, 28 GHz", fontsize=14)
    fig.savefig(OUTPUT_DIR / "paper_method_geometry_sweeps.png", dpi=180)


def make_frequency_plot(rows):
    subset = [row for row in rows if row["sweep"] == "frequency"]
    frequency = np.asarray([row["value"] for row in subset]) / 1e9
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, constrained_layout=True)
    axes[0].plot(frequency, [row["return_pct"] for row in subset], color="tab:blue")
    axes[0].set_ylabel("Eq. 5 return [%]")
    axes[1].plot(frequency, [row["peak_proxy_kw_cm2"] for row in subset], color="tab:red")
    axes[1].set_ylabel("Peak loading proxy\n[kW/cm²]")
    axes[2].plot(frequency, [row["mirror_capture_pct"] for row in subset], color="tab:green")
    axes[2].set_ylabel("Input × mirror\ncapture [%]")
    axes[2].set_xlabel("Frequency [GHz]")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.axvline(28, color="black", ls="--", lw=0.8)
    fig.suptitle("Frequency sweep, fixed baseline geometry\nL=1.5 m, D=400 mm, mirror ROC=500 mm, clear D=360 mm, w0=25 mm\nWall reflectance held at 0.15; no material dispersion; 28 GHz paraxial warning applies", fontsize=11)
    fig.savefig(OUTPUT_DIR / "paper_method_frequency_sweep_28_to_200GHz.png", dpi=180)


def make_nib_plot(rows):
    nib_rocs = (0.050, 0.100, 0.200, 0.400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    no_nib = metrics(BASE)
    for roc in nib_rocs:
        subset = [row for row in rows
                  if row["sweep"] == "nib_diameter" and row["nib_roc_m"] == roc]
        diameters = np.asarray([row["value"] for row in subset]) * 1000.0
        label = "Nib ROC {:.0f} mm".format(roc * 1000)
        axes[0].plot(diameters, [row["return_pct"] for row in subset], label=label)
        axes[1].plot(diameters, [row["peak_proxy_kw_cm2"] for row in subset], label=label)
    axes[0].axhline(no_nib["return_pct"], color="black", ls="--", label="No nib")
    axes[1].axhline(no_nib["peak_proxy_kw_cm2"], color="black", ls="--", label="No nib")
    axes[0].set(xlabel="Central nib diameter [mm]", ylabel="Eq. 5 entrance return [%]", title="Return power")
    axes[1].set(xlabel="Central nib diameter [mm]", ylabel="Peak loading proxy [kW/cm²]", title="Axial loading proxy")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Two-branch spherical-nib approximation | 100 kW, 100 ms, 28 GHz", fontsize=12)
    fig.text(0.5, -0.01, "Nib splits the centered Gaussian by circular aperture fraction; diffraction and joined-surface fields are not modeled.", ha="center", fontsize=8)
    fig.savefig(OUTPUT_DIR / "paper_method_dispersing_nib_sweep.png", dpi=180, bbox_inches="tight")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = sweep_rows()
    with (OUTPUT_DIR / "paper_method_sweep_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    make_geometry_plot(rows)
    make_frequency_plot(rows)
    make_nib_plot(rows)
    print("Generated geometry, frequency, and nib sweep plots plus paper_method_sweep_data.csv")
    print("Fixed frequency-sweep design: L=1.5 m, cylinder D=400 mm, main ROC=500 mm, clear D=360 mm, input waist=25 mm.")
    print("Nib sweep: diameter 10-140 mm; nib ROC 50, 100, 200, 400 mm. This is a branch approximation.")


if __name__ == "__main__":
    main()