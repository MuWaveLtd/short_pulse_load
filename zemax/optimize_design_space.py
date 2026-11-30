#!/usr/bin/env python3
"""Run and rank a crossed 100 mm-guide dummy-load design-space screen."""
import argparse
import csv
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from postprocess_steel_reflectance import process_case

HERE = Path(__file__).resolve().parent
MODEL = HERE / "zemax_load_raytrace.py"
DEFAULT_OUTPUT = HERE.parent / "generated_data" / "zemax" / "design_space_100mm"
DEFAULT_WINDOWS_PYTHON = r"C:\Users\GabrielBlackett\zemax-venv\Scripts\python.exe"
WATER_DENSITY_KG_L = 0.997
WATER_CP_J_KG_K = 4180.0


def cell_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    midpoints = 0.5 * (values[1:] + values[:-1])
    return np.r_[values[0] - (midpoints[0] - values[0]), midpoints,
                 values[-1] + (values[-1] - midpoints[-1])]


def score_map(plotted, length_mm):
    z_edges = plotted["z_edges"]
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    profile = plotted["absorbed_density"].mean(axis=1)
    band_edges = np.arange(0.0, length_mm, 50.0)
    band_edges = np.r_[band_edges, float(length_mm)]
    bands = []
    for start, end in zip(band_edges[:-1], band_edges[1:]):
        overlap = np.maximum(0.0, np.minimum(z_edges[1:], end) - np.maximum(z_edges[:-1], start))
        valid = overlap > 0.0
        bands.append(float(np.average(profile[valid], weights=overlap[valid])))
    bands = np.asarray(bands)
    relative_steps = np.abs(np.diff(bands)) / np.maximum(0.5 * (bands[1:] + bands[:-1]), 1e-12)
    return {
        "peak_angle_averaged_absorbed_w_cm2": float(profile[z_mid < length_mm].max()),
        "peak_50mm_band_absorbed_w_cm2": float(bands.max()),
        "worst_adjacent_50mm_step_pct": float(relative_steps.max() * 100.0) if len(relative_steps) else 0.0,
        "total_variation_50mm_w_cm2": float(np.abs(np.diff(bands)).sum()),
    }


def run_trace(args, config, active_dir, log_path):
    model_win = subprocess.check_output(["wslpath", "-w", str(MODEL)], text=True).strip()
    out_win = subprocess.check_output(["wslpath", "-w", str(active_dir)], text=True).strip()
    model_args = [
        "--guide-mm", args.guide_mm, "--freq-ghz", args.freq_ghz,
        "--length-mm", config["length_mm"], "--load-radius-mm", config["radius_mm"],
        "--mirror-roc-mm", config["mirror_roc_mm"], "--nib-roc-mm", args.nib_roc_mm,
        "--nib-radius-mm", config["nib_radius_mm"], "--power-w", args.power_w,
        "--rays", args.rays, "--seed", args.seed, "--max-batches", args.max_batches,
        "--max-segments", args.max_segments, "--target-error", args.target_error,
        "--axial-bins", args.axial_bins, "--angular-bins", args.angular_bins,
        "--no-screenshots", "--out", out_win,
    ]
    rendered = " ".join(f"'{value:g}'" if isinstance(value, float) else f"'{value}'"
                        for value in model_args)
    command = (f"& '{args.windows_python}' '{model_win}' {rendered}; "
               "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }")
    completed = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command],
                               capture_output=True, text=True)
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"OpticStudio trace failed for {config}; see {log_path}")
    tag = (f"{args.guide_mm:g}mm_{args.freq_ghz:g}GHz_L{config['length_mm']:g}_"
           f"R{config['radius_mm']:g}_mroc{config['mirror_roc_mm']:g}_"
           f"nroc{args.nib_roc_mm:g}_nr{config['nib_radius_mm']:g}")
    return active_dir / f"geometric_raytrace_{tag}.npz"


def build_configs(args):
    cases = (("near_no_nib", 1.0), ("nib_75mm", 75.0))
    configs = []
    for length, radius, roc, (case_name, nib_radius) in itertools.product(
            args.lengths_mm, args.radii_mm, args.mirror_rocs_mm, cases):
        if roc <= radius - 10.0:
            raise ValueError(f"Mirror ROC {roc:g} mm must exceed clear radius {radius - 10:g} mm.")
        if nib_radius > radius - 10.0:
            raise ValueError(f"Nib radius {nib_radius:g} mm exceeds clear radius for load radius {radius:g} mm.")
        configs.append({"length_mm": length, "radius_mm": radius,
                        "mirror_roc_mm": roc, "nib_radius_mm": nib_radius,
                        "case": case_name})
    return configs


def write_thermal_options(output_dir, flow_l_s, ptfe_limit_c, ptfe_melt_c):
    rows = []
    for rise_c in (10.0, 20.0):
        capacity_kw = flow_l_s * WATER_DENSITY_KG_L * WATER_CP_J_KG_K * rise_c / 1000.0
        rows.append({"option": f"water deltaT {rise_c:g} C", "flow_l_s": flow_l_s,
                     "deltaT_c": rise_c, "heat_capacity_kw": capacity_kw,
                     "temperature_limit_c": "",
                     "interpretation": "Global calorimetric capacity; does not determine local peak temperature."})
    rows.extend((
        {"option": "PTFE service-temperature screening assumption", "flow_l_s": "",
         "deltaT_c": "", "heat_capacity_kw": "", "temperature_limit_c": ptfe_limit_c,
         "interpretation": "Verify grade/supplier limit; cannot convert to W/cm2 without wall and cooling thermal resistance."},
        {"option": "PTFE melting point (paper table)", "flow_l_s": "",
         "deltaT_c": "", "heat_capacity_kw": "", "temperature_limit_c": ptfe_melt_c,
         "interpretation": "Material failure point, not an operating limit."},
    ))
    path = output_dir / "thermal_limit_options.csv"
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return {row["option"]: float(row["heat_capacity_kw"])
            for row in rows if row["heat_capacity_kw"] != ""}


def save_design_plots(rows, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = ("near_no_nib", "nib_75mm")
    radii = sorted({row["load_radius_mm"] for row in rows})
    lengths = sorted({row["length_mm"] for row in rows})
    optimal = []
    for case in cases:
        for length in lengths:
            for radius in radii:
                group = [row for row in rows if row["case"] == case
                         and row["length_mm"] == length and row["load_radius_mm"] == radius]
                optimal.append(min(group, key=lambda row: (
                    row["peak_50mm_band_absorbed_w_cm2"],
                    row["absorber_weighted_returned_guide_power_kW"])))

    optimal_path = output_dir / "optimal_mirror_curvature_by_length_case.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for ax, case, title in zip(axes, cases, ("Near-no-nib", "75 mm nib mirror")):
        for radius in radii:
            selected = sorted((row for row in optimal if row["case"] == case
                               and row["load_radius_mm"] == radius), key=lambda row: row["length_mm"])
            ax.plot([row["length_mm"] for row in selected],
                    [row["mirror_roc_mm"] for row in selected], marker="o",
                    label=f"Load radius {radius:g} mm")
        ax.set(xlabel="Axial load length [mm]", ylabel="Optimal sampled mirror ROC [mm]",
               title=title, xticks=lengths)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Best sampled ROC minimizes peak 50 mm azimuth-averaged absorbed density")
    fig.savefig(optimal_path, dpi=180)
    plt.close(fig)

    radii_edges, length_edges = cell_edges(radii), cell_edges(lengths)
    heatmap_path = output_dir / "peak_absorbed_density_design_space.png"
    shared_vmax = max(row["peak_50mm_band_absorbed_w_cm2"] for row in optimal)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    images = []
    for ax, case, title in zip(axes, cases, ("Near-no-nib", "75 mm nib mirror")):
        matrix = np.empty((len(lengths), len(radii)))
        selected_matrix = [[None for _ in radii] for _ in lengths]
        for row in optimal:
            if row["case"] == case:
                iy, ix = lengths.index(row["length_mm"]), radii.index(row["load_radius_mm"])
                matrix[iy, ix] = row["peak_50mm_band_absorbed_w_cm2"]
                selected_matrix[iy][ix] = row
        image = ax.pcolormesh(radii_edges, length_edges, matrix, shading="flat", cmap="inferno",
                      vmin=0.0, vmax=shared_vmax)
        images.append(image)
        for iy, length in enumerate(lengths):
            for ix, radius in enumerate(radii):
                row = selected_matrix[iy][ix]
                ax.text(radius, length, f"{matrix[iy, ix]:.1f}\nROC {row['mirror_roc_mm']:g}",
                        ha="center", va="center", color="white", fontsize=7)
        ax.set(xlabel="Load inside radius [mm]", ylabel="Axial length [mm]",
               title=title, xticks=radii, yticks=lengths)
    fig.colorbar(images[0], ax=axes, label="Peak 50 mm absorbed density [W/cm2]")
    fig.suptitle("100 mm guide, 28 GHz, 100 kW; color shows best sampled ROC")
    fig.savefig(heatmap_path, dpi=180)
    plt.close(fig)

    optimal_path_csv = output_dir / "optimal_design_by_length_radius_case.csv"
    with optimal_path_csv.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=optimal[0].keys())
        writer.writeheader()
        writer.writerows(optimal)
    return heatmap_path, optimal_path, optimal_path_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--windows-python", default=DEFAULT_WINDOWS_PYTHON)
    parser.add_argument("--guide-mm", type=float, default=100.0)
    parser.add_argument("--freq-ghz", type=float, default=28.0)
    parser.add_argument("--power-w", type=float, default=100000.0)
    parser.add_argument("--pulse-ms", type=float, default=100.0)
    parser.add_argument("--radii-mm", type=float, nargs="+", default=(125.0, 200.0, 300.0, 400.0),
                        help="Inside load radii; 125 mm is the requested 250 mm diameter case.")
    parser.add_argument("--lengths-mm", type=float, nargs="+", default=(1000.0, 1250.0, 1500.0, 1750.0, 2000.0))
    parser.add_argument("--mirror-rocs-mm", type=float, nargs="+", default=(750.0, 1500.0, 2500.0, 4000.0, 6000.0))
    parser.add_argument("--nib-roc-mm", type=float, default=500.0)
    parser.add_argument("--rays", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument("--max-segments", type=int, default=128)
    parser.add_argument("--axial-bins", type=int, default=240)
    parser.add_argument("--angular-bins", type=int, default=144)
    parser.add_argument("--target-error", type=float, default=0.10)
    parser.add_argument("--wall-reflectance", type=float, default=0.15)
    parser.add_argument("--water-flow-l-s", type=float, default=0.7,
                        help="Paper-reported nominal flow used for thermal screening.")
    parser.add_argument("--ptfe-limit-c", type=float, default=260.0,
                        help="Screening assumption only; verify the PTFE grade/supplier limit.")
    parser.add_argument("--ptfe-melting-point-c", type=float, default=327.0)
    parser.add_argument("--list-only", action="store_true", help="Validate and print the design grid without tracing.")
    args = parser.parse_args()
    if not 0.0 <= args.wall_reflectance <= 1.0:
        parser.error("--wall-reflectance must be between 0 and 1")
    configs = build_configs(args)
    print(f"Designs: {len(configs)} ({len(args.lengths_mm)} lengths x {len(args.radii_mm)} radii x "
          f"{len(args.mirror_rocs_mm)} ROCs x 2 nib cases)")
    if args.list_only:
        for config in configs:
            print(config)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    maps_dir = args.out / "absorber_maps"
    logs_dir = args.out / "trace_logs"
    maps_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    capacities = write_thermal_options(args.out, args.water_flow_l_s,
                                       args.ptfe_limit_c, args.ptfe_melting_point_c)
    capacity_10 = capacities["water deltaT 10 C"]
    capacity_20 = capacities["water deltaT 20 C"]
    rows = []
    for index, config in enumerate(configs, 1):
        tag = (f"{config['case']}_L{config['length_mm']:g}_R{config['radius_mm']:g}_"
               f"mroc{config['mirror_roc_mm']:g}")
        print(f"[{index}/{len(configs)}] {tag}")
        with tempfile.TemporaryDirectory(prefix="zemax_design_", dir=args.out) as temp:
            active = Path(temp)
            raw_path = run_trace(args, config, active, logs_dir / f"{tag}.log")
            row, plotted = process_case(raw_path, maps_dir, args.wall_reflectance,
                                        args.pulse_ms / 1000.0, config["case"])
        row.update({"case": config["case"], "load_radius_mm": config["radius_mm"],
                    "load_diameter_mm": 2.0 * config["radius_mm"],
                    "nib_radius_mm": config["nib_radius_mm"],
                    "nib_roc_mm": args.nib_roc_mm,
                    "guide_mm": args.guide_mm, "frequency_ghz": args.freq_ghz,
                    "input_power_kw": args.power_w / 1000.0,
                    "wall_power_reflectance": args.wall_reflectance})
        row.update(score_map(plotted, config["length_mm"]))
        absorbed_kw = row["absorbed_wall_encounter_sum_kW"]
        row["water_dT10_feasible"] = absorbed_kw <= capacity_10
        row["water_dT20_feasible"] = absorbed_kw <= capacity_20
        rows.append(row)
        print(f"    peak50={row['peak_50mm_band_absorbed_w_cm2']:.3f} W/cm2; "
              f"return={row['absorber_weighted_returned_guide_power_kW']:.3f} kW; "
              f"cap={row['source_reported_cap_ray_fraction']:.1%}")

    metrics_path = args.out / "design_space_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    heatmap_path, roc_path, optimum_path = save_design_plots(rows, args.out)
    print(f"Wrote {metrics_path}, {heatmap_path}, {roc_path}, {optimum_path}, and thermal_limit_options.csv")
    print("The heatmap shows the best sampled ROC per cell; it is a screening result, not a thermal safety certification.")


if __name__ == "__main__":
    main()
