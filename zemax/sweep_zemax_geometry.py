#!/usr/bin/env python3
"""Run a geometric dummy-load dimension screen using OpticStudio."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np


BASE = {
    "length_mm": 1500.0,
    "guide_mm": 63.5,
    "load_radius_mm": 400.0,
    "mirror_roc_mm": 2000.0,
    "rib_radius_mm": 150.0,
    "rib_roc_mm": 500.0,
}
PARAMETERS = tuple(BASE)


def result_tag(config, freq_ghz):
    return (f"{config['guide_mm']:g}mm_{freq_ghz:g}GHz_L{config['length_mm']:g}_R{config['load_radius_mm']:g}_"
            f"mroc{config['mirror_roc_mm']:g}_nroc{config['rib_roc_mm']:g}_nr{config['rib_radius_mm']:g}")


def read_result(path, case_axis):
    with np.load(path) as data:
        surfaces = dict(zip(data["surface_names"].astype(str), data["surface_incident_power_w"]))
        counts = dict(zip(data["encounter_names"].astype(str), data["encounter_counts"]))
        cumulative_density = data["incident_weighted_hit_density_w_cm2"]
        peak_density = data["peak_single_interaction_bore_density_w_cm2"]
        return {
            "case_axis": case_axis,
            "length_mm": float(data["length_mm"]),
            "guide_diameter_mm": float(data["guide_mm"]),
            "load_radius_mm": float(data["load_radius_mm"]),
            "mirror_roc_mm": float(data["mirror_roc_mm"]),
            "rib_radius_mm": float(data["nib_radius_mm"]),
            "rib_roc_mm": float(data["nib_roc_mm"]),
            "rays_used": int(data["rays_used"]),
            "axial_bins": int(data["axial_bins"]),
            "angular_bins": int(data["angular_bins"]),
            "max_segments": int(data["max_segments"]),
            "rays_reaching_segment_cap": int(data["rays_reaching_segment_cap"]),
            "ray_weight_reaching_segment_cap_kW": float(data["ray_weight_reaching_segment_cap_w"]) / 1000.0,
            "input_power_w": float(data["input_power_w"]),
            "converged": bool(data["converged"]),
            "peak_bin_relative_error": float(data["peak_bin_relative_error"]),
            "wall_hits": int(counts["bore"]),
            "wall_incident_encounter_kW": float(surfaces["bore"]) / 1000.0,
            "entrance_plate_hits": int(counts["front"]),
            "entrance_plate_incident_encounter_kW": float(surfaces["front"]) / 1000.0,
            "rear_plate_hits": int(counts["rear"]),
            "rear_plate_incident_encounter_kW": float(surfaces["rear"]) / 1000.0,
            "main_mirror_hits": int(counts["mirror"]),
            "main_mirror_incident_encounter_kW": float(surfaces["mirror"]) / 1000.0,
            "nib_hits": int(counts["nib"]),
            "nib_incident_encounter_kW": float(surfaces["nib"]) / 1000.0,
            "returned_port_hits": int(counts["returned_port"]),
            "returned_port_ray_power_kW": float(data["returned_port_power_w"]) / 1000.0,
            "returned_guide_hits": int(data["returned_guide_hits"]),
            "returned_guide_ray_power_kW": float(data["returned_guide_power_w"]) / 1000.0,
            "worst_case_peak_angle_average_wall_density_W_cm2": float(peak_density.mean(axis=1).max()),
            "worst_case_peak_angular_wall_density_W_cm2": float(peak_density.max()),
            "cumulative_encounter_peak_angle_average_W_cm2": float(cumulative_density.mean(axis=1).max()),
            "cumulative_encounter_peak_angular_W_cm2": float(cumulative_density.max()),
        }


def build_cases(guide_diameters, lengths, load_radii, mirror_rocs, rib_radii, rib_rocs, near_no_rib_radius):
    cases = []
    seen = set()

    def add(axis, updates):
        config = {**BASE, **updates}
        key = tuple(config[name] for name in PARAMETERS)
        if key not in seen:
            seen.add(key)
            cases.append({"axis": axis, "config": config})

    add("baseline", {})
    for guide in guide_diameters:
        add("guide_diameter", {"guide_mm": guide})
    for length in lengths:
        add("length", {"length_mm": length})
    for radius in load_radii:
        add("load_radius", {"load_radius_mm": radius})
    for roc in mirror_rocs:
        add("main_mirror_roc", {"mirror_roc_mm": roc})
    add("rib_grid", {"rib_radius_mm": near_no_rib_radius, "rib_roc_mm": BASE["rib_roc_mm"]})
    for radius in rib_radii:
        for roc in rib_rocs:
            add("rib_grid", {"rib_radius_mm": radius, "rib_roc_mm": roc})
    return cases


def rows_for_main_effect(rows, parameter):
    columns = {"guide_mm": "guide_diameter_mm", "length_mm": "length_mm",
               "load_radius_mm": "load_radius_mm", "mirror_roc_mm": "mirror_roc_mm",
               "rib_radius_mm": "rib_radius_mm", "rib_roc_mm": "rib_roc_mm"}
    column = columns[parameter]
    selected = [row for row in rows
                if all(np.isclose(row[columns[name]], BASE[name])
                       for name in PARAMETERS if name != parameter)]
    return sorted(selected, key=lambda row: row[column])


def save_summary_plot(rows, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors = (
        ("guide_mm", "guide_diameter_mm", "Waveguide diameter [mm]"),
        ("length_mm", "length_mm", "Load length [mm]"),
        ("load_radius_mm", "load_radius_mm", "Load inside radius [mm]"),
        ("mirror_roc_mm", "mirror_roc_mm", "Main mirror ROC [mm]"),
        ("rib_radius_mm", "rib_radius_mm", "Rib radius [mm]"),
        ("rib_roc_mm", "rib_roc_mm", "Rib ROC [mm]"),
    )
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    for ax, (parameter, column, xlabel) in zip(axes.flat, factors):
        selected = rows_for_main_effect(rows, parameter)
        x = [row[column] for row in selected]
        y = [row["worst_case_peak_angle_average_wall_density_W_cm2"] for row in selected]
        ax.plot(x, y, marker="o", color="tab:blue")
        ax.set(xlabel=xlabel, ylabel="Peak axial-bin angle-averaged density [W/cm²]")
        ax.grid(alpha=0.25)
    fig.suptitle("One-factor geometric screen; all other dimensions held at baseline")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def save_rib_plot(rows, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [row for row in rows
                if np.isclose(row["length_mm"], BASE["length_mm"])
                and np.isclose(row["guide_diameter_mm"], BASE["guide_mm"])
                and np.isclose(row["load_radius_mm"], BASE["load_radius_mm"])
                and np.isclose(row["mirror_roc_mm"], BASE["mirror_roc_mm"])]
    radii = sorted({row["rib_radius_mm"] for row in selected})
    rocs = sorted({row["rib_roc_mm"] for row in selected})
    metrics = (("worst_case_peak_angle_average_wall_density_W_cm2", "Peak axial-bin angle-averaged density [W/cm²]"),
               ("returned_guide_ray_power_kW", "Guide-aperture return [kW]"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, (key, title) in zip(axes, metrics):
        matrix = np.full((len(radii), len(rocs)), np.nan)
        for row in selected:
            iy = radii.index(row["rib_radius_mm"])
            ix = rocs.index(row["rib_roc_mm"])
            matrix[iy, ix] = row[key]
        image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(rocs)), [f"{value:g}" for value in rocs])
        ax.set_yticks(range(len(radii)), [f"{value:g}" for value in radii])
        ax.set(xlabel="Rib ROC [mm]", ylabel="Rib radius [mm]", title=title)
        for iy in range(len(radii)):
            for ix in range(len(rocs)):
                if np.isfinite(matrix[iy, ix]):
                    ax.text(ix, iy, f"{matrix[iy, ix]:.2f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax)
    fig.suptitle("Rib-radius/curvature grid; 1 mm is the near-no-rib reference")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "generated_data" / "zemax" / "highres_sweep")
    ap.add_argument("--freq-ghz", type=float, default=28.0)
    ap.add_argument("--power-w", type=float, default=100e3)
    ap.add_argument("--guide-diameters-mm", type=float, nargs="+", default=(40.0, 50.0, 63.5, 75.0, 90.0, 100.0))
    ap.add_argument("--lengths-mm", type=float, nargs="+", default=(1000.0, 1250.0, 1500.0, 1750.0, 2000.0))
    ap.add_argument("--load-radii-mm", type=float, nargs="+", default=(250.0, 300.0, 350.0, 400.0, 450.0, 475.0))
    ap.add_argument("--mirror-rocs-mm", type=float, nargs="+", default=(1000.0, 1600.0, 2000.0, 3000.0, 4000.0))
    ap.add_argument("--rib-radii-mm", type=float, nargs="+", default=(75.0, 150.0, 225.0))
    ap.add_argument("--rib-rocs-mm", type=float, nargs="+", default=(300.0, 500.0, 800.0))
    ap.add_argument("--near-no-rib-radius-mm", type=float, default=1.0)
    ap.add_argument("--rays", type=int, default=100000)
    ap.add_argument("--max-batches", type=int, default=3)
    ap.add_argument("--max-segments", type=int, default=64)
    ap.add_argument("--axial-bins", type=int, default=240)
    ap.add_argument("--angular-bins", type=int, default=144)
    ap.add_argument("--target-error", type=float, default=0.10)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = Path(__file__).with_name("zemax_load_raytrace.py")
    rows = []
    designs = build_cases(args.guide_diameters_mm, args.lengths_mm, args.load_radii_mm,
                          args.mirror_rocs_mm, args.rib_radii_mm, args.rib_rocs_mm,
                          args.near_no_rib_radius_mm)
    for index, case in enumerate(designs, start=1):
        config = case["config"]
        tag = result_tag(config, args.freq_ghz)
        command = [sys.executable, str(model_path),
                   "--guide-mm", str(config["guide_mm"]), "--freq-ghz", str(args.freq_ghz),
                   "--power-w", str(args.power_w), "--length-mm", str(config["length_mm"]),
                   "--load-radius-mm", str(config["load_radius_mm"]),
                   "--mirror-roc-mm", str(config["mirror_roc_mm"]),
                   "--nib-roc-mm", str(config["rib_roc_mm"]),
                   "--nib-radius-mm", str(config["rib_radius_mm"]),
                   "--rays", str(args.rays), "--max-batches", str(args.max_batches),
                   "--max-segments", str(args.max_segments), "--target-error", str(args.target_error),
                   "--axial-bins", str(args.axial_bins), "--angular-bins", str(args.angular_bins),
                   "--no-screenshots", "--out", str(args.out)]
        log_path = args.out / f"run_{tag}.log"
        print(f"[{index}/{len(designs)}] {case['axis']}: {tag}")
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            raise RuntimeError(f"OpticStudio run failed; see {log_path}")
        result_path = args.out / f"geometric_raytrace_{tag}.npz"
        row = read_result(result_path, case["axis"])
        rows.append(row)
        cap_fraction = row["rays_reaching_segment_cap"] / max(row["rays_used"], 1)
        print(f"    peak sampled wall bin {row['worst_case_peak_angular_wall_density_W_cm2']:.3f} W/cm^2; "
              f"guide return {row['returned_guide_ray_power_kW']:.3f} kW; "
              f"segment-cap rays {cap_fraction:.1%}")

    summary_path = args.out / "geometry_sweep_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_path = args.out / "geometry_sweep_main_effects.png"
    rib_plot_path = args.out / "geometry_sweep_rib_grid.png"
    save_summary_plot(rows, plot_path)
    save_rib_plot(rows, rib_plot_path)
    print(f"\nWrote {summary_path}, {plot_path}, and {rib_plot_path}")
    print("Incident encounter sums include repeated hits; peak bins are maxima across sampled interaction order.")
    print("Guide returns and encounter sums are segment-cap limited where rays reach the configured cap.")
    print("No reflectance, absorption, or loss model was applied.")


if __name__ == "__main__":
    main()