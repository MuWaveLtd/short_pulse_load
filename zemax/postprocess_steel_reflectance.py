#!/usr/bin/env python3
"""Apply an effective cooled-steel bore-wall reflectance to ray histories.

This changes event weights only; it does not change ray paths or solve the
coolant thermal model. Each bore hit absorbs 1-R and reflects the remainder.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "generated_data" / "zemax" / "highres_sweep"
STEEL_OBJECTS = {2: "bore", 3: "front", 4: "rear", 5: "mirror", 6: "nib"}
DEFAULT_WALL_POWER_REFLECTANCE = 0.15


def result_tag(data):
    return (f"{float(data['guide_mm']):g}mm_{float(data['freq_ghz']):g}GHz_"
            f"L{float(data['length_mm']):g}_R{float(data['load_radius_mm']):g}_"
            f"mroc{float(data['mirror_roc_mm']):g}_nroc{float(data['nib_roc_mm']):g}_"
            f"nr{float(data['nib_radius_mm']):g}")


def weight_wall_events(raw_event_w, ray_id, object_id, reflectance):
    absorber = object_id == 2
    new_ray = np.r_[True, ray_id[1:] != ray_id[:-1]]
    absorber_before = np.cumsum(absorber, dtype=np.int64) - absorber
    prior_absorber_hits = absorber_before - np.maximum.accumulate(
        np.where(new_ray, absorber_before, 0))
    incident_w = raw_event_w * np.power(reflectance, prior_absorber_hits)
    absorbed_event_w = np.where(absorber, incident_w * (1.0 - reflectance), 0.0)
    return incident_w, absorbed_event_w


def process_case(path, output_dir, reflectance, pulse_s, case_axis):
    with np.load(path) as data:
        events = data["hit_records"]
        if not len(events):
            raise ValueError(f"No hit records in {path}")
        ray_id = events["ray_id"]
        interaction = events["interaction_index"].astype(np.int64)
        if np.any(ray_id[1:] < ray_id[:-1]) or np.any((ray_id[1:] == ray_id[:-1]) & (interaction[1:] < interaction[:-1])):
            events = events[np.lexsort((interaction, ray_id))]
            ray_id = events["ray_id"]
            interaction = events["interaction_index"].astype(np.int64)

        object_id = events["object_id"].astype(np.int64)
        input_power = float(data["input_power_w"])
        raw_event_w = input_power * events["power_fraction"].astype(np.float64)
        incident_w, absorbed_event_w = weight_wall_events(
            raw_event_w, ray_id, object_id, reflectance)
        if "guide_exit" in events.dtype.names:
            guide_exit = (object_id == 7) & events["guide_exit"].astype(bool)
        else:
            guide_exit = ((object_id == 7) &
                          (np.hypot(events["x_mm"], events["y_mm"]) <= float(data["guide_mm"]) / 2.0))
        raw_return_w = float(raw_event_w[guide_exit].sum())
        weighted_return_w = float(incident_w[guide_exit].sum())
        if not np.isclose(raw_return_w, float(data["returned_guide_power_w"]), rtol=1e-6):
            raise ValueError(f"Hit records do not reproduce guide return: {path.name}")

        last = np.r_[ray_id[1:] != ray_id[:-1], True]
        max_segments = int(data["max_segments"])
        cap = last & (interaction >= max_segments - 1) & (object_id != 7)
        record_cap_count = int(cap.sum())
        source_cap_count = int(data["rays_reaching_segment_cap"])
        source_cap_power_w = float(data["ray_weight_reaching_segment_cap_w"])

        z_edges, th_edges = data["z_edges"], data["th_edges"]
        nz, nth = len(z_edges) - 1, len(th_edges) - 1
        bore = object_id == 2
        zb = np.clip(np.searchsorted(z_edges, events["z_mm"][bore]) - 1, 0, nz - 1)
        theta = np.arctan2(events["y_mm"][bore], events["x_mm"][bore])
        tb = np.clip(np.searchsorted(th_edges, theta) - 1, 0, nth - 1)
        cell = zb * nth + tb
        cells = nz * nth
        incident_map = np.bincount(cell, weights=incident_w[bore], minlength=cells).reshape(nz, nth)
        absorbed_map = np.bincount(cell, weights=absorbed_event_w[bore], minlength=cells).reshape(nz, nth)
        order_bin = np.clip(interaction[bore] - 1, 0, max_segments - 1)
        per_order = np.bincount(order_bin * cells + cell, weights=incident_w[bore],
                                minlength=max_segments * cells).reshape(max_segments, nz, nth)
        area = (float(data["load_radius_mm"]) / 10.0
                * (np.diff(z_edges)[:, None] / 10.0) * np.diff(th_edges)[None, :])
        incident_density = incident_map / area
        absorbed_density = absorbed_map / area
        peak_order_density = (per_order / area[None, :, :]).max(axis=0)

        surface_incident = np.array([incident_w[object_id == key].sum() for key in STEEL_OBJECTS])
        surface_absorbed = np.array([absorbed_event_w[object_id == key].sum() for key in STEEL_OBJECTS])
        tag = result_tag(data)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / f"absorber_postprocessed_{tag}.npz",
            z_edges=z_edges, th_edges=th_edges,
            incident_bore_density_w_cm2=incident_density,
            absorbed_bore_density_w_cm2=absorbed_density,
            peak_single_interaction_bore_density_w_cm2=peak_order_density,
            surface_names=np.array(tuple(STEEL_OBJECTS.values())),
            surface_incident_power_w=surface_incident,
            surface_absorbed_power_w=surface_absorbed,
            wall_power_reflectance=reflectance, absorber_surface_object_id=2,
            input_power_w=input_power, pulse_duration_s=pulse_s,
            input_pulse_energy_j=input_power * pulse_s,
            raw_returned_guide_power_w=raw_return_w,
            weighted_returned_guide_power_w=weighted_return_w,
            absorbed_wall_encounter_sum_w=absorbed_event_w.sum(),
            source_reported_cap_power_w=source_cap_power_w,
            rays_used=int(data["rays_used"]), max_segments=max_segments,
            source_reported_cap_ray_count=source_cap_count,
            record_reconstructed_cap_ray_count=record_cap_count,
            guide_mm=float(data["guide_mm"]), freq_ghz=float(data["freq_ghz"]),
            length_mm=float(data["length_mm"]), load_radius_mm=float(data["load_radius_mm"]),
            mirror_roc_mm=float(data["mirror_roc_mm"]), nib_roc_mm=float(data["nib_roc_mm"]),
            nib_radius_mm=float(data["nib_radius_mm"]), axial_bins=nz, angular_bins=nth,
        )
        row = {
            "case": tag, "case_axis": case_axis, "guide_diameter_mm": float(data["guide_mm"]),
            "length_mm": float(data["length_mm"]), "load_radius_mm": float(data["load_radius_mm"]),
            "mirror_roc_mm": float(data["mirror_roc_mm"]), "rib_radius_mm": float(data["nib_radius_mm"]),
            "rib_roc_mm": float(data["nib_roc_mm"]), "rays_used": int(data["rays_used"]),
            "axial_bins": nz, "angular_bins": nth, "max_segments": max_segments,
            "source_reported_cap_ray_fraction": source_cap_count / max(int(data["rays_used"]), 1),
            "source_reported_cap_ray_count": source_cap_count,
            "record_reconstructed_cap_ray_count": record_cap_count,
            "source_reported_cap_power_kW": source_cap_power_w / 1e3,
            "source_reported_cap_energy_kJ": source_cap_power_w * pulse_s / 1e3,
            "input_power_kW": input_power / 1e3, "input_pulse_energy_kJ": input_power * pulse_s / 1e3,
            "wall_power_reflectance": reflectance,
            "raw_returned_guide_power_kW": raw_return_w / 1e3,
            "absorber_weighted_returned_guide_power_kW": weighted_return_w / 1e3,
            "absorber_weighted_returned_guide_energy_kJ": weighted_return_w * pulse_s / 1e3,
            "absorbed_wall_encounter_sum_kW": absorbed_event_w.sum() / 1e3,
            "absorbed_wall_encounter_sum_kJ": absorbed_event_w.sum() * pulse_s / 1e3,
            "bore_absorbed_power_kW": surface_absorbed[0] / 1e3,
            "bore_absorbed_energy_kJ": surface_absorbed[0] * pulse_s / 1e3,
            "peak_bore_incident_density_w_cm2": incident_density.max(),
            "peak_bore_absorbed_density_w_cm2": absorbed_density.max(),
            "source_converged_peak_bin": bool(data["converged"]),
            "source_peak_bin_relative_error": float(data["peak_bin_relative_error"]),
        }
        plotted = {"z_edges": z_edges, "th_edges": th_edges,
               "incident_density": incident_density, "absorbed_density": absorbed_density,
               "peak_order_density": peak_order_density}
        return row, plotted


def save_presentation(cases, output_path, pulse_s, reflectance):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = next((case for case in cases if case[0]["case_axis"] == "baseline"), cases[0])
    rows = [case[0] for case in cases]
    guides = sorted((row for row in rows if row["case_axis"] in ("baseline", "guide_diameter")
                     or len(rows) == 1),
                    key=lambda row: row["guide_diameter_mm"])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    z_edges = baseline[1]["z_edges"]
    th_edges = baseline[1]["th_edges"]
    density = baseline[1]["incident_density"]
    mesh = axes[0, 0].pcolormesh(z_edges / 1000.0, np.degrees(th_edges), density.T,
                                 shading="auto", cmap="inferno")
    fig.colorbar(mesh, ax=axes[0, 0], label="Incident power-density sum [W/cm²]")
    axes[0, 0].set(xlabel="Axial position from entrance [m]", ylabel="Azimuth [deg]",
                   title="Incident power at bore hits")
    peak_mesh = axes[0, 1].pcolormesh(z_edges / 1000.0, np.degrees(th_edges),
                                      baseline[1]["absorbed_density"].T,
                                      shading="auto", cmap="inferno")
    fig.colorbar(peak_mesh, ax=axes[0, 1], label="Absorbed power-density sum [W/cm²]")
    axes[0, 1].set(xlabel="Axial position from entrance [m]", ylabel="Azimuth [deg]",
                   title="Power deposited at bore hits")

    z_mid = 0.5 * (z_edges[1:] + z_edges[:-1]) / 1000.0
    axes[1, 0].step(z_mid, density.mean(axis=1), where="mid", label="Incident at bore hits")
    axes[1, 0].step(z_mid, baseline[1]["peak_order_density"].mean(axis=1), where="mid",
                    label="Peak single-interaction (reference)")
    absorption_axis = axes[1, 0].twinx()
    absorption_line = absorption_axis.step(
        z_mid, baseline[1]["absorbed_density"].mean(axis=1), where="mid",
        color="forestgreen", label="Absorbed at bore hits")
    absorption_axis.set_ylabel("Absorbed power density [W/cm²]")
    axes[1, 0].set(xlabel="Axial position from entrance [m]", ylabel="Raw-bin density [W/cm²]",
                   title="Baseline axial profiles (no smoothing)")
    axes[1, 0].grid(alpha=0.25)
    profile_lines, profile_labels = axes[1, 0].get_legend_handles_labels()
    axes[1, 0].legend(profile_lines + absorption_line,
                      profile_labels + ["Absorbed at bore hits"])

    guide = [row["guide_diameter_mm"] for row in guides]
    raw_energy = [row["raw_returned_guide_power_kW"] * pulse_s for row in guides]
    weighted_energy = [row["absorber_weighted_returned_guide_energy_kJ"] for row in guides]
    axes[1, 1].plot(guide, raw_energy, "o--", label="Perfect-mirror path")
    axes[1, 1].plot(guide, weighted_energy, "o-", label=f"Equivalent wall R={reflectance:g}")
    axes[1, 1].set(xlabel="Waveguide diameter [mm]", ylabel="Guide return per pulse [kJ]",
                   title="Returned pulse energy")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()

    fig.suptitle(f"100 kW flat-top, {pulse_s * 1000:g} ms (input {100 * pulse_s:g} kJ); "
                 f"effective cooled-steel wall R={reflectance:g}, A={1.0 - reflectance:g}")
    fig.text(0.5, -0.015,
             f"R/A apply at bore hits; other surfaces remain lossless. Paths stop at {baseline[0]['max_segments']} segments; not a coolant thermal solution.",
             ha="center", fontsize=9)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path,
                        help="output directory (default: absorber_postprocess_R<reflectance>)")
    parser.add_argument("--reflectance", type=float, default=DEFAULT_WALL_POWER_REFLECTANCE,
                        help="effective cooled-steel bore-wall power reflectance")
    parser.add_argument("--pulse-ms", type=float, default=100.0,
                        help="flat-top pulse duration used only to convert modeled power to energy")
    args = parser.parse_args()
    if not 0.0 <= args.reflectance <= 1.0:
        parser.error("--reflectance must be between 0 and 1")
    if args.pulse_ms <= 0.0:
        parser.error("--pulse-ms must be positive")
    inputs = sorted(args.input_dir.glob("geometric_raytrace_*.npz"))
    if not inputs:
        parser.error(f"No geometric ray-trace NPZ files found in {args.input_dir}")
    output_dir = args.out or DATA_DIR / f"absorber_postprocess_R{args.reflectance:g}"
    output_dir.mkdir(parents=True, exist_ok=True)

    axes = {}
    csv_path = args.input_dir / "geometry_sweep_summary.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                guide = float(row["guide_diameter_mm"])
                tag = (f"{guide:g}mm_28GHz_L{float(row['length_mm']):g}_R{float(row['load_radius_mm']):g}_"
                       f"mroc{float(row['mirror_roc_mm']):g}_nroc{float(row['rib_roc_mm']):g}_nr{float(row['rib_radius_mm']):g}")
                axes[tag] = row["case_axis"]

    pulse_s = args.pulse_ms / 1000.0
    cases = [process_case(path, output_dir, args.reflectance, pulse_s,
                          axes.get(path.stem.removeprefix("geometric_raytrace_"), "unknown"))
             for path in inputs]
    rows = [case[0] for case in cases]
    summary_path = output_dir / "absorber_reflectance_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_path = output_dir / "absorber_reflectance_presentation.png"
    save_presentation(cases, plot_path, pulse_s, args.reflectance)
    print(f"Processed {len(rows)} designs with wall R={args.reflectance:g}, A={1.0 - args.reflectance:g}; input pulse energy={rows[0]['input_pulse_energy_kJ']:.3f} kJ.")
    print(f"Wrote {summary_path}, {plot_path}, and {len(rows)} postprocessed maps under {output_dir}.")
    print("The original geometric NPZ files are unchanged; effective wall absorption is not a coolant thermal solution.")


if __name__ == "__main__":
    main()
