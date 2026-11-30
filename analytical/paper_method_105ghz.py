#!/usr/bin/env python3
"""Paper-faithful quasi-optical model for the 105 GHz short-pulse dummy load.

Implements the method flow from Xiong et al. (Plasma Sci. Technol. 24 (2022)
105601): reflected Gaussian-beam branches (main mirror body + small spherical
mirror), Eq. (4) annular reflection series, and Eq. (5) reflectivity.

The paper replaces angle-dependent PTFE reflection T(theta) with a fixed
equivalent Tr. This module does the same in the core calculation and reports a
separate Fresnel diagnostic for comparison.
"""
from __future__ import annotations

import argparse
import math
import unittest
from dataclasses import dataclass

import numpy as np

from short_pulse_load_scoper_tkinter import (
    C0,
    Inputs,
    beam_radius_from_q,
    calculate_paper_quasi_optical,
    fresnel_power_reflectance,
    q_from_waist,
    transform_convex_mirror,
)


def _integrate(y, x):
    return np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)


@dataclass
class PaperMethodInputs:
    # Paper operating point and geometry.
    frequency_hz: float = 105e9
    incident_power_w: float = 500e3
    pulse_s: float = 1.0
    load_length_m: float = 1.5
    load_radius_m: float = 0.125  # ~250 mm diameter

    # Entrance Gaussian (1/e^2 intensity radius).
    waist_radius_m: float | None = None
    waist_position_m: float | None = None

    # Two-mirror split: main mirror annulus + central small spherical mirror.
    # The paper does not report enough dimensions to set these independently.
    main_mirror_roc_m: float | None = None
    main_mirror_clear_radius_m: float | None = None
    small_mirror_roc_m: float | None = None
    small_mirror_radius_m: float | None = None
    include_small_mirror: bool = True

    # Paper method material model: fixed equivalent PTFE reflectance Tr.
    ptfe_equivalent_reflectance: float = 0.20
    max_reflections: int = 64
    axial_nodes: int = 1401

    # Fresnel diagnostic settings (not used by the core paper calculation).
    ptfe_refractive_index: float = 1.356
    ptfe_loss_tangent: float = 0.002
    nominal_incidence_deg: float = 45.0
    s_fraction: float = 0.5

    def validate(self):
        required = {
            "Waist radius [m]": self.waist_radius_m,
            "Waist position [m]": self.waist_position_m,
            "Main mirror ROC [m]": self.main_mirror_roc_m,
            "Main mirror clear radius [m]": self.main_mirror_clear_radius_m,
            "Small mirror ROC [m]": self.small_mirror_roc_m,
            "Small mirror radius [m]": self.small_mirror_radius_m,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                "Provide independently sourced values for: " + ", ".join(missing)
            )
        positive = {
            "Frequency [Hz]": self.frequency_hz,
            "Incident power [W]": self.incident_power_w,
            "Pulse [s]": self.pulse_s,
            "Load length [m]": self.load_length_m,
            "Load radius [m]": self.load_radius_m,
            "Waist radius [m]": self.waist_radius_m,
            "Main mirror ROC [m]": self.main_mirror_roc_m,
            "Main mirror clear radius [m]": self.main_mirror_clear_radius_m,
            "Small mirror ROC [m]": self.small_mirror_roc_m,
            "Small mirror radius [m]": self.small_mirror_radius_m,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.axial_nodes < 11:
            raise ValueError("Axial nodes must be at least 11.")
        if self.max_reflections < 1:
            raise ValueError("Maximum reflections must be at least 1.")
        if not 0.0 <= self.ptfe_equivalent_reflectance < 1.0:
            raise ValueError("Equivalent PTFE reflectance Tr must be in [0, 1).")
        if self.main_mirror_clear_radius_m > self.load_radius_m:
            raise ValueError("Main mirror clear radius must not exceed load radius.")
        if self.small_mirror_radius_m >= self.main_mirror_clear_radius_m:
            raise ValueError("Small mirror radius must be smaller than the main clear radius.")
        if not 0.0 <= self.s_fraction <= 1.0:
            raise ValueError("S-polarized fraction must be in [0, 1].")
        if not 0.0 <= self.nominal_incidence_deg < 90.0:
            raise ValueError("Nominal incidence angle must be in [0, 90).")


def _gaussian_inside_radius(radius_m: float, beam_radius_m: float) -> float:
    return float(1.0 - math.exp(-2.0 * radius_m**2 / beam_radius_m**2))


def _branch_power_split(p: PaperMethodInputs, mirror_beam_radius_m: float):
    inside_main = _gaussian_inside_radius(p.main_mirror_clear_radius_m, mirror_beam_radius_m)
    inside_small = _gaussian_inside_radius(p.small_mirror_radius_m, mirror_beam_radius_m)
    small_fraction = inside_small if p.include_small_mirror else 0.0
    main_fraction = inside_main - small_fraction
    clipped_fraction = 1.0 - inside_main
    if main_fraction < 0.0:
        raise ValueError("Small mirror fraction exceeds main mirror capture fraction.")
    return main_fraction, small_fraction, clipped_fraction


def _power_flow_eq4(power_w: float, beam_radius_m: np.ndarray, cavity_radius_m: float, tr: float, max_reflections: int):
    n = np.arange(1, max_reflections + 1, dtype=float)[:, None]
    inner = (n - 1.0) * cavity_radius_m
    outer = n * cavity_radius_m
    annulus_fraction = np.exp(-(inner / beam_radius_m[None, :]) ** 2) - np.exp(
        -(outer / beam_radius_m[None, :]) ** 2
    )
    return power_w * np.sum((tr**n) * annulus_fraction, axis=0)


def _reflected_branch_beam(
    wavelength_m: float,
    q_at_mirror: complex,
    mirror_roc_m: float,
    length_m: float,
    z_m: np.ndarray,
):
    q_reflected_0 = transform_convex_mirror(q_at_mirror, mirror_roc_m)
    s = length_m - z_m  # mirror -> entrance
    w = beam_radius_from_q(q_reflected_0 + s, wavelength_m)
    return q_reflected_0, w


def calculate_paper_method_two_mirror(p: PaperMethodInputs):
    """Calculate Eq. (4)/(5) with two mirror branches and fixed equivalent PTFE Tr."""
    p.validate()
    wavelength = C0 / p.frequency_hz

    q_in = q_from_waist(p.waist_radius_m, p.waist_position_m, wavelength)
    q_at_mirror = q_in + p.load_length_m
    w_mirror = float(beam_radius_from_q(q_at_mirror, wavelength))

    main_fraction, small_fraction, clipped_fraction = _branch_power_split(p, w_mirror)
    main_power = p.incident_power_w * main_fraction
    small_power = p.incident_power_w * small_fraction

    z = np.linspace(0.0, p.load_length_m, p.axial_nodes)  # entrance -> mirror

    q_main, w_main = _reflected_branch_beam(
        wavelength, q_at_mirror, p.main_mirror_roc_m, p.load_length_m, z
    )
    main_flow = _power_flow_eq4(
        main_power,
        np.asarray(w_main, dtype=float),
        p.load_radius_m,
        p.ptfe_equivalent_reflectance,
        p.max_reflections,
    )

    if p.include_small_mirror and small_power > 0.0:
        q_small, w_small = _reflected_branch_beam(
            wavelength, q_at_mirror, p.small_mirror_roc_m, p.load_length_m, z
        )
        small_flow = _power_flow_eq4(
            small_power,
            np.asarray(w_small, dtype=float),
            p.load_radius_m,
            p.ptfe_equivalent_reflectance,
            p.max_reflections,
        )
    else:
        q_small, w_small = complex(np.nan, np.nan), np.full_like(z, np.nan)
        small_flow = np.zeros_like(z)

    total_flow = main_flow + small_flow
    reflectivity = float(total_flow[0] / p.incident_power_w)  # Eq. (5)
    wall_loading = np.gradient(total_flow, z) / (2.0 * math.pi * p.load_radius_m)
    absorbed_by_wall_proxy = float(
        _integrate(wall_loading * (2.0 * math.pi * p.load_radius_m), z)
    )

    eps_complex = complex(p.ptfe_refractive_index**2, -p.ptfe_loss_tangent * p.ptfe_refractive_index**2)
    fresnel_mixed, fresnel_s, fresnel_p = fresnel_power_reflectance(
        eps_complex, p.nominal_incidence_deg, p.s_fraction
    )

    return {
        "inputs": p,
        "wavelength_m": wavelength,
        "z_m": z,
        "mirror_spot_radius_m": w_mirror,
        "main_branch_power_w": main_power,
        "small_branch_power_w": small_power,
        "clipped_before_reflection_w": p.incident_power_w * clipped_fraction,
        "main_flow_w": main_flow,
        "small_flow_w": small_flow,
        "total_flow_w": total_flow,
        "reflectivity": reflectivity,
        "return_power_w": float(total_flow[0]),
        "flow_at_mirror_w": float(total_flow[-1]),
        "wall_loading_w_m2": wall_loading,
        "absorbed_by_wall_proxy_w": absorbed_by_wall_proxy,
        "ptfe_reflectance_tr": p.ptfe_equivalent_reflectance,
        "ptfe_absorptance_tr": 1.0 - p.ptfe_equivalent_reflectance,
        "fresnel_mixed_nominal": fresnel_mixed,
        "fresnel_s_nominal": fresnel_s,
        "fresnel_p_nominal": fresnel_p,
        "q_reflected_main": q_main,
        "q_reflected_small": q_small,
        "w_reflected_main_m": w_main,
        "w_reflected_small_m": w_small,
    }


def compare_with_existing_single_mirror(paper_result):
    p = paper_result["inputs"]
    legacy = Inputs(
        length_m=p.load_length_m,
        load_radius_m=p.load_radius_m,
        mirror_roc_m=p.main_mirror_roc_m,
        mirror_clear_radius_m=p.main_mirror_clear_radius_m,
        power_w=p.incident_power_w,
        pulse_s=p.pulse_s,
        frequency_hz=p.frequency_hz,
        waist_radius_m=p.waist_radius_m,
        waist_z_m=p.waist_position_m,
        effective_wall_reflectance=p.ptfe_equivalent_reflectance,
        max_interactions=p.max_reflections,
    )
    legacy_result = calculate_paper_quasi_optical(legacy)
    return {
        "legacy_return_fraction": legacy_result["return_fraction"],
        "legacy_return_power_w": legacy_result["return_power_w"],
        "legacy_flow_at_mirror_w": float(legacy_result["power_flow_w"][-1]),
        "legacy_peak_loading_w_m2": float(np.max(legacy_result["wall_loading_w_m2"])),
        "new_return_fraction": paper_result["reflectivity"],
        "new_return_power_w": paper_result["return_power_w"],
        "new_flow_at_mirror_w": paper_result["flow_at_mirror_w"],
        "new_peak_loading_w_m2": float(np.max(paper_result["wall_loading_w_m2"])),
    }


def compare_with_paper_reported_reflectivity(p: PaperMethodInputs):
    with_small = calculate_paper_method_two_mirror(
        PaperMethodInputs(**{**p.__dict__, "include_small_mirror": True})
    )
    without_small = calculate_paper_method_two_mirror(
        PaperMethodInputs(**{**p.__dict__, "include_small_mirror": False})
    )
    target_with_small = 0.0196
    target_without_small = 0.0459
    return {
        "with_small": with_small["reflectivity"],
        "without_small": without_small["reflectivity"],
        "target_with_small": target_with_small,
        "target_without_small": target_without_small,
        "with_small_error_pct_points": 100.0 * (with_small["reflectivity"] - target_with_small),
        "without_small_error_pct_points": 100.0 * (without_small["reflectivity"] - target_without_small),
    }


def save_comparison_plot(p: PaperMethodInputs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_small = calculate_paper_method_two_mirror(
        PaperMethodInputs(**{**p.__dict__, "include_small_mirror": True})
    )
    without_small = calculate_paper_method_two_mirror(
        PaperMethodInputs(**{**p.__dict__, "include_small_mirror": False})
    )
    comparison = compare_with_paper_reported_reflectivity(p)
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

    ax = axes[0]
    for result, label, color in (
        (with_small, "With small mirror", "tab:blue"),
        (without_small, "Without small mirror", "tab:orange"),
    ):
        ax.plot(
            result["z_m"] * 1e3,
            result["wall_loading_w_m2"] / 1e7,
            label=label,
            color=color,
            lw=2,
        )
    ax.set(
        xlabel="Axial position from entrance [mm]",
        ylabel="Wall-loading proxy [kW/cm²]",
        title="Calculated axial profile",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(2)
    width = 0.24
    model_values = np.array([comparison["with_small"], comparison["without_small"]]) * 100
    qo_values = np.array([1.96, 4.59])
    ray_values = np.array([0.90, 4.78])
    ax.bar(x - width, model_values, width, label="This code", color="tab:blue")
    ax.bar(x, qo_values, width, label="Paper quasi-optical", color="tab:green")
    ax.bar(x + width, ray_values, width, label="Paper ray tracing", color="tab:gray")
    ax.set_xticks(x, ["With small\nmirror", "Without small\nmirror"])
    ax.set(ylabel="Entrance reflectivity [%]", title="Reflectivity comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7)
    for xs, values in ((x - width, model_values), (x, qo_values), (x + width, ray_values)):
        for xpos, value in zip(xs, values):
            ax.annotate(f"{value:.2f}", (xpos, value), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7)

    ax = axes[2]
    peak_values = [
        float(np.max(with_small["wall_loading_w_m2"])) / 1e7,
        0.178,
        0.094,
    ]
    peak_labels = ["This code\n(proxy)", "Paper quasi-\noptical", "Paper ray-\ntracing"]
    bars = ax.bar(
        peak_labels,
        peak_values,
        color=["tab:blue", "tab:green", "tab:gray"],
        width=0.65,
    )
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set(ylabel="Peak density / loading proxy [kW/cm²]", title="Reported peak context")
    ax.grid(axis="y", alpha=0.25)
    figure.suptitle(
        f"105 GHz paper-method comparison | Tr={p.ptfe_equivalent_reflectance:.2f}",
        fontsize=13,
    )
    figure.text(
        0.5,
        -0.035,
        "Mirror and beam geometry are user supplied and are not fitted to the paper. "
        "Loading profiles are code-derived proxies. "
        "Paper peak values: 0.178 / 0.094 kW/cm² (quasi-optical / ray tracing).",
        ha="center",
        fontsize=8,
    )
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def _print_summary(result):
    p = result["inputs"]
    print("Paper quasi-optical two-mirror implementation")
    print(f"Frequency [GHz]:                    {p.frequency_hz/1e9:10.3f}")
    print(f"Incident power [kW]:                {p.incident_power_w/1e3:10.3f}")
    print(f"Cavity diameter [mm]:               {2*p.load_radius_m*1e3:10.3f}")
    print(f"Mirror spot radius [mm]:            {result['mirror_spot_radius_m']*1e3:10.3f}")
    print(f"Equivalent PTFE Tr [-]:             {result['ptfe_reflectance_tr']:10.4f}")
    print(f"Equivalent PTFE absorption [-]:     {result['ptfe_absorptance_tr']:10.4f}")
    print(f"Fresnel mixed (nominal) [-]:        {result['fresnel_mixed_nominal']:10.4f}")
    print(f"Main branch power [kW]:             {result['main_branch_power_w']/1e3:10.3f}")
    print(f"Small branch power [kW]:            {result['small_branch_power_w']/1e3:10.3f}")
    print(f"Pre-mirror clipped power [kW]:      {result['clipped_before_reflection_w']/1e3:10.3f}")
    print(f"Eq. (5) reflectivity [%]:           {100*result['reflectivity']:10.3f}")
    print(f"Return power at entrance [kW]:      {result['return_power_w']/1e3:10.3f}")
    print(f"Flow at mirror plane [kW]:          {result['flow_at_mirror_w']/1e3:10.3f}")
    print(f"Peak wall-loading proxy [kW/cm^2]:  {np.max(result['wall_loading_w_m2'])/1e7:10.4f}")
    print(f"Absorbed-wall proxy [kW]:           {result['absorbed_by_wall_proxy_w']/1e3:10.3f}")


class PaperMethodTests(unittest.TestCase):
    def inputs(self, **overrides):
        geometry = {
            "waist_radius_m": 0.025,
            "waist_position_m": 0.0,
            "main_mirror_roc_m": 0.90,
            "main_mirror_clear_radius_m": 0.125,
            "small_mirror_roc_m": 0.060,
            "small_mirror_radius_m": 0.040,
        }
        return PaperMethodInputs(**(geometry | overrides))

    def test_requires_explicit_beam_and_mirror_geometry(self):
        with self.assertRaisesRegex(ValueError, "independently sourced"):
            calculate_paper_method_two_mirror(PaperMethodInputs())

    def test_reflectivity_is_bounded(self):
        r = calculate_paper_method_two_mirror(self.inputs())
        self.assertGreaterEqual(r["reflectivity"], 0.0)
        self.assertLessEqual(r["reflectivity"], 1.0)

    def test_lower_equivalent_reflectance_lowers_return(self):
        a = calculate_paper_method_two_mirror(self.inputs(ptfe_equivalent_reflectance=0.10))
        b = calculate_paper_method_two_mirror(self.inputs(ptfe_equivalent_reflectance=0.20))
        self.assertLess(a["reflectivity"], b["reflectivity"])

    def test_small_mirror_branch_is_only_enabled_when_requested(self):
        with_small = calculate_paper_method_two_mirror(self.inputs(include_small_mirror=True))
        without_small = calculate_paper_method_two_mirror(self.inputs(include_small_mirror=False))
        self.assertGreater(with_small["small_branch_power_w"], 0.0)
        self.assertEqual(without_small["small_branch_power_w"], 0.0)


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PaperMethodTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run module unit tests and exit.")
    parser.add_argument("--tr", type=float, default=0.20, help="Equivalent PTFE reflectance Tr for the paper method.")
    parser.add_argument("--waist-radius-mm", type=float, help="Independently sourced Gaussian waist radius [mm].")
    parser.add_argument("--waist-position-mm", type=float, help="Waist position from load entrance [mm].")
    parser.add_argument("--main-mirror-roc-mm", type=float, help="Main mirror radius of curvature [mm].")
    parser.add_argument("--main-mirror-clear-radius-mm", type=float, help="Main mirror clear radius [mm].")
    parser.add_argument("--small-mirror-roc-mm", type=float, help="Small mirror radius of curvature [mm].")
    parser.add_argument("--small-mirror-radius-mm", type=float, help="Small mirror radius [mm].")
    parser.add_argument("--no-small-mirror", action="store_true", help="Disable the central small spherical mirror branch.")
    parser.add_argument("--compare-legacy", action="store_true", help="Compare with the existing single-mirror Eq. (4) implementation.")
    parser.add_argument("--plot", metavar="PATH", help="Save a comparison plot to PATH.")
    args = parser.parse_args()

    if args.test:
        raise SystemExit(0 if run_tests() else 1)

    geometry = (
        args.waist_radius_mm,
        args.waist_position_mm,
        args.main_mirror_roc_mm,
        args.main_mirror_clear_radius_mm,
        args.small_mirror_roc_mm,
        args.small_mirror_radius_mm,
    )
    if any(value is None for value in geometry):
        parser.error(
            "supply all six independently sourced beam and mirror dimensions; "
            "the paper does not report enough geometry for an independent default"
        )
    inputs = PaperMethodInputs(
        ptfe_equivalent_reflectance=args.tr,
        include_small_mirror=not args.no_small_mirror,
        waist_radius_m=args.waist_radius_mm / 1000,
        waist_position_m=args.waist_position_mm / 1000,
        main_mirror_roc_m=args.main_mirror_roc_mm / 1000,
        main_mirror_clear_radius_m=args.main_mirror_clear_radius_mm / 1000,
        small_mirror_roc_m=args.small_mirror_roc_mm / 1000,
        small_mirror_radius_m=args.small_mirror_radius_mm / 1000,
    )
    result = calculate_paper_method_two_mirror(inputs)
    _print_summary(result)

    if args.compare_legacy:
        comp = compare_with_existing_single_mirror(result)
        print("\nComparison vs existing single-mirror Eq. (4) path")
        print(f"Legacy return [%]:                  {100*comp['legacy_return_fraction']:10.3f}")
        print(f"Two-mirror return [%]:              {100*comp['new_return_fraction']:10.3f}")
        print(f"Legacy peak proxy [kW/cm^2]:        {comp['legacy_peak_loading_w_m2']/1e7:10.4f}")
        print(f"Two-mirror peak proxy [kW/cm^2]:    {comp['new_peak_loading_w_m2']/1e7:10.4f}")

    paper_comp = compare_with_paper_reported_reflectivity(inputs)
    print("\nComparison vs paper-reported quasi-optical reflectivity (Fig. 10)")
    print(f"With small mirror [%]:               {100*paper_comp['with_small']:10.3f}")
    print(f"Target with small mirror [%]:        {100*paper_comp['target_with_small']:10.3f}")
    print(f"With-small error [pct-points]:       {paper_comp['with_small_error_pct_points']:10.3f}")
    print(f"Without small mirror [%]:            {100*paper_comp['without_small']:10.3f}")
    print(f"Target without small mirror [%]:     {100*paper_comp['target_without_small']:10.3f}")
    print(f"Without-small error [pct-points]:    {paper_comp['without_small_error_pct_points']:10.3f}")
    if args.plot:
        plot_path = save_comparison_plot(inputs, args.plot)
        print(f"\nComparison plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
