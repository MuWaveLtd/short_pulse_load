#!/usr/bin/env python3
"""Short-pulse dummy-load Gaussian scoping tool.

Reduced-order, non-ray-tracing model for early concept selection.
Beam radius w is always the 1/e^2 intensity radius.

Physics:
* Fundamental circular Gaussian beam in vacuum/air, M^2 = 1.
* Complex q propagation and a paraxial convex spherical mirror.
* Mirror input is positive radius-of-curvature magnitude; f = -Rm/2.
* The reflected propagation coordinate s is positive from mirror to entrance.
* Circular-aperture clipping, including transverse beam offset.
* Fresnel reflection for an ideal homogeneous lossy half-space.
* Separate user-entered effective wall power reflectance.
* Energy-conserving, discrete-interaction axial deposition estimate.

This is a scoping model, not a replacement for detailed RF, ray-tracing,
thermal, stress, boiling, or protection-system verification.
"""
from __future__ import annotations

import argparse
import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

C0 = 299_792_458.0
CP_WATER = 4180.0
RHO_WATER = 997.0


def integrate(y, x):
    return np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)


def beam_radius_from_q(q, wavelength_m):
    q = np.asarray(q, dtype=complex)
    im = np.imag(1.0 / q)
    if np.any(im >= 0.0):
        raise ValueError("Invalid q parameter: Im(1/q) must be negative.")
    return np.sqrt(-wavelength_m / (math.pi * im))


def wavefront_radius_from_q(q):
    real = np.real(1.0 / np.asarray(q, dtype=complex))
    out = np.full_like(real, np.inf, dtype=float)
    np.divide(1.0, real, out=out, where=np.abs(real) > 1e-15)
    return out


def q_from_waist(w0_m, waist_z_m, wavelength_m):
    z_r = math.pi * w0_m**2 / wavelength_m
    return complex(-waist_z_m, z_r)


def q_from_plane(w_m, wavefront_radius_m, wavelength_m):
    inv_r = 0.0 if math.isinf(wavefront_radius_m) else 1.0 / wavefront_radius_m
    inv_q = complex(inv_r, -wavelength_m / (math.pi * w_m**2))
    return 1.0 / inv_q


def transform_convex_mirror(q_incident, mirror_roc_m):
    """Transform q at a normal-incidence convex spherical mirror.

    Sign convention: mirror_roc_m is a positive magnitude, reflected coordinate
    points away from the mirror, and f = -Rm/2. Thus 1/q_out=1/q_in-1/f.
    """
    focal_length = -mirror_roc_m / 2.0
    return 1.0 / (1.0 / q_incident - 1.0 / focal_length)


def centered_aperture_transmission(radius_m, beam_w_m):
    return float(1.0 - math.exp(-2.0 * radius_m**2 / beam_w_m**2))


def offset_aperture_transmission(radius_m, beam_w_m, offset_m, nr=320, nphi=360):
    if offset_m == 0.0:
        return centered_aperture_transmission(radius_m, beam_w_m)
    r = np.linspace(0.0, radius_m, nr)
    phi = np.linspace(0.0, 2.0 * math.pi, nphi, endpoint=False)
    rr = r[:, None]
    x = rr * np.cos(phi)[None, :]
    y = rr * np.sin(phi)[None, :]
    intensity = 2.0 / (math.pi * beam_w_m**2) * np.exp(
        -2.0 * ((x - offset_m) ** 2 + y**2) / beam_w_m**2
    )
    angular_integral = intensity.mean(axis=1) * 2.0 * math.pi
    return float(np.clip(integrate(angular_integral * r, r), 0.0, 1.0))


def fresnel_power_reflectance(eps_r_complex, incidence_deg, s_fraction):
    theta = math.radians(incidence_deg)
    n1 = 1.0 + 0j
    n2 = np.sqrt(eps_r_complex)
    sin_t = n1 * math.sin(theta) / n2
    cos_t = np.sqrt(1.0 - sin_t**2)
    if np.real(cos_t) < 0:
        cos_t = -cos_t
    ci = math.cos(theta)
    rs = (n1 * ci - n2 * cos_t) / (n1 * ci + n2 * cos_t)
    rp = (n2 * ci - n1 * cos_t) / (n2 * ci + n1 * cos_t)
    rs2, rp2 = abs(rs) ** 2, abs(rp) ** 2
    mixed = s_fraction * rs2 + (1.0 - s_fraction) * rp2
    return float(np.clip(mixed, 0.0, 1.0)), float(rs2), float(rp2)


def spherical_sag(radius_coordinate_m, roc_m):
    r = np.asarray(radius_coordinate_m, dtype=float)
    if np.any(np.abs(r) > roc_m):
        raise ValueError("Mirror clear radius cannot exceed spherical radius of curvature.")
    return roc_m - np.sqrt(roc_m**2 - r**2)


@dataclass
class Inputs:
    length_m: float = 1.5
    load_radius_m: float = 0.200
    waveguide_radius_m: float = 0.050
    mirror_roc_m: float = 0.500
    mirror_clear_radius_m: float = 0.180
    power_w: float = 500e3
    pulse_s: float = 0.100
    frequency_hz: float = 105e9
    beam_mode: str = "waist"
    waist_radius_m: float = 0.025
    waist_z_m: float = 0.0
    plane_radius_m: float = 0.025
    plane_wavefront_radius_m: float = math.inf
    beam_offset_m: float = 0.0
    envelope_multiple: float = 2.0
    eps_real: float = 2.05
    eps_loss: float = 0.002
    incidence_deg: float = 45.0
    s_fraction: float = 0.5
    effective_wall_reflectance: float = 0.15
    interaction_pitch_m: float = 0.250
    max_interactions: int = 8
    circumferential_peaking: float = 3.0
    water_volume_l: float = 5.0
    water_flow_l_min: float = 42.0

    def validate(self):
        positive = {
            "Load length [m]": self.length_m,
            "Load radius [m]": self.load_radius_m,
            "Waveguide radius [m]": self.waveguide_radius_m,
            "Mirror ROC [m]": self.mirror_roc_m,
            "Mirror clear radius [m]": self.mirror_clear_radius_m,
            "Power [W]": self.power_w,
            "Pulse [s]": self.pulse_s,
            "Frequency [Hz]": self.frequency_hz,
            "Interaction pitch [m]": self.interaction_pitch_m,
            "Water volume [L]": self.water_volume_l,
            "Water flow [L/min]": self.water_flow_l_min,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.waveguide_radius_m >= self.load_radius_m:
            raise ValueError("Waveguide radius must be smaller than load radius.")
        if self.mirror_clear_radius_m > self.mirror_roc_m:
            raise ValueError("Mirror clear radius must not exceed mirror ROC.")
        if not 0 <= self.effective_wall_reflectance < 1:
            raise ValueError("Effective wall reflectance [-] must be in [0, 1).")
        if not 0 <= self.s_fraction <= 1:
            raise ValueError("S-polarised fraction [-] must be in [0, 1].")
        if not 0 <= self.incidence_deg < 90:
            raise ValueError("Incidence angle [deg] must be in [0, 90).")
        if self.max_interactions < 1:
            raise ValueError("Maximum interactions [-] must be at least 1.")
        if self.beam_mode == "waist" and self.waist_radius_m <= 0:
            raise ValueError("Waist radius [m] must be greater than zero.")
        if self.beam_mode == "plane" and self.plane_radius_m <= 0:
            raise ValueError("Entrance beam radius [m] must be greater than zero.")


def calculate_model(p: Inputs):
    p.validate()
    lam = C0 / p.frequency_hz
    q0 = (q_from_waist(p.waist_radius_m, p.waist_z_m, lam)
          if p.beam_mode == "waist"
          else q_from_plane(p.plane_radius_m, p.plane_wavefront_radius_m, lam))
    w_input = float(beam_radius_from_q(q0, lam))
    q_m = q0 + p.length_m
    w_m = float(beam_radius_from_q(q_m, lam))
    q_r0 = transform_convex_mirror(q_m, p.mirror_roc_m)

    z_r_reflected = float(np.imag(q_r0))
    waist_distance_s = -float(np.real(q_r0))
    w0_reflected = math.sqrt(lam * z_r_reflected / math.pi)

    n = 1401
    s = np.linspace(0.0, p.length_m, n)  # mirror -> entrance
    z = p.length_m - s                   # entrance -> mirror
    q_ref = q_r0 + s
    w_ref = beam_radius_from_q(q_ref, lam)
    z_inc = np.linspace(0.0, p.length_m, n)
    w_inc = beam_radius_from_q(q0 + z_inc, lam)

    input_t = offset_aperture_transmission(p.waveguide_radius_m, w_input, p.beam_offset_m)
    mirror_t = offset_aperture_transmission(p.mirror_clear_radius_m, w_m, p.beam_offset_m)
    power_after_apertures = p.power_w * input_t * mirror_t

    # First interception. F_out is the unbounded Gaussian fraction outside the cylinder.
    # Newly intercepted power is only a valid approximation until the first substantial clip.
    f_out = np.exp(-2.0 * (p.load_radius_m / w_ref) ** 2)
    newly = np.zeros_like(f_out)
    newly[0] = f_out[0]
    newly[1:] = np.clip(np.diff(f_out), 0.0, None)
    total_first_fraction = min(float(newly.sum()), 1.0)
    if newly.sum() > 1.0:
        newly /= newly.sum()
    first_hit_energy = power_after_apertures * newly  # bin power [W]

    # Discrete reduced-order repeated interactions. A reflected share is shifted toward
    # the entrance by the user-entered axial interaction pitch. Energy leaving beyond
    # the entrance is counted as returned/residual, not silently rescaled.
    dz = s[1] - s[0]
    shift = max(1, int(round(p.interaction_pitch_m / dz)))
    rho = p.effective_wall_reflectance
    deposited_bins = np.zeros_like(s)
    active = first_hit_energy.copy()
    returned_w = power_after_apertures * max(0.0, 1.0 - total_first_fraction)
    interaction_deposits = []
    for _ in range(p.max_interactions):
        absorbed = (1.0 - rho) * active
        deposited_bins += absorbed
        interaction_deposits.append(float(absorbed.sum()))
        reflected = rho * active
        next_active = np.zeros_like(active)
        if shift < len(active):
            next_active[shift:] = reflected[:-shift]
            returned_w += float(reflected[-shift:].sum())
        else:
            returned_w += float(reflected.sum())
        active = next_active
    remaining_w = float(active.sum())

    p_per_axial_m_s = deposited_bins / dz
    q_avg_s = p_per_axial_m_s / (2.0 * math.pi * p.load_radius_m)
    q_peak_s = p.circumferential_peaking * q_avg_s
    order = np.argsort(z)

    rho_f, rs, rp = fresnel_power_reflectance(
        complex(p.eps_real, -p.eps_loss), p.incidence_deg, p.s_fraction
    )
    deposited_w = float(deposited_bins.sum())
    clipped_input_w = p.power_w * (1.0 - input_t)
    clipped_mirror_w = p.power_w * input_t * (1.0 - mirror_t)
    balance = clipped_input_w + clipped_mirror_w + deposited_w + returned_w + remaining_w

    envelope = p.envelope_multiple * w_ref
    hit = np.where(envelope >= p.load_radius_m)[0]
    z_hit = float(z[hit[0]]) if len(hit) else None
    water_mass = p.water_volume_l / 1000.0 * RHO_WATER
    pulse_dt = deposited_w * p.pulse_s / (water_mass * CP_WATER)
    mdot = p.water_flow_l_min / 60_000.0 * RHO_WATER
    steady_dt = deposited_w / (mdot * CP_WATER)

    warnings = []
    divergence_half_angle = lam / (math.pi * w0_reflected)
    if divergence_half_angle > 0.2:
        warnings.append("Reflected Gaussian divergence exceeds 0.2 rad; paraxial accuracy is questionable.")
    if w_m / p.mirror_roc_m > 0.15:
        warnings.append("w_m/Rm > 0.15; spherical aberration and finite-sag effects may be significant.")
    if p.mirror_clear_radius_m / p.mirror_roc_m > 0.35:
        warnings.append("Mirror clear radius/Rm > 0.35; thin-element spherical-mirror approximation is weak.")
    if p.beam_offset_m > 0:
        warnings.append("Beam offset is used for clipping only; off-axis mirror astigmatism is not modelled.")
    if float(f_out.max()) > 0.2:
        warnings.append("More than 20% of the unbounded Gaussian crosses the wall; post-clipping field is no longer Gaussian.")
    if abs(rho_f - rho) > 0.10:
        warnings.append("Effective liner reflectance differs by >0.10 from the ideal single-interface Fresnel estimate.")

    return {
        "inputs": p, "lambda_m": lam, "q_input": q0, "q_mirror": q_m,
        "q_reflected": q_r0, "w_input_m": w_input, "w_mirror_m": w_m,
        "w0_reflected_m": w0_reflected, "zr_reflected_m": z_r_reflected,
        "reflected_waist_distance_m": waist_distance_s,
        "z_inc_m": z_inc, "w_inc_m": w_inc,
        "z_m": z[order], "w_ref_m": w_ref[order],
        "power_density_w_m2": q_peak_s[order],
        "power_per_m_w_m": p_per_axial_m_s[order],
        "input_transmission": input_t, "mirror_transmission": mirror_t,
        "fresnel_mixed": rho_f, "fresnel_s": rs, "fresnel_p": rp,
        "deposited_w": deposited_w, "returned_w": returned_w,
        "remaining_w": remaining_w, "input_clipped_w": clipped_input_w,
        "mirror_clipped_w": clipped_mirror_w, "power_balance_w": balance,
        "balance_error_w": balance - p.power_w, "z_hit_m": z_hit,
        "pulse_energy_j": p.power_w * p.pulse_s,
        "water_pulse_dt_c": pulse_dt, "water_steady_dt_c": steady_dt,
        "interaction_deposits_w": interaction_deposits,
        "warnings": warnings,
    }


def calculate_paper_quasi_optical(p: Inputs):
    """Evaluate the annular-reflection series in Xiong et al., Eq. (4).

    The returned power-flow gradient divided by cylinder circumference is a
    derived axial loading proxy, not a separately validated wall-loss solution.
    Annulus n of the unfolded beam has met the wall n-1 times, so it carries
    rho**(n-1); this reproduces the paper's 4.6% return and 0.18 kW/cm2 together.
    """
    r = calculate_model(p)
    z = r["z_m"]
    w = r["w_ref_m"]
    bounce = np.arange(1, p.max_interactions + 1, dtype=float)[:, None]
    inner_radius = (bounce - 1.0) * p.load_radius_m
    outer_radius = bounce * p.load_radius_m
    annulus_fraction = (
        np.exp(-2.0 * (inner_radius / w[None, :]) ** 2)
        - np.exp(-2.0 * (outer_radius / w[None, :]) ** 2)
    )
    rho = p.effective_wall_reflectance
    power_after_apertures = p.power_w * r["input_transmission"] * r["mirror_transmission"]
    power_flow = power_after_apertures * np.sum(rho ** (bounce - 1.0) * annulus_fraction, axis=0)
    wall_loading = np.gradient(power_flow, z) / (2.0 * math.pi * p.load_radius_m)
    warnings = []
    if np.any(wall_loading < 0.0):
        warnings.append("Eq. (4) power-flow gradient becomes negative; it is not a nonnegative local-heating profile.")
    return {
        "z_m": z,
        "power_flow_w": power_flow,
        "return_power_w": float(power_flow[0]),
        "return_fraction": float(power_flow[0] / p.power_w),
        "wall_loading_w_m2": wall_loading,
        "net_axial_power_change_w": float(power_flow[-1] - power_flow[0]),
        "warnings": warnings,
    }


class PhysicsTests(unittest.TestCase):
    def test_q_radius_matches_direct_formula(self):
        lam, w0 = 2.855e-3, 0.025
        zr = math.pi * w0**2 / lam
        for z in (0.0, 0.2, 1.5):
            q = complex(z, zr)
            got = float(beam_radius_from_q(q, lam))
            expected = w0 * math.sqrt(1.0 + (z / zr) ** 2)
            self.assertAlmostEqual(got, expected, places=13)

    def test_free_space_q(self):
        lam, w0, d = 0.003, 0.02, 0.7
        q0 = q_from_waist(w0, 0.0, lam)
        self.assertAlmostEqual(float(beam_radius_from_q(q0 + d, lam)),
                               w0 * math.sqrt(1 + (d / (math.pi*w0*w0/lam))**2), places=13)

    def test_mirror_spot_continuity(self):
        lam = C0 / 105e9
        q = complex(1.5, math.pi*0.025**2/lam)
        qr = transform_convex_mirror(q, 0.5)
        self.assertAlmostEqual(float(beam_radius_from_q(q, lam)),
                               float(beam_radius_from_q(qr, lam)), places=13)

    def test_flat_mirror_limit(self):
        q = complex(1.2, 0.7)
        qr = transform_convex_mirror(q, 1e15)
        self.assertAlmostEqual(qr.real, q.real, places=12)
        self.assertAlmostEqual(qr.imag, q.imag, places=12)

    def test_stronger_convex_mirror_intercepts_earlier(self):
        a = calculate_model(Inputs(mirror_roc_m=1.0))
        b = calculate_model(Inputs(mirror_roc_m=0.5))
        self.assertIsNotNone(a["z_hit_m"])
        self.assertIsNotNone(b["z_hit_m"])
        # z is measured from entrance; earlier after leaving mirror means a larger z.
        self.assertGreater(b["z_hit_m"], a["z_hit_m"])

    def test_centered_aperture_numeric_identity(self):
        for ratio in (1.0, 1.5, 2.0):
            a, w = ratio * 0.02, 0.02
            self.assertAlmostEqual(offset_aperture_transmission(a, w, 0.0),
                                   1-math.exp(-2*ratio**2), places=14)

    def test_spherical_sag(self):
        self.assertAlmostEqual(float(spherical_sag(0.0, 0.5)), 0.0, places=15)
        self.assertGreater(float(spherical_sag(0.1, 0.5)), 0.0)

    def test_power_conservation(self):
        r = calculate_model(Inputs())
        self.assertLess(abs(r["balance_error_w"]), 1e-7 * r["inputs"].power_w)

    def test_paper_quasi_optical_profile_is_finite_and_bounded(self):
        p = Inputs(power_w=100e3, pulse_s=0.1, frequency_hz=28e9)
        optical = calculate_model(p)
        result = calculate_paper_quasi_optical(p)
        self.assertTrue(np.all(np.isfinite(result["power_flow_w"])))
        self.assertTrue(np.all(np.isfinite(result["wall_loading_w_m2"])))
        self.assertGreaterEqual(float(np.min(result["power_flow_w"])), 0.0)
        self.assertLessEqual(float(np.max(result["power_flow_w"])), p.power_w)
        self.assertGreaterEqual(result["return_fraction"], 0.0)
        self.assertLessEqual(result["return_fraction"], 1.0)

    def test_paper_eq4_central_annulus_is_unattenuated(self):
        p = Inputs(power_w=100e3, frequency_hz=28e9, effective_wall_reflectance=0.0)
        optical = calculate_model(p)
        result = calculate_paper_quasi_optical(p)
        centre = 1.0 - math.exp(-2.0 * (p.load_radius_m / optical["w_ref_m"][0]) ** 2)
        captured = p.power_w * optical["input_transmission"] * optical["mirror_transmission"]
        self.assertAlmostEqual(result["return_power_w"], captured * centre, places=6)

    def test_paper_eq4_reproduces_jtext_numbers(self):
        # ROC 0.25 m is assumed; the paper does not state it.
        a = 0.03175
        p = Inputs(power_w=500e3, frequency_hz=105e9, waveguide_radius_m=a, waist_radius_m=0.63 * a,
                   length_m=1.5, load_radius_m=0.125, mirror_roc_m=0.25,
                   mirror_clear_radius_m=0.12, effective_wall_reflectance=0.15)
        result = calculate_paper_quasi_optical(p)
        self.assertTrue(3.0 < 100 * result["return_fraction"] < 7.0)
        self.assertTrue(0.09 < np.max(result["wall_loading_w_m2"]) / 1e7 < 0.36)

    def test_reference_gaussian_point(self):
        # 105 GHz, w0=25 mm at entrance, L=1.5 m gives ~60 mm at mirror.
        r = calculate_model(Inputs())
        self.assertAlmostEqual(r["lambda_m"]*1e3, 2.8551663, places=5)
        self.assertAlmostEqual(r["w_mirror_m"]*1e3, 59.9874, places=3)


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PhysicsTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def launch_gui():
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox, filedialog
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    except Exception as exc:
        raise SystemExit("GUI dependencies are unavailable. Install Tkinter, NumPy and Matplotlib. " + str(exc))

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Short-Pulse Load Gaussian Scoper v3")
            self.geometry("1500x930")
            self.minsize(1200, 760)
            self.vars, self.units = {}, {}
            self.job, self.last = None, None
            self._build()
            self._trace()
            self.after(100, self.live_update)

        def add(self, box, row, label, key, value, unit):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
            v = tk.StringVar(value=str(value)); self.vars[key] = v; self.units[key] = unit
            ttk.Entry(box, textvariable=v, width=13).grid(row=row, column=1, sticky="ew", pady=2)
            ttk.Label(box, text=f"[{unit}]").grid(row=row, column=2, sticky="w", padx=5)

        def _build(self):
            pan = ttk.Panedwindow(self, orient=tk.HORIZONTAL); pan.pack(fill=tk.BOTH, expand=True)
            left, right = ttk.Frame(pan), ttk.Frame(pan); pan.add(left, weight=0); pan.add(right, weight=1)
            c = tk.Canvas(left, width=430, highlightthickness=0); sb = ttk.Scrollbar(left, command=c.yview)
            self.panel = ttk.Frame(c); self.panel.bind("<Configure>", lambda e: c.configure(scrollregion=c.bbox("all")))
            c.create_window((0,0), window=self.panel, anchor="nw"); c.configure(yscrollcommand=sb.set)
            c.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)
            row=0
            ttk.Label(self.panel, text="Short-Pulse Load Inputs", font=("TkDefaultFont",14,"bold")).grid(row=row,column=0,sticky="w",padx=5,pady=8); row+=1
            g=ttk.LabelFrame(self.panel,text="Geometry"); g.grid(row=row,column=0,sticky="ew",padx=5,pady=4); row+=1
            for i,x in enumerate([
                ("Load axial length","L",1.5,"m"),("Load inner radius","R",200,"mm"),
                ("Waveguide radius","a",50,"mm"),("Convex mirror ROC magnitude","Rm",500,"mm"),
                ("Mirror clear radius","am",180,"mm"),("Beam offset for clipping only","offset",0,"mm")]): self.add(g,i,*x)
            b=ttk.LabelFrame(self.panel,text="Gaussian beam, w = 1/e^2 intensity radius"); b.grid(row=row,column=0,sticky="ew",padx=5,pady=4); row+=1
            ttk.Label(b,text="Beam definition").grid(row=0,column=0,sticky="w",padx=4)
            self.mode=tk.StringVar(value="waist")
            ttk.Combobox(b,textvariable=self.mode,values=("waist","entrance plane"),state="readonly",width=18).grid(row=0,column=1,columnspan=2,sticky="ew")
            for i,x in enumerate([
                ("Input power","P",500,"kW"),("Pulse duration","pulse",100,"ms"),("Microwave frequency","f",105,"GHz"),
                ("Waist radius w0","w0",25,"mm"),("Waist position from entrance","z0",0,"mm"),
                ("Entrance beam radius w","wp",25,"mm"),("Entrance wavefront radius Rb","Rb",1e12,"mm"),
                ("Displayed clearance envelope","N",2.0,"x w")],start=1): self.add(b,i,*x)
            m=ttk.LabelFrame(self.panel,text="Effective liner and reduced-order interactions"); m.grid(row=row,column=0,sticky="ew",padx=5,pady=4); row+=1
            for i,x in enumerate([
                ("Relative permittivity, real","er",2.05,"-"),("Permittivity loss magnitude","el",0.002,"-"),
                ("Nominal incidence angle","ang",45,"deg"),("S-polarised power fraction","sf",0.5,"-"),
                ("Effective wall power reflectance","rho",0.15,"-"),("Axial interaction pitch","pitch",250,"mm"),
                ("Maximum wall interactions","nint",8,"-"),("Circumferential peaking factor","kp",3.0,"-")]): self.add(m,i,*x)
            t=ttk.LabelFrame(self.panel,text="Bulk thermal screening"); t.grid(row=row,column=0,sticky="ew",padx=5,pady=4); row+=1
            self.add(t,0,"Effective water volume","vol",5.0,"L"); self.add(t,1,"Water flow","flow",42,"L/min")
            btn=ttk.Frame(self.panel); btn.grid(row=row,column=0,sticky="ew",padx=5,pady=5); row+=1
            ttk.Button(btn,text="Recalculate",command=self.explicit).pack(side=tk.LEFT,padx=2)
            ttk.Button(btn,text="Run physics tests",command=self.gui_tests).pack(side=tk.LEFT,padx=2)
            ttk.Button(btn,text="Export CSV",command=self.export).pack(side=tk.LEFT,padx=2)
            self.status=tk.StringVar(value="Live update enabled [250 ms debounce]")
            ttk.Label(self.panel,textvariable=self.status,foreground="#165d7a",wraplength=410).grid(row=row,column=0,sticky="ew",padx=5); row+=1
            self.summary=tk.Text(self.panel,width=52,height=22,font=("TkFixedFont",9),wrap="word"); self.summary.grid(row=row,column=0,sticky="nsew",padx=5,pady=5)
            self.fig=plt.Figure(figsize=(11,8),constrained_layout=True); gs=self.fig.add_gridspec(2,1)
            self.ag=self.fig.add_subplot(gs[0]); self.ap=self.fig.add_subplot(gs[1])
            self.canvas=FigureCanvasTkAgg(self.fig,master=right); tb=NavigationToolbar2Tk(self.canvas,right,pack_toolbar=False); tb.update(); tb.pack(fill=tk.X)
            self.canvas.get_tk_widget().pack(fill=tk.BOTH,expand=True)

        def _trace(self):
            for v in self.vars.values(): v.trace_add("write",self.schedule)
            self.mode.trace_add("write",self.schedule)
        def schedule(self,*_):
            if self.job: self.after_cancel(self.job)
            self.status.set("Updating..."); self.job=self.after(250,self.live_update)
        def num(self,k): return float(self.vars[k].get())
        def inputs(self):
            rb=self.num("Rb")/1000
            return Inputs(length_m=self.num("L"),load_radius_m=self.num("R")/1000,waveguide_radius_m=self.num("a")/1000,
                mirror_roc_m=self.num("Rm")/1000,mirror_clear_radius_m=self.num("am")/1000,power_w=self.num("P")*1000,
                pulse_s=self.num("pulse")/1000,frequency_hz=self.num("f")*1e9,beam_mode="waist" if self.mode.get()=="waist" else "plane",
                waist_radius_m=self.num("w0")/1000,waist_z_m=self.num("z0")/1000,plane_radius_m=self.num("wp")/1000,
                plane_wavefront_radius_m=math.inf if abs(rb)>1e8 else rb,beam_offset_m=self.num("offset")/1000,
                envelope_multiple=self.num("N"),eps_real=self.num("er"),eps_loss=self.num("el"),incidence_deg=self.num("ang"),
                s_fraction=self.num("sf"),effective_wall_reflectance=self.num("rho"),interaction_pitch_m=self.num("pitch")/1000,
                max_interactions=int(self.num("nint")),circumferential_peaking=self.num("kp"),water_volume_l=self.num("vol"),water_flow_l_min=self.num("flow"))
        def live_update(self):
            self.job=None
            try:
                self.last=calculate_model(self.inputs()); self.plot(); self.show_summary(); self.status.set("Up to date. Units are shown on every input, output and axis.")
            except Exception as e: self.status.set("Waiting for valid input: "+str(e))
        def explicit(self):
            try: self.live_update()
            except Exception as e: messagebox.showerror("Calculation error",str(e))
        def plot(self):
            r,p=self.last,self.last["inputs"]; self.ag.clear(); self.ap.clear()
            self.ag.axhline(p.load_radius_m*1e3,color="black",lw=2); self.ag.axhline(-p.load_radius_m*1e3,color="black",lw=2)
            self.ag.plot([0,0],[-p.waveguide_radius_m*1e3,p.waveguide_radius_m*1e3],lw=5,color="gray",label="Entrance aperture")
            rr=np.linspace(-p.mirror_clear_radius_m,p.mirror_clear_radius_m,300); sag=spherical_sag(np.abs(rr),p.mirror_roc_m)
            zm=p.length_m-sag; self.ag.plot(zm,rr*1e3,color="silver",lw=5,label="Spherical mirror surface")
            self.ag.plot(r["z_inc_m"],p.envelope_multiple*r["w_inc_m"]*1e3,color="tab:blue",label=f"Incident {p.envelope_multiple:g}w")
            self.ag.plot(r["z_inc_m"],-p.envelope_multiple*r["w_inc_m"]*1e3,color="tab:blue")
            self.ag.plot(r["z_m"],p.envelope_multiple*r["w_ref_m"]*1e3,color="tab:red",label=f"Reflected {p.envelope_multiple:g}w")
            self.ag.plot(r["z_m"],-p.envelope_multiple*r["w_ref_m"]*1e3,color="tab:red")
            if r["z_hit_m"] is not None: self.ag.axvline(r["z_hit_m"],ls="--",color="orange",label="Envelope-wall intercept")
            self.ag.set(xlabel="Axial position z [m], entrance = 0",ylabel="Radial coordinate [mm]",title="Cylindrical-load geometry and Gaussian beam envelopes")
            self.ag.grid(alpha=.25); self.ag.legend(fontsize=8,ncol=2); self.ag.set_xlim(-.03*p.length_m,1.03*p.length_m)
            self.ap.plot(r["z_m"],r["power_density_w_m2"]/1e7,color="purple",lw=2)
            self.ap.fill_between(r["z_m"],0,r["power_density_w_m2"]/1e7,color="purple",alpha=.15)
            self.ap.set(xlabel="Axial position z [m], entrance = 0",ylabel="Estimated peak wall power density [kW/cm^2]",title="Energy-conserving reduced-order axial deposition")
            self.ap.grid(alpha=.3); self.canvas.draw_idle()
        def show_summary(self):
            r,p=self.last,self.last["inputs"]; hit="none" if r["z_hit_m"] is None else f"{r['z_hit_m']:.4f} m"
            text=f"""GAUSSIAN OPTICS\nWavelength [mm]                 {r['lambda_m']*1e3:12.5f}\nBeam radius at entrance [mm]    {r['w_input_m']*1e3:12.4f}\nBeam radius at mirror [mm]      {r['w_mirror_m']*1e3:12.4f}\nReflected waist radius [mm]     {r['w0_reflected_m']*1e3:12.4f}\nReflected Rayleigh range [m]    {r['zr_reflected_m']:12.5f}\nReflected waist distance [m]    {r['reflected_waist_distance_m']:12.5f}\n{p.envelope_multiple:g}w wall intercept z [m]      {hit}\nInput transmission [%]          {100*r['input_transmission']:12.6f}\nMirror transmission [%]         {100*r['mirror_transmission']:12.6f}\n\nMATERIAL / POWER\nIdeal Fresnel R, mixed [-]       {r['fresnel_mixed']:12.6f}\nIdeal Fresnel R, S/P [-]         {r['fresnel_s']:.6f} / {r['fresnel_p']:.6f}\nEffective liner R used [-]       {p.effective_wall_reflectance:12.6f}\nDeposited power [kW]             {r['deposited_w']/1e3:12.4f}\nReturned/residual power [kW]     {r['returned_w']/1e3:12.4f}\nRemaining after interactions [kW]{r['remaining_w']/1e3:12.4f}\nPower balance error [W]          {r['balance_error_w']:12.6g}\nPeak density [kW/cm^2]           {np.max(r['power_density_w_m2'])/1e7:12.5f}\n\nTHERMAL SCREENING\nPulse energy [kJ]                {r['pulse_energy_j']/1e3:12.4f}\nWater rise per pulse [degC]      {r['water_pulse_dt_c']:12.5f}\nSteady-flow rise [degC]          {r['water_steady_dt_c']:12.5f}\n\nWARNINGS\n"""+"\n".join("- "+w for w in r["warnings"] or ["None"])
            self.summary.config(state="normal"); self.summary.delete("1.0",tk.END); self.summary.insert("1.0",text); self.summary.config(state="disabled")
        def gui_tests(self):
            code=run_tests(); messagebox.showinfo("Physics tests","All tests passed." if code==0 else "One or more tests failed. See console output.")
        def export(self):
            if not self.last: return
            path=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")])
            if path:
                r=self.last; arr=np.column_stack([r["z_m"],r["w_ref_m"],r["power_per_m_w_m"],r["power_density_w_m2"]])
                np.savetxt(path,arr,delimiter=",",header="z_m,reflected_beam_w_m_1e2_intensity,absorbed_power_per_axial_length_W_per_m,estimated_peak_wall_power_density_W_per_m2",comments="")

    App().mainloop()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--test",action="store_true",help="Run headless physics validation tests and exit")
    args=parser.parse_args()
    return run_tests() if args.test else launch_gui()

if __name__ == "__main__":
    sys.exit(main() or 0)
