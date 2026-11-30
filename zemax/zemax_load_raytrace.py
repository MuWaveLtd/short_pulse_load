#!/usr/bin/env python3
"""Geometric OpticStudio ray trace of the dummy load (ZOS-API via ZOSPy).

Run with a Windows Python that has zospy installed:
    python zemax_load_raytrace.py --guide-mm 63.5 --rays 100000

Source ray weights are normalized to the requested input power to make encounter maps
comparable. Repeated hits are counted independently. No reflection coefficients, absorption,
attenuation, or thermal deposition are calculated.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import zospy as zp

# Geometry [mm], matching build_load_cad.py
LENGTH, BORE_R = 1500.0, 400.0
MIRROR_ROC, MIRROR_EDGE_CLEARANCE = 2000.0, 10.0
NIB_ROC, NIB_R = 500.0, 150.0
PORT_R = 75.0                      # DN160CF bore radius
C_MM_GHZ = 299.792458              # wavelength [mm] = C_MM_GHZ / f [GHz]


def sag(r, roc):
    return roc - math.sqrt(roc**2 - r**2)


DETECTOR_Z = -2.0                  # just ahead of the entrance plane, so rays are scored as they leave
OBJ = {"source": 1, "bore": 2, "front": 3, "rear": 4, "mirror": 5, "nib": 6, "detector": 7}
HIT_RECORD_DTYPE = np.dtype([
    ("ray_id", "<u4"), ("interaction_index", "<u2"), ("object_id", "<u2"),
    ("x_mm", "<f4"), ("y_mm", "<f4"), ("z_mm", "<f4"),
    ("ray_weight_raw", "<f8"), ("power_fraction", "<f8"),
    ("guide_exit", "u1"),
])


def geometry_values(args):
    mirror_clear_r = args.load_radius_mm - MIRROR_EDGE_CLEARANCE
    if args.length_mm <= 0:
        raise ValueError("Load length must be positive.")
    if args.load_radius_mm <= PORT_R + MIRROR_EDGE_CLEARANCE:
        raise ValueError("Load radius must exceed the port radius and mirror edge clearance.")
    if args.mirror_roc_mm <= mirror_clear_r:
        raise ValueError("Main mirror ROC must exceed its clear radius.")
    if not 0 < args.nib_radius_mm <= mirror_clear_r:
        raise ValueError("Nib radius must be positive and no larger than the mirror clear radius.")
    if args.nib_roc_mm <= args.nib_radius_mm:
        raise ValueError("Nib ROC must exceed the nib radius.")
    z_rim = args.length_mm + sag(mirror_clear_r, args.mirror_roc_mm)
    protrusion = sag(args.nib_radius_mm, args.nib_roc_mm) - sag(args.nib_radius_mm, args.mirror_roc_mm)
    return z_rim, protrusion, mirror_clear_r


def build_system(oss, args):
    oss.make_nonsequential()
    z_rim, protrusion, mirror_clear_r = geometry_values(args)
    wavelength_um = C_MM_GHZ / args.freq_ghz * 1000.0
    waves = oss.SystemData.Wavelengths
    waves.GetWavelength(1).Wavelength = wavelength_um
    got_um = waves.GetWavelength(1).Wavelength
    if abs(got_um - wavelength_um) > 1e-6 * wavelength_um:
        raise RuntimeError(f"Wavelength not applied: wanted {wavelength_um} um, got {got_um} um")
    print(f"frequency {args.freq_ghz:g} GHz -> wavelength {got_um / 1000.0:.4f} mm in wave #1; "
          f"lens units: {oss.SystemData.Units.LensUnits}")
    nsd = oss.SystemData.NonSequentialData
    nsd.MaximumIntersectionsPerRay = args.max_segments
    nsd.MaximumSegmentsPerRay = args.max_segments

    nce = oss.NCE
    types = zp.constants.Editors.NCE.ObjectType
    cols = zp.constants.Editors.NCE.ObjectColumn

    def add(name, type_name, z, pars, mirror=True):
        obj = nce.GetObjectAt(1) if OBJ[name] == 1 else nce.AddObject()
        obj.ChangeType(obj.GetObjectTypeSettings(getattr(types, type_name)))
        obj.ZPositionCell.DoubleValue = z
        for i, value in pars.items():
            cell = obj.GetObjectCell(getattr(cols, f"Par{i}"))
            if isinstance(value, int):
                cell.IntegerValue = value
            else:
                cell.DoubleValue = value
        if mirror:
            obj.MaterialCell.Value = "MIRROR"
        return obj

    a = args.guide_mm / 2.0
    w0 = 0.63 * a
    # Source Gaussian divergence is Beam Size / Position, so Position = w0 / theta = Rayleigh range.
    rayleigh_mm = math.pi * w0**2 / (C_MM_GHZ / args.freq_ghz)
    print(f"waist {w0:.3f} mm, Rayleigh range (source Position) {rayleigh_mm:.2f} mm")
    add("source", "SourceGaussian", 0.0,
        {1: args.layout_rays, 2: args.rays, 3: 1.0, 4: 1, 5: 0, 6: w0, 7: rayleigh_mm}, mirror=False)
    add("bore", "CylinderPipe", 0.0, {1: args.load_radius_mm, 2: z_rim, 3: args.load_radius_mm})
    add("front", "StandardSurface", 0.0, {1: 0.0, 2: 0.0, 3: args.load_radius_mm, 4: PORT_R})
    add("rear", "StandardSurface", z_rim, {1: 0.0, 2: 0.0, 3: args.load_radius_mm, 4: mirror_clear_r})
    add("mirror", "StandardSurface", args.length_mm,
        {1: args.mirror_roc_mm, 2: 0.0, 3: mirror_clear_r, 4: args.nib_radius_mm})
    add("nib", "StandardSurface", args.length_mm - protrusion,
        {1: args.nib_roc_mm, 2: 0.0, 3: args.nib_radius_mm, 4: 0.0})
    add("detector", "DetectorRectangle", DETECTOR_Z,
        {1: 100.0, 2: 100.0, 3: 200, 4: 200, 5: 0}, mirror=False)


def trace(oss, zrd_path, seed):
    tool = oss.Tools.OpenNSCRayTrace()
    try:
        tool.SetRandomSeed(seed)
        tool.SaveRays = True
        tool.SaveRaysFile = zrd_path.name  # OpticStudio writes it next to the saved .zmx
        tool.ZRDFormat = zp.constants.Tools.RayTrace.ZRDFormatType.UncompressedFullData
        tool.ScatterNSCRays = False
        tool.SplitNSCRays = False
        tool.UsePolarization = False
        tool.IgnoreErrors = True
        tool.ClearDetectors(0)
        tool.RunAndWaitForCompletion()
        if not tool.Succeeded:
            raise RuntimeError(f"Ray trace failed: {tool.ErrorMessage}")
    finally:
        tool.Close()


def read_rays(oss, zrd_path):
    reader = oss.Tools.OpenRayDatabaseReader()
    try:
        reader.ZRDFile = str(zrd_path)
        reader.RunAndWaitForCompletion()
        results = reader.GetResults()
        rays = []
        while results.ReadNextRay():
            segments = []
            while results.ReadNextRaySegment():
                segments.append((results.HitObject, results.X, results.Y, results.Z, results.Intensity))
            rays.append(segments)
        return rays
    finally:
        reader.Close()


def new_state(z_rim, max_segments, bore_r, nz=240, nth=144, nr=40, nret=80):
    surface_names = ("bore", "front", "rear", "mirror", "nib")
    encounter_names = (*surface_names, "returned_port")
    return {"z_edges": np.linspace(0.0, z_rim, nz + 1), "th_edges": np.linspace(-np.pi, np.pi, nth + 1),
            "bore_weight": np.zeros((nz, nth)), "bore_hits": np.zeros((nz, nth)),
            "bore_weight_by_interaction": np.zeros((max_segments, nz, nth)),
            "front_edges": np.linspace(PORT_R, bore_r, nr + 1), "front_weight": np.zeros(nr),
            "front_hits": np.zeros(nr), "front_weight_by_interaction": np.zeros((max_segments, nr)),
            "return_edges": np.linspace(-100.0, 100.0, nret + 1),
            "return_weight": np.zeros((nret, nret)), "return_hits": np.zeros((nret, nret)),
            "return_weight_by_interaction": np.zeros((max_segments, nret, nret)),
            "surface_incident_weights": dict.fromkeys(surface_names, 0.0),
            "surface_weights_by_interaction": np.zeros((max_segments, len(surface_names))),
            "encounter_counts": dict.fromkeys(encounter_names, 0),
            "returned_port_weight": 0.0, "returned_guide_weight": 0.0, "returned_guide_hits": 0,
            "launched_weight": 0.0, "n_rays": 0, "rays_reaching_segment_cap": 0,
            "weight_reaching_segment_cap": 0.0, "hit_record_batches": []}


def check_beam(rays, freq_ghz, guide_mm):
    """Measure launch waist and divergence without conditioning on reflector capture."""
    lam, w0 = C_MM_GHZ / freq_ghz, 0.63 * guide_mm / 2.0
    r2, th2 = [], []
    for seg in rays:
        if len(seg) > 1 and abs(seg[1][3] - seg[0][3]) > 1e-9:
            (_, x0, y0, z0, _), (_, x1, y1, z1, _) = seg[0], seg[1]
            r2.append(x0 * x0 + y0 * y0)
            th2.append(((x1 - x0) ** 2 + (y1 - y0) ** 2) / (z1 - z0) ** 2)
    if not r2:
        raise RuntimeError("No source launch segments were available for the beam check.")
    w_meas, th_meas, th_exp = math.sqrt(2 * np.mean(r2)), math.sqrt(2 * np.mean(th2)), lam / (math.pi * w0)
    print(f"launched beam: waist {w_meas:.2f} mm (want {w0:.2f}); divergence {th_meas:.4f} rad (want {th_exp:.4f})")
    if abs(w_meas / w0 - 1) > 0.1 or abs(th_meas / th_exp - 1) > 0.1:
        raise RuntimeError("Launched beam does not match the requested waist/frequency; "
                           "the Gaussian source is not using the 28 GHz wavelength.")


def accumulate(state, rays, guide_r, max_segments):
    """Sum segment ray weights at each surface hit without applying material coefficients."""
    z_edges, th_edges = state["z_edges"], state["th_edges"]
    nz, nth = state["bore_weight"].shape
    names = {OBJ["bore"]: "bore", OBJ["front"]: "front", OBJ["rear"]: "rear",
             OBJ["mirror"]: "mirror", OBJ["nib"]: "nib", OBJ["detector"]: "returned_port"}
    surface_index = {name: index for index, name in enumerate(state["surface_incident_weights"])}
    records = []
    for seg in rays:
        ray_id = state["n_rays"]
        source_weight = seg[0][4]
        state["launched_weight"] += source_weight
        state["n_rays"] += 1
        reached_detector = False
        for interaction_index, (hit, x, y, z, hit_weight) in enumerate(seg[1:], start=1):
            interaction_slot = min(interaction_index - 1, max_segments - 1)
            name = names.get(hit)
            guide_exit = hit == OBJ["detector"] and math.hypot(x, y) <= guide_r
            records.append((ray_id, interaction_index, hit, x, y, z, hit_weight, 0.0, guide_exit))
            if name is not None:
                state["encounter_counts"][name] += 1
                if hit == OBJ["detector"]:
                    state["returned_port_weight"] += hit_weight
                else:
                    state["surface_incident_weights"][name] += hit_weight
                    state["surface_weights_by_interaction"][interaction_slot, surface_index[name]] += hit_weight
            if hit == OBJ["bore"]:
                iz = min(max(np.searchsorted(z_edges, z) - 1, 0), nz - 1)
                ith = min(max(np.searchsorted(th_edges, math.atan2(y, x)) - 1, 0), nth - 1)
                state["bore_weight"][iz, ith] += hit_weight
                state["bore_weight_by_interaction"][interaction_slot, iz, ith] += hit_weight
                state["bore_hits"][iz, ith] += 1
            elif hit == OBJ["front"]:
                ir = np.searchsorted(state["front_edges"], math.hypot(x, y)) - 1
                if 0 <= ir < len(state["front_weight"]):
                    state["front_weight"][ir] += hit_weight
                    state["front_weight_by_interaction"][interaction_slot, ir] += hit_weight
                    state["front_hits"][ir] += 1
            elif hit == OBJ["detector"]:
                e = state["return_edges"]
                ix, iy = np.searchsorted(e, x) - 1, np.searchsorted(e, y) - 1
                if 0 <= ix < len(e) - 1 and 0 <= iy < len(e) - 1:
                    state["return_weight"][ix, iy] += hit_weight
                    state["return_weight_by_interaction"][interaction_slot, ix, iy] += hit_weight
                    state["return_hits"][ix, iy] += 1
                if guide_exit:
                    state["returned_guide_hits"] += 1
                    state["returned_guide_weight"] += hit_weight
                reached_detector = True
                break
        if len(seg) >= max_segments and not reached_detector:
            state["rays_reaching_segment_cap"] += 1
            state["weight_reaching_segment_cap"] += seg[-1][4]
    if records:
        state["hit_record_batches"].append(np.asarray(records, dtype=HIT_RECORD_DTYPE))


def peak_bin(state):
    idx = np.unravel_index(np.argmax(state["bore_weight"]), state["bore_weight"].shape)
    hits = state["bore_hits"][idx]
    return idx, hits, (1.0 / math.sqrt(hits) if hits else float("inf"))


def save_plots(out_dir, bore_weight, z_edges, th_edges, bore_r, tag, note=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dz = np.diff(z_edges)[:, None] / 10.0                    # cm
    dth = np.diff(th_edges)[None, :]
    density = bore_weight / (bore_r / 10.0 * dth * dz)       # source-weighted W/cm^2 per encounter area
    z_mid = 0.5 * (z_edges[1:] + z_edges[:-1]) / 1000.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    mesh = ax1.pcolormesh(z_mid, np.degrees(0.5 * (th_edges[1:] + th_edges[:-1])), density.T, shading="auto", cmap="inferno")
    fig.colorbar(mesh, ax=ax1).set_label("Source-weighted hit density [W/cm²]")
    ax1.set(ylabel="Angle [deg]", title=f"Geometric bore-wall encounters, {tag}{note}")
    ax2.semilogy(z_mid, np.maximum(density.mean(axis=1), 1e-6), label="angle average")
    ax2.semilogy(z_mid, np.maximum(density.max(axis=1), 1e-6), label="angular maximum")
    ax2.set(xlabel="Axial position from entrance [m]", ylabel="Source-weighted hit density [W/cm²]")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend()
    fig.suptitle("Repeated geometric encounters are counted independently; not a deposition or heat-flux map")
    fig.savefig(out_dir / f"geometric_raytrace_{tag}.png", dpi=170)
    plt.close(fig)
    return density


def save_peak_interaction_plot(out_dir, density, z_edges, th_edges, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    z_mid = 0.5 * (z_edges[1:] + z_edges[:-1]) / 1000.0
    th_mid = np.degrees(0.5 * (th_edges[1:] + th_edges[:-1]))
    mesh = ax.pcolormesh(z_mid, th_mid, density.T, shading="auto", cmap="inferno")
    fig.colorbar(mesh, ax=ax).set_label("Peak single-interaction incident density [W/cm²]")
    ax.set(xlabel="Axial position from entrance [m]", ylabel="Angle [deg]",
           title=f"Peak single-interaction wall map, {tag}")
    fig.savefig(out_dir / f"geometric_worst_case_incident_{tag}.png", dpi=170)
    plt.close(fig)


def save_screenshots(oss, out_dir, tag, layout_rays):
    """Export OpticStudio layout images with the source's layout rays."""
    nsd = oss.SystemData.NonSequentialData
    saved = nsd.MaximumIntersectionsPerRay, nsd.MaximumSegmentsPerRay
    nsd.MaximumIntersectionsPerRay, nsd.MaximumSegmentsPerRay = 1000, 4000  # layout needs more headroom
    layouts = zp.constants.Tools.Layouts
    views = [  # name, tool, camera angles x/y/z, extra settings
        ("side", "OpenNSC3DLayoutExport", (90, 0, 0), {}),
        ("iso", "OpenNSC3DLayoutExport", (-35, 30, 0), {}),
        ("shaded_cutaway", "OpenNSCShadedModelExport", (90, 0, 0), {"Opacity": layouts.OpacityOptions.All50Percent}),
    ]
    paths = []
    try:
        for name, opener, angles, extra in views:
            tool = getattr(oss.Tools.Layouts, opener)()
            try:
                path = out_dir / f"geometric_layout_{tag}_{name}.png"
                tool.SaveImageAsFile = True
                tool.OutputFileName = str(path)
                tool.OutputPixelWidth, tool.OutputPixelHeight = 1800, 1000
                tool.CameraViewpointAngleX, tool.CameraViewpointAngleY, tool.CameraViewpointAngleZ = angles
                for key, value in extra.items():
                    setattr(tool, key, value)
                tool.RunAndWaitForCompletion()
                if not tool.Succeeded:
                    raise RuntimeError(f"{name} export failed: {tool.ErrorMessage}")
                paths.append(path)
            finally:
                tool.Close()
    finally:
        nsd.MaximumIntersectionsPerRay, nsd.MaximumSegmentsPerRay = saved
    print(f"geometric layout screenshots ({layout_rays} layout rays): " + ", ".join(p.name for p in paths))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--guide-mm", type=float, default=63.5, help="waveguide diameter; waist = 0.63a")
    ap.add_argument("--freq-ghz", type=float, default=28.0)
    ap.add_argument("--length-mm", type=float, default=LENGTH, help="cylindrical load length")
    ap.add_argument("--load-radius-mm", type=float, default=BORE_R, help="inside radius of the cylindrical load")
    ap.add_argument("--mirror-roc-mm", type=float, default=MIRROR_ROC, help="main mirror radius of curvature")
    ap.add_argument("--nib-roc-mm", type=float, default=NIB_ROC, help="nib radius of curvature")
    ap.add_argument("--nib-radius-mm", type=float, default=NIB_R, help="nib clear radius")
    ap.add_argument("--power-w", type=float, default=100e3,
                    help="input source power used only to normalize geometric hit maps")
    ap.add_argument("--rays", type=int, default=100000, help="analysis rays per batch")
    ap.add_argument("--seed", type=int, default=1000, help="random seed for the first ray-trace batch")
    ap.add_argument("--max-batches", type=int, default=20, help="ray budget = rays x max-batches")
    ap.add_argument("--target-error", type=float, default=0.10,
                    help="stop when the peak wall bin's 1/sqrt(hits) error falls below this")
    ap.add_argument("--max-segments", type=int, default=8,
                    help="maximum geometric ray segments/interactions before truncating a path")
    ap.add_argument("--axial-bins", type=int, default=240,
                    help="axial bins for the bore-wall incident map")
    ap.add_argument("--angular-bins", type=int, default=144,
                    help="azimuthal bins for the bore-wall incident map")
    ap.add_argument("--layout-rays", type=int, default=8, help="rays drawn in the layout screenshots")
    ap.add_argument("--no-screenshots", action="store_true")
    ap.add_argument("--debug", action="store_true", help="print the first rays' segments")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "generated_data" / "zemax" / "highres_sweep")
    args = ap.parse_args()

    if args.max_segments < 1:
        raise ValueError("--max-segments must be at least 1.")
    if args.axial_bins < 1 or args.angular_bins < 1:
        raise ValueError("Axial and angular bin counts must be positive.")
    z_rim, _, mirror_clear_r = geometry_values(args)
    tag = (f"{args.guide_mm:g}mm_{args.freq_ghz:g}GHz_L{args.length_mm:g}_R{args.load_radius_mm:g}_"
           f"mroc{args.mirror_roc_mm:g}_nroc{args.nib_roc_mm:g}_nr{args.nib_radius_mm:g}")
    zrd_path = args.out / f"geometric_load_{tag}.ZRD"
    state = new_state(z_rim, args.max_segments, args.load_radius_mm,
                      nz=args.axial_bins, nth=args.angular_bins)
    args.out.mkdir(parents=True, exist_ok=True)
    zos = zp.ZOS()
    try:
        oss = zos.connect("standalone")
        build_system(oss, args)
        oss.save_as(str(args.out / f"geometric_dummy_load_{tag}.zmx"))
        if not args.no_screenshots:
            save_screenshots(oss, args.out, tag, args.layout_rays)
        for batch in range(args.max_batches):
            trace(oss, zrd_path, seed=args.seed + batch)
            rays = read_rays(oss, zrd_path)
            if batch == 0:
                check_beam(rays, args.freq_ghz, args.guide_mm)
                if args.debug:
                    for seg in rays[:3]:
                        print("ray:", [(h, round(x, 1), round(y, 1), round(z, 1), round(i, 3)) for h, x, y, z, i in seg[:8]])
            accumulate(state, rays, args.guide_mm / 2.0, args.max_segments)
            idx, hits, err = peak_bin(state)
            print(f"batch {batch + 1}: {state['n_rays']} rays; peak wall bin {idx} has {int(hits)} hits (error ~{100 * err:.0f}%)")
            if err <= args.target_error:
                break
    finally:
        zos.disconnect()

    if state["launched_weight"] <= 0:
        raise RuntimeError("The ray trace produced no launched source weight.")
    scale = args.power_w / state["launched_weight"]
    bore_weight = state["bore_weight"] * scale
    front_weight = state["front_weight"] * scale
    return_weight = state["return_weight"] * scale
    surface_incident_power = {key: value * scale for key, value in state["surface_incident_weights"].items()}
    surface_incident_fraction = {key: value / state["launched_weight"]
                                 for key, value in state["surface_incident_weights"].items()}
    returned_port_power = state["returned_port_weight"] * scale
    returned_guide_power = state["returned_guide_weight"] * scale
    returned_port_fraction = state["returned_port_weight"] / state["launched_weight"]
    returned_guide_fraction = state["returned_guide_weight"] / state["launched_weight"]
    cap_ray_weight = state["weight_reaching_segment_cap"] * scale
    bore_fraction_by_interaction = state["bore_weight_by_interaction"] / state["launched_weight"]
    front_fraction_by_interaction = state["front_weight_by_interaction"] / state["launched_weight"]
    return_fraction_by_interaction = state["return_weight_by_interaction"] / state["launched_weight"]
    surface_fraction_by_interaction = state["surface_weights_by_interaction"] / state["launched_weight"]
    dz_cm = np.diff(state["z_edges"])[:, None] / 10.0
    dth = np.diff(state["th_edges"])[None, :]
    bore_area_cm2 = args.load_radius_mm / 10.0 * dth * dz_cm
    bore_density_fraction_by_interaction = bore_fraction_by_interaction / bore_area_cm2[None, :, :]
    bore_density_by_interaction = bore_density_fraction_by_interaction * args.power_w
    peak_interaction_density = bore_density_by_interaction.max(axis=0)
    peak_interaction_index = bore_density_by_interaction.argmax(axis=0) + 1
    peak_interaction_index[peak_interaction_density == 0] = 0
    hit_records = (np.concatenate(state["hit_record_batches"]) if state["hit_record_batches"]
                   else np.empty(0, dtype=HIT_RECORD_DTYPE))
    hit_records["power_fraction"] = hit_records["ray_weight_raw"] / state["launched_weight"]
    converged = err <= args.target_error
    note = "" if converged else f" (NOT converged: peak-bin error ~{100 * err:.0f}%)"
    density = save_plots(args.out, bore_weight, state["z_edges"], state["th_edges"],
                         args.load_radius_mm, tag, note)
    save_peak_interaction_plot(args.out, peak_interaction_density, state["z_edges"], state["th_edges"], tag)

    print(f"\nrays used: {state['n_rays']}; input power used for source-weight normalization: {args.power_w:g} W")
    for key, value in state["encounter_counts"].items():
        if key == "returned_port":
            print(f"{key:>15}: {value} exits; weighted ray power {returned_port_power / 1e3:.3f} kW")
        else:
            print(f"{key:>15}: {value} hits; incident ray-weight sum {surface_incident_power[key] / 1e3:.3f} kW")
    print(f"returned guide: {state['returned_guide_hits']} exits; weighted ray power {returned_guide_power / 1e3:.3f} kW")
    print(f"rays reaching {args.max_segments}-segment cap: {state['rays_reaching_segment_cap']}; "
          f"their weighted ray power sum: {cap_ray_weight / 1e3:.3f} kW")
    print("Surface sums count each encounter independently; no surface coefficients or losses are applied.")
    print(f"normalized per-hit records saved: {len(hit_records)}; one unit of power_fraction is the full launch power")
    print(f"peak single-interaction wall density: {peak_interaction_density.max():.3f} W/cm2")
    print(f"peak angle-averaged bore hit density: {density.mean(axis=1).max():.3f} W/cm2; "
          f"angular max: {density.max():.3f} W/cm2")
    if not converged:
        print(f"WARNING: peak wall bin not converged (error ~{100 * err:.0f}%); raise --rays or --max-batches.")
    np.savez_compressed(args.out / f"geometric_raytrace_{tag}.npz",
             bore_hit_weight_w=bore_weight, bore_hits=state["bore_hits"],
             z_edges=state["z_edges"], th_edges=state["th_edges"],
             incident_weighted_hit_density_w_cm2=density,
             bore_incident_density_w_cm2_by_interaction=bore_density_by_interaction,
             bore_incident_density_fraction_per_cm2_by_interaction=bore_density_fraction_by_interaction,
             peak_single_interaction_bore_density_w_cm2=peak_interaction_density,
             peak_interaction_index_by_bore_bin=peak_interaction_index,
             front_edges=state["front_edges"], front_hit_weight_w=front_weight,
             front_hits=state["front_hits"],
             front_incident_power_fraction_by_interaction=front_fraction_by_interaction,
             return_edges=state["return_edges"], returned_hit_weight_w=return_weight,
             returned_power_fraction_by_interaction=return_fraction_by_interaction,
             returned_hits=state["return_hits"], input_power_w=args.power_w, rays_used=state["n_rays"],
             max_segments=args.max_segments,
             length_mm=args.length_mm, load_radius_mm=args.load_radius_mm,
             mirror_clear_radius_mm=mirror_clear_r,
             mirror_roc_mm=args.mirror_roc_mm, nib_roc_mm=args.nib_roc_mm, nib_radius_mm=args.nib_radius_mm,
             surface_names=np.array(tuple(surface_incident_power)),
             surface_incident_power_w=np.array(tuple(surface_incident_power.values())),
             surface_incident_power_fraction=np.array(tuple(surface_incident_fraction.values())),
             surface_incident_power_fraction_by_interaction=surface_fraction_by_interaction,
             returned_port_power_w=returned_port_power, returned_guide_power_w=returned_guide_power,
             returned_port_power_fraction=returned_port_fraction,
             returned_guide_power_fraction=returned_guide_fraction,
             launched_ray_weight=state["launched_weight"], hit_records=hit_records,
             guide_mm=args.guide_mm, freq_ghz=args.freq_ghz,
             axial_bins=args.axial_bins, angular_bins=args.angular_bins,
             rays_reaching_segment_cap=state["rays_reaching_segment_cap"],
             ray_weight_reaching_segment_cap_w=cap_ray_weight,
             encounter_names=np.array(tuple(state["encounter_counts"])),
             encounter_counts=np.array(tuple(state["encounter_counts"].values())),
             returned_guide_hits=state["returned_guide_hits"], converged=converged,
             peak_bin_relative_error=err)


if __name__ == "__main__":
    main()
