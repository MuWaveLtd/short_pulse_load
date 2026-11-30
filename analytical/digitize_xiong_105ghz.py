#!/usr/bin/env python3
"""Digitize published curves from Xiong et al. (2022), figures 5, 6, 8, 9, 10.

The PDF raster is traced in pixel coordinates using the printed plot axes. This
does not infer unreported mirror dimensions or tune the analytical model.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent / "generated_data" / "analytical"
DEFAULT_PDF = HERE.parent / "literature" / (
    "Study of a 105 GHz short-pulse dummy load for the electron cyclotron "
    "resonance heating system with the quasi-optical method - S..pdf"
)


def render_page(pdf: Path, page: int, temp_dir: Path) -> Image.Image:
    output = temp_dir / f"paper-page-{page}.png"
    subprocess.run(
        [
            "pdftoppm", "-f", str(page), "-l", str(page), "-r", "300",
            "-png", "-singlefile", str(pdf), str(output.with_suffix("")),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return Image.open(output).convert("RGB")


def curve_mask(image: Image.Image, color: str) -> np.ndarray:
    rgb = np.asarray(image, dtype=np.int32)
    if color == "dark":
        gray = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) // 1000
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        return (gray < 125) & (chroma < 45)
    if color == "red":
        red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        return (red > 100) & (red > 1.3 * green) & (red > 1.25 * blue)
    if color == "blue":
        red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        return (blue > 90) & (blue > 1.2 * red) & (blue > 1.1 * green)
    raise ValueError(f"Unknown curve color: {color}")


def trace_curve(
    mask: np.ndarray,
    axes: tuple[int, int, int, int],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    start_y: float,
    exclude_rows: tuple[int, ...] = (),
    start_x: int | None = None,
    max_jump: float = 14,
    x_step: int = 2,
    exclude_margin: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Track a curve through raster pixels, skipping axis/grid rules and short gaps."""
    x0, x1, y0, y1 = axes
    work = mask[y0:y1 + 1, x0:x1 + 1]
    h, w = work.shape
    valid_rows = np.ones(h, dtype=bool)
    for row in exclude_rows:
        local = row - y0
        valid_rows[max(0, local - exclude_margin):min(h, local + exclude_margin + 1)] = False

    xs: list[int] = []
    ys: list[float] = []
    last_points: list[tuple[int, float]] = []
    current_x = max(0, (start_x - x0) if start_x is not None else 0)
    while current_x < w:
        left, right = max(0, current_x - 2), min(w, current_x + 3)
        candidates = np.flatnonzero(np.any(work[:, left:right], axis=1) & valid_rows)
        predicted = start_y - y0
        if last_points:
            predicted = last_points[-1][1]
            if len(last_points) >= 2:
                x_a, y_a = last_points[-2]
                x_b, y_b = last_points[-1]
                predicted += (y_b - y_a) / max(1, x_b - x_a) * (current_x - x_b)
        if candidates.size:
            selected = int(candidates[np.argmin(np.abs(candidates - predicted))])
            # Reject unrelated text/legend pixels when they are far from the tracked line.
            if abs(selected - predicted) <= max_jump:
                y_px = float(selected + y0)
                x_px = current_x + x0
                xs.append(x_px)
                ys.append(y_px)
                last_points.append((current_x, float(selected)))
                if len(last_points) > 2:
                    last_points.pop(0)
        current_x += x_step

    px = np.asarray(xs, dtype=float)
    py = np.asarray(ys, dtype=float)
    data_x = x_limits[0] + (px - x0) / (x1 - x0) * (x_limits[1] - x_limits[0])
    data_y = y_limits[1] - (py - y0) / (y1 - y0) * (y_limits[1] - y_limits[0])
    return data_x, data_y


def trace_extreme(
    mask: np.ndarray,
    axes: tuple[int, int, int, int],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    which: str,
    row_limits: tuple[int, int] | None = None,
    exclude_rows: tuple[int, ...] = (),
    exclude_columns: tuple[int, ...] = (),
    x_step: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = axes
    work = mask[y0:y1 + 1, x0:x1 + 1]
    h, w = work.shape
    valid_rows = np.ones(h, dtype=bool)
    if row_limits is not None:
        low, high = row_limits
        valid_rows[:max(0, low - y0)] = False
        valid_rows[min(h, high + 1 - y0):] = False
    for row in exclude_rows:
        local = row - y0
        valid_rows[max(0, local - 9):min(h, local + 10)] = False
    xs, ys = [], []
    for current_x in range(0, w, x_step):
        x_px = current_x + x0
        if any(abs(x_px - excluded) <= 3 for excluded in exclude_columns):
            continue
        left, right = max(0, current_x - 1), min(w, current_x + 2)
        candidates = np.flatnonzero(np.any(work[:, left:right], axis=1) & valid_rows)
        if not candidates.size:
            continue
        selected = candidates.min() if which == "upper" else candidates.max()
        xs.append(current_x + x0)
        ys.append(float(selected + y0))
    px, py = np.asarray(xs), np.asarray(ys)
    data_x = x_limits[0] + (px - x0) / (x1 - x0) * (x_limits[1] - x_limits[0])
    data_y = y_limits[1] - (py - y0) / (y1 - y0) * (y_limits[1] - y_limits[0])
    return data_x, data_y


def digitize(pdf: Path):
    rows: list[dict[str, str | float]] = []

    def add(figure, series, x_unit, y_unit, data):
        x_values, y_values = data
        rows.extend(
            {
                "figure": figure,
                "series": series,
                "x_unit": x_unit,
                "x": f"{x:.6g}",
                "y_unit": y_unit,
                "y": f"{y:.6g}",
            }
            for x, y in zip(x_values, y_values)
        )

    with tempfile.TemporaryDirectory(prefix="xiong-paper-digitize-") as directory:
        temp_dir = Path(directory)
        p5 = render_page(pdf, 5, temp_dir)
        p6 = render_page(pdf, 6, temp_dir)
        p7 = render_page(pdf, 7, temp_dir)

        # Paper Fig. 5: reflectivity vs load length, quasi-optical calculation.
        fig5 = p5.crop((330, 285, 1125, 785))
        add("5", "quasi_optical", "mm", "%", trace_curve(
            curve_mask(fig5, "dark"), (24, 792, 14, 498),
            (1000, 2000), (0, 10), start_y=225,
            exclude_rows=(14, 111, 208, 304, 401, 498),
        ))

        # Paper Fig. 6: PTFE Fresnel reflectance for S and P polarization.
        fig6 = p5.crop((1480, 285, 2230, 785))
        fig6_axes = (20, 655, 14, 398)
        fig6_mask = curve_mask(fig6, "dark")
        fig6_mask[:, :35] = False
        fig6_mask[30:145, 30:408] = False  # Remove the legend without clipping grazing-angle curves.
        fig6_tick_columns = tuple(20 + angle / 90 * (655 - 20)
                                  for angle in (0, 15, 30, 45, 60, 75, 90))
        s_curve = trace_extreme(
            fig6_mask, fig6_axes, (0, 90), (0, 1), "upper",
            row_limits=(18, 397), exclude_rows=(14, 168, 245, 322, 398),
            exclude_columns=fig6_tick_columns,
        )
        p_curve_visible = trace_extreme(
            fig6_mask, fig6_axes, (0, 90), (0, 1), "lower",
            row_limits=(18, 397), exclude_rows=(14, 168, 245, 322, 398),
            exclude_columns=fig6_tick_columns,
        )
        p_angles = np.arange(0.0, 55.0, 0.5)
        p_values = np.zeros_like(p_angles)
        visible = p_curve_visible[0] >= 55.0
        p_angles = np.concatenate((p_angles, p_curve_visible[0][visible]))
        p_values = np.concatenate((p_values, p_curve_visible[1][visible]))
        add("6", "S", "degree", "fraction", s_curve)
        add("6", "P", "degree", "fraction", (p_angles, p_values))

        # Paper Fig. 8: quasi-optical and ray-tracing reflectivity vs frequency.
        fig8 = p6.crop((300, 1720, 1150, 2270))
        fig8_mask = curve_mask(fig8, "dark")
        for series, seed in (("quasi_optical", 308), ("ray_tracing", 384)):
            add("8", series, "GHz", "%", trace_curve(
                fig8_mask, (24, 831, 24, 449), (95, 195), (0, 5), seed,
                exclude_rows=(24, 109, 194, 279, 364, 449),
                max_jump=14,
            ))

        # Paper Fig. 9: use the inset to trace z=150..450 mm where the main
        # plot is obscured; use the main plot outside that interval.
        fig9 = p6.crop((1270, 1720, 2280, 2270))
        main_axes = (96, 992, 20, 516)
        inset_axes = (508, 958, 155, 401)
        fig9_mask = curve_mask(fig9, "dark")
        fig9_blue = curve_mask(fig9, "blue")
        for series, mask, seed_main, seed_inset in (
            ("quasi_optical", fig9_mask, 493, 218),
            ("ray_tracing", fig9_blue, 342, 218),
        ):
            if series == "quasi_optical":
                main_left = trace_curve(
                    mask, main_axes, (0, 1500), (0, 1), seed_main,
                    exclude_rows=(20, 119, 218, 318, 417, 516),
                    start_x=96, max_jump=600,
                )
                main_tail = trace_curve(
                    mask, main_axes, (0, 1500), (0, 1), 446,
                    exclude_rows=(20, 119, 218, 318, 417, 516),
                    start_x=365, max_jump=14,
                )
                tail_selection = main_tail[0] > 450
                main_left = (
                    np.concatenate((main_left[0][main_left[0] < 150],
                                    main_tail[0][tail_selection])),
                    np.concatenate((main_left[1][main_left[0] < 150],
                                    main_tail[1][tail_selection])),
                )
            else:
                main_left = trace_curve(
                    mask, main_axes, (0, 1500), (0, 1), seed_main,
                    exclude_rows=(20, 119, 218, 318, 417, 516),
                    start_x=130, max_jump=14,
                )
            # The black and blue inset curves overlap; use their visible shared pixels for the black trace.
            zoom_mask = mask | fig9_blue if series == "quasi_optical" else mask
            zoom = trace_curve(
                zoom_mask, inset_axes, (150, 450), (0, 0.8), seed_inset,
                exclude_rows=(155, 216, 278, 339, 401),
                start_x=508,
            )
            keep_main = (main_left[0] < 150) | (main_left[0] > 450)
            combined_x = np.concatenate((main_left[0][keep_main], zoom[0]))
            combined_y = np.concatenate((main_left[1][keep_main], zoom[1]))
            order = np.argsort(combined_x)
            add("9", series, "mm", "normalized", (combined_x[order], combined_y[order]))

        # Paper Fig. 10(a): quasi-optical normalized axial density.
        fig10a = p7.crop((190, 130, 1200, 820))
        for series, color, seed in (
            ("with_small_mirror", "dark", 427),
            ("without_small_mirror", "red", 630),
        ):
            mask = curve_mask(fig10a, color)
            if series == "with_small_mirror":
                mask[166:172, 175:] = False
            mask[190:278, 596:966] = False
            trace = trace_curve(
                mask, (96, 992, 166, 661),
                (0, 1500), (0, 1), seed,
                exclude_rows=(166, 265, 364, 463, 562, 661),
                start_x=138 if series == "with_small_mirror" else 96,
                max_jump=600,
            )
            add("10a", series, "mm", "normalized", trace)

        # Paper Fig. 10(b): ray-tracing normalized axial density.
        fig10b = p7.crop((190, 840, 1200, 1430))
        for series, color, seed in (
            ("with_small_mirror", "dark", 100),
            ("without_small_mirror", "red", 260),
        ):
            mask = curve_mask(fig10b, color)
            if series == "with_small_mirror":
                mask[40:46, 195:] = False
            else:
                mask[40:46, :] = False
            mask[64:151, 596:966] = False
            add("10b", series, "mm", "normalized", trace_curve(
                mask, (96, 992, 40, 535),
                (0, 1500), (0, 1), seed,
                exclude_rows=(40, 139, 238, 337, 436, 535),
                start_x=138,
                max_jump=600,
            ))
    return rows


def validate_digitized(rows):
    series = {}
    for row in rows:
        series.setdefault((row["figure"], row["series"]), []).append(
            (float(row["x"]), float(row["y"]))
        )
    expected = {
        ("5", "quasi_optical"),
        ("6", "S"),
        ("6", "P"),
        ("8", "quasi_optical"),
        ("8", "ray_tracing"),
        ("9", "quasi_optical"),
        ("9", "ray_tracing"),
        ("10a", "with_small_mirror"),
        ("10a", "without_small_mirror"),
        ("10b", "with_small_mirror"),
        ("10b", "without_small_mirror"),
    }
    if set(series) != expected:
        raise ValueError(f"Unexpected digitized series: {set(series) ^ expected}")

    def peak(figure, name):
        return max(y for _, y in series[(figure, name)])

    def late_peak(figure, name, start_x):
        return max(y for x, y in series[(figure, name)] if x > start_x)

    low_angle_s = [y for x, y in series[("6", "S")] if x < 5]
    checks = {
        "Figure 6 S curve should start near normal-incidence reflectance": bool(low_angle_s) and max(low_angle_s) < 0.1,
        "Figure 6 S reflectance should approach unity": peak("6", "S") > 0.9,
        "Figure 6 P reflectance should rise at grazing incidence": peak("6", "P") > 0.75,
        "Figure 9 quasi-optical peak should be near unity": peak("9", "quasi_optical") > 0.95,
        "Figure 9 ray-tracing peak should be about 0.6": 0.5 < peak("9", "ray_tracing") < 0.7,
        "Figure 10(a) quasi-optical peak should be near unity": peak("10a", "with_small_mirror") > 0.95,
        "Figure 10(b) ray-tracing peak should be near unity": peak("10b", "with_small_mirror") > 0.95,
        "Figure 10(a) small-mirror tail should remain near zero": late_peak("10a", "with_small_mirror", 600) < 0.05,
        "Figure 10(b) small-mirror tail should remain near zero": late_peak("10b", "with_small_mirror", 600) < 0.1,
    }
    failed = [message for message, passed in checks.items() if not passed]
    if failed:
        raise ValueError("Digitization quality check failed: " + "; ".join(failed))


def write_csv(rows, path: Path):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("figure", "series", "x_unit", "x", "y_unit", "y"))
        writer.writeheader()
        writer.writerows(rows)


def plot_digitized(rows, path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = [
        ("5", "Reflectivity vs load length", "Length [mm]", "Reflectivity [%]",
         ["quasi_optical"]),
        ("6", "PTFE Fresnel reflectivity", "Incident angle [deg]", "Reflectance [-]",
         ["S", "P"]),
        ("8", "Reflectivity vs frequency", "Frequency [GHz]", "Reflectivity [%]",
         ["quasi_optical", "ray_tracing"]),
        ("9", "Figure 9 axial profile", "Axial position [mm]", "Normalized density [-]",
         ["quasi_optical", "ray_tracing"]),
        ("10a", "Figure 10(a) quasi-optical", "Axial position [mm]", "Normalized density [-]",
         ["with_small_mirror", "without_small_mirror"]),
        ("10b", "Figure 10(b) ray tracing", "Axial position [mm]", "Normalized density [-]",
         ["with_small_mirror", "without_small_mirror"]),
    ]
    colors = {
        "quasi_optical": "black",
        "ray_tracing": "tab:blue",
        "S": "black",
        "P": "tab:gray",
        "with_small_mirror": "black",
        "without_small_mirror": "tab:red",
    }
    for ax, (figure, title, xlabel, ylabel, series_list) in zip(axes.flat, panels):
        for series in series_list:
            selected = [r for r in rows if r["figure"] == figure and r["series"] == series]
            if selected:
                x = np.asarray([float(r["x"]) for r in selected])
                y = np.asarray([float(r["y"]) for r in selected])
                ax.plot(x, y, color=colors[series], lw=1.5, label=series.replace("_", " "))
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.25)
        if len(series_list) > 1:
            ax.legend(fontsize=8)
    fig.suptitle("Pixel-digitized curves from Xiong et al. (2022)", fontsize=14)
    fig.text(
        0.5,
        -0.02,
        "Figure 9 inset curves overlap; the quasi-optical trace follows their shared visible pixels.",
        ha="center",
        fontsize=8,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Local paper PDF.")
    parser.add_argument(
        "--csv", type=Path, default=OUTPUT_DIR / "xiong_105ghz_digitized.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--plot", type=Path, default=OUTPUT_DIR / "xiong_105ghz_digitized_plots.png",
        help="Output plot path.",
    )
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"Paper PDF not found: {args.pdf}")
    rows = digitize(args.pdf)
    validate_digitized(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.csv)
    plot_digitized(rows, args.plot)
    print(f"Digitized {len(rows)} samples from figures 5, 6, 8, 9 and 10.")
    print(f"CSV: {args.csv}")
    print(f"Plot: {args.plot}")


if __name__ == "__main__":
    main()
