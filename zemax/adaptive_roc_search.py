#!/usr/bin/env python3
"""Adaptively refine sampled mirror ROC choices for the 100 mm, 28 GHz guide."""
import argparse
import csv
import math
import subprocess
import tempfile
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from optimize_design_space import DEFAULT_OUTPUT, run_trace, score_map
from postprocess_steel_reflectance import process_case

GUIDE_MM = 100.0
FREQUENCY_GHZ = 28.0
POWER_W = 100000.0
WALL_REFLECTANCE = 0.15
PULSE_MS = 100.0
NIB_ROC_MM = 500.0
BASE_METRICS = DEFAULT_OUTPUT / "design_space_metrics.csv"
SEARCH_OUTPUT = DEFAULT_OUTPUT / "adaptive_roc_search"


def value(row, key):
    return float(row[key])


def dimensions(row):
    return (row["case"], value(row, "length_mm"), value(row, "load_radius_mm"),
            value(row, "nib_radius_mm"))


def config_key(row):
    return (*dimensions(row), value(row, "mirror_roc_mm"))


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_row(path, row):
    has_header = path.exists() and path.stat().st_size > 0
    with path.open("a" if has_header else "w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(row))
        if not has_header:
            writer.writeheader()
        writer.writerow(row)


def load_metrics(args):
    rows = read_rows(args.base_metrics)
    for path in sorted(args.out.glob("roc_refinement_round_*.csv")):
        rows.extend(read_rows(path))
    if not rows:
        raise FileNotFoundError(f"No base metrics found at {args.base_metrics}")
    return rows


def plan_refinement(rows, max_roc):
    groups = defaultdict(list)
    for row in rows:
        groups[dimensions(row)].append(row)
    plans = {}
    for (case, length, radius, nib_radius), group in groups.items():
        by_roc = {value(row, "mirror_roc_mm"): row for row in group}
        rocs = sorted(by_roc)
        winner_index = min(range(len(rocs)), key=lambda index: value(
            by_roc[rocs[index]], "peak_50mm_band_absorbed_w_cm2"))
        winner = rocs[winner_index]
        proposals = []
        if winner_index == len(rocs) - 1:
            proposals.append((0.5 * (rocs[-2] + winner), "midpoint below upper-bound winner"))
            for factor in (1.25, 1.5, 2.0):
                roc = round(winner * factor / 25.0) * 25.0
                if roc <= max_roc:
                    proposals.append((roc, "extend upper ROC range"))
        elif winner_index == 0:
            proposals.append((0.5 * (winner + rocs[1]), "midpoint above lower-bound winner"))
            for factor in (0.9, 0.8):
                roc = round(winner * factor / 25.0) * 25.0
                if roc > radius - 10.0:
                    proposals.append((roc, "extend lower ROC range"))
        else:
            proposals.extend(((0.5 * (rocs[winner_index - 1] + winner), "refine below winner"),
                              (0.5 * (winner + rocs[winner_index + 1]), "refine above winner")))
        for roc, reason in proposals:
            roc = round(roc / 25.0) * 25.0
            if roc <= radius - 10.0 or roc in by_roc:
                continue
            key = (case, length, radius, nib_radius, roc)
            plans[key] = {"case": case, "length_mm": length, "radius_mm": radius,
                          "nib_radius_mm": nib_radius, "mirror_roc_mm": roc, "reason": reason}
    return list(plans.values())


def validation_plan(rows, gap_limit_pct, max_groups):
    groups = defaultdict(list)
    for row in rows:
        groups[dimensions(row)].append(row)
    selected = []
    for key, group in groups.items():
        by_roc = {value(row, "mirror_roc_mm"): row for row in group}
        ordered = sorted(by_roc.values(), key=lambda row: value(
            row, "peak_50mm_band_absorbed_w_cm2"))
        if len(ordered) < 2:
            continue
        rocs = sorted(by_roc)
        winner_roc = value(ordered[0], "mirror_roc_mm")
        best_score = value(ordered[0], "peak_50mm_band_absorbed_w_cm2")
        runner_score = value(ordered[1], "peak_50mm_band_absorbed_w_cm2")
        gap = 100.0 * (runner_score - best_score) / max(best_score, 1e-12)
        boundary = winner_roc in (rocs[0], rocs[-1])
        if boundary or gap <= gap_limit_pct:
            selected.append((0 if boundary else 1, gap, key, ordered[:2], boundary))
    selected.sort(key=lambda item: (item[0], item[1]))
    if max_groups:
        selected = selected[:max_groups]
    plans = []
    for _, gap, key, candidates, boundary in selected:
        for rank, row in enumerate(candidates, 1):
            plans.append({"case": key[0], "length_mm": key[1], "radius_mm": key[2],
                          "nib_radius_mm": key[3], "mirror_roc_mm": value(row, "mirror_roc_mm"),
                          "screening_rank": rank,
                          "screening_score_w_cm2": value(row, "peak_50mm_band_absorbed_w_cm2"),
                          "winner_runnerup_gap_pct": gap,
                          "winner_at_search_boundary": boundary})
    return plans, len(selected)


def make_trace_args(args, rays, batches, error, seed):
    return Namespace(guide_mm=GUIDE_MM, freq_ghz=FREQUENCY_GHZ, power_w=POWER_W,
                     nib_roc_mm=NIB_ROC_MM, rays=rays, seed=seed, max_batches=batches,
                     target_error=error, max_segments=args.max_segments,
                     axial_bins=args.axial_bins, angular_bins=args.angular_bins,
                     windows_python=args.windows_python)


def run_case(args, config, stage, rays, batches, error, seed, replicate, log_dir):
    run_args = make_trace_args(args, rays, batches, error, seed)
    stem = (f"{stage}_{config['case']}_L{config['length_mm']:g}_R{config['radius_mm']:g}_"
            f"ROC{config['mirror_roc_mm']:g}_nr{config['nib_radius_mm']:g}_rep{replicate}")
    with tempfile.TemporaryDirectory(prefix="adaptive_roc_", dir=args.out) as temp:
        raw_path = run_trace(run_args, config, Path(temp), log_dir / f"{stem}.log")
        row, plotted = process_case(raw_path, Path(temp), WALL_REFLECTANCE,
                                    PULSE_MS / 1000.0, config["case"])
    row.update({"case": config["case"], "case_axis": config["case"],
                "length_mm": config["length_mm"], "load_radius_mm": config["radius_mm"],
                "load_diameter_mm": 2.0 * config["radius_mm"],
                "nib_radius_mm": config["nib_radius_mm"], "nib_roc_mm": NIB_ROC_MM,
                "guide_mm": GUIDE_MM, "frequency_ghz": FREQUENCY_GHZ,
                "input_power_kw": POWER_W / 1000.0,
                "wall_power_reflectance": WALL_REFLECTANCE,
                "seed": seed, "replicate": replicate, "search_stage": stage})
    row.update(score_map(plotted, config["length_mm"]))
    return row


def run_refinements(args, rows):
    log_dir = args.out / "trace_logs"
    log_dir.mkdir(exist_ok=True)
    for round_number in range(1, args.refinement_rounds + 1):
        plans = plan_refinement(rows, args.max_high_roc_mm)
        result_path = args.out / f"roc_refinement_round_{round_number}.csv"
        existing = {config_key(row) for row in rows}
        pending = [plan for plan in plans if (plan["case"], plan["length_mm"], plan["radius_mm"],
                   plan["nib_radius_mm"], plan["mirror_roc_mm"]) not in existing]
        write_rows(args.out / f"roc_refinement_plan_round_{round_number}.csv", pending)
        print(f"Refinement round {round_number}: {len(pending)} new ROC samples.")
        for index, plan in enumerate(pending, 1):
            config = {name: plan[name] for name in
                      ("case", "length_mm", "radius_mm", "nib_radius_mm", "mirror_roc_mm")}
            result = run_case(args, config, f"refine{round_number}", args.refinement_rays,
                              args.refinement_max_batches, args.refinement_target_error,
                              args.refinement_seed + round_number, 0, log_dir)
            append_row(result_path, result)
            rows.append(result)
            print(f"  [{index}/{len(pending)}] D={2 * config['radius_mm']:g} "
                  f"L={config['length_mm']:g} ROC={config['mirror_roc_mm']:g}: "
                  f"{result['peak_50mm_band_absorbed_w_cm2']:.3f} W/cm2")
        if not pending:
            break
    return rows


def write_optima(rows, path):
    groups = defaultdict(list)
    for row in rows:
        groups[dimensions(row)].append(row)
    result = []
    for key, group in groups.items():
        by_roc = {value(row, "mirror_roc_mm"): row for row in group}
        ordered = sorted(by_roc.values(), key=lambda row: value(
            row, "peak_50mm_band_absorbed_w_cm2"))
        rocs = sorted(by_roc)
        best, runner = ordered[:2]
        best_score = value(best, "peak_50mm_band_absorbed_w_cm2")
        result.append({"case": key[0], "length_mm": key[1], "load_radius_mm": key[2],
                       "load_diameter_mm": 2 * key[2], "nib_radius_mm": key[3],
                       "best_sampled_roc_mm": value(best, "mirror_roc_mm"),
                       "best_peak50_w_cm2": best_score,
                       "runnerup_gap_pct": 100 * (value(runner, "peak_50mm_band_absorbed_w_cm2")
                                                   - best_score) / max(best_score, 1e-12),
                       "best_at_search_boundary": value(best, "mirror_roc_mm") in (rocs[0], rocs[-1]),
                       "peak_bin_converged": best["source_converged_peak_bin"]})
    write_rows(path, result)


def run_validation(args, rows):
    plans, group_count = validation_plan(rows, args.validation_gap_pct,
                                         args.max_validation_groups)
    write_rows(args.out / "roc_validation_plan.csv", plans)
    print(f"Validation: {group_count} geometry groups, {len(plans)} candidates, "
          f"{len(plans) * args.validation_repeats} possible traces.")
    result_path = args.out / "roc_validation_runs.csv"
    results = read_rows(result_path)
    done = {(config_key(row), int(value(row, "seed"))) for row in results}
    log_dir = args.out / "trace_logs"
    log_dir.mkdir(exist_ok=True)
    for plan in plans:
        config = {"case": plan["case"], "length_mm": plan["length_mm"],
                  "radius_mm": plan["radius_mm"], "nib_radius_mm": plan["nib_radius_mm"],
                  "mirror_roc_mm": plan["mirror_roc_mm"]}
        for replicate in range(args.validation_repeats):
            seed = args.validation_seed_start + replicate * 20
            key = (*dimensions({**config, "load_radius_mm": config["radius_mm"]}),
                   config["mirror_roc_mm"])
            if (key, seed) in done:
                continue
            result = run_case(args, config, "validation", args.validation_rays,
                              args.validation_max_batches, args.validation_target_error,
                              seed, replicate + 1, log_dir)
            append_row(result_path, result)
            results.append(result)
            done.add((config_key(result), seed))
            print(f"  {config['case']} D={2 * config['radius_mm']:g} "
                  f"L={config['length_mm']:g} ROC={config['mirror_roc_mm']:g} "
                  f"replicate={replicate + 1}: peak50="
                  f"{result['peak_50mm_band_absorbed_w_cm2']:.3f}, "
                  f"converged={result['source_converged_peak_bin']}")
    summary = summarize_validation(results, args.out)
    write_rows(args.out / "roc_validation_summary.csv", summary)
    return summary


def summarize_validation(rows, output_dir):
    groups = defaultdict(list)
    for row in rows:
        groups[config_key(row)].append(row)
    summaries = []
    for key, group in groups.items():
        scores = [value(row, "peak_50mm_band_absorbed_w_cm2") for row in group]
        powers = [value(row, "absorbed_wall_encounter_sum_kW") for row in group]
        summaries.append({"case": key[0], "length_mm": key[1], "load_radius_mm": key[2],
                          "load_diameter_mm": 2 * key[2], "nib_radius_mm": key[3],
                          "mirror_roc_mm": key[4], "replicates": len(group),
                          "mean_peak50_w_cm2": mean(scores),
                          "sd_peak50_w_cm2": stdev(scores) if len(scores) > 1 else 0.0,
                          "mean_absorbed_power_kw": mean(powers),
                          "sd_absorbed_power_kw": stdev(powers) if len(powers) > 1 else 0.0,
                          "all_peak_bins_converged": all(row["source_converged_peak_bin"] == "True"
                                                          for row in group)})
    by_group = defaultdict(list)
    for row in summaries:
        by_group[dimensions(row)].append(row)
    comparisons = []
    for key, group in by_group.items():
        ordered = sorted(group, key=lambda row: value(row, "mean_peak50_w_cm2"))
        if len(ordered) < 2:
            continue
        best, runner = ordered[:2]
        gap = value(runner, "mean_peak50_w_cm2") - value(best, "mean_peak50_w_cm2")
        combined_2se = 2 * math.sqrt(value(best, "sd_peak50_w_cm2") ** 2 / value(best, "replicates")
                                     + value(runner, "sd_peak50_w_cm2") ** 2 / value(runner, "replicates"))
        comparisons.append({"case": key[0], "length_mm": key[1], "load_radius_mm": key[2],
                            "load_diameter_mm": 2 * key[2], "nib_radius_mm": key[3],
                            "best_mean_roc_mm": value(best, "mirror_roc_mm"),
                            "runnerup_mean_roc_mm": value(runner, "mirror_roc_mm"),
                            "mean_score_gap_w_cm2": gap, "two_combined_standard_errors_w_cm2": combined_2se,
                            "resolved_at_2se": gap > combined_2se})
    write_rows(output_dir / "roc_validation_comparison.csv", comparisons)
    return summaries


def save_score_curves(rows, validation_rows, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for row in rows:
        groups[dimensions(row)].append(row)
    validated = defaultdict(list)
    for row in validation_rows:
        validated[dimensions(row)].append(row)
    radii = sorted({key[2] for key in groups})
    lengths = sorted({key[1] for key in groups})
    for case in sorted({key[0] for key in groups}):
        fig, axes = plt.subplots(len(radii), len(lengths), figsize=(15, 10),
                                 sharex=True, squeeze=False, constrained_layout=True)
        for row_index, radius in enumerate(radii):
            for column_index, length in enumerate(lengths):
                ax = axes[row_index, column_index]
                key = (case, length, radius, next(k[3] for k in groups
                                                  if k[0] == case and k[1] == length and k[2] == radius))
                curve = sorted(groups[key], key=lambda row: value(row, "mirror_roc_mm"))
                ax.plot([value(row, "mirror_roc_mm") for row in curve],
                        [value(row, "peak_50mm_band_absorbed_w_cm2") for row in curve],
                        "o-", ms=3, lw=1, label="Screen/refinement")
                best = min(curve, key=lambda row: value(row, "peak_50mm_band_absorbed_w_cm2"))
                ax.axvline(value(best, "mirror_roc_mm"), color="0.4", ls=":", lw=0.8)
                for row in validated.get(key, []):
                    ax.errorbar(value(row, "mirror_roc_mm"), value(row, "mean_peak50_w_cm2"),
                                yerr=value(row, "sd_peak50_w_cm2"), fmt="s", color="tab:red",
                                ms=4, capsize=2, label="repeat mean +/- 1 SD")
                ax.set_xscale("log")
                ax.grid(True, which="both", alpha=0.2)
                ax.set_title(f"D={2 * radius:g} mm, L={length:g} mm", fontsize=8)
                if row_index == len(radii) - 1:
                    ax.set_xlabel("Mirror ROC [mm, log scale]")
                if column_index == 0:
                    ax.set_ylabel("Peak 50 mm density [W/cm2]")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8)
        fig.suptitle(f"ROC score curves: {case}; guide 100 mm, 28 GHz; lower is better")
        fig.savefig(output_dir / f"roc_score_curves_{case}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "refine", "validate", "all"), default="plan")
    parser.add_argument("--base-metrics", type=Path, default=BASE_METRICS)
    parser.add_argument("--out", type=Path, default=SEARCH_OUTPUT)
    parser.add_argument("--windows-python", default=r"C:\Users\GabrielBlackett\zemax-venv\Scripts\python.exe")
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--max-high-roc-mm", type=float, default=24000.0)
    parser.add_argument("--refinement-rays", type=int, default=100000)
    parser.add_argument("--refinement-max-batches", type=int, default=5)
    parser.add_argument("--refinement-target-error", type=float, default=0.10)
    parser.add_argument("--refinement-seed", type=int, default=20000)
    parser.add_argument("--validation-gap-pct", type=float, default=10.0)
    parser.add_argument("--max-validation-groups", type=int, default=0,
                        help="0 validates all close or boundary-selected groups")
    parser.add_argument("--validation-repeats", type=int, default=3)
    parser.add_argument("--validation-seed-start", type=int, default=50000)
    parser.add_argument("--validation-rays", type=int, default=200000)
    parser.add_argument("--validation-max-batches", type=int, default=10)
    parser.add_argument("--validation-target-error", type=float, default=0.05)
    parser.add_argument("--max-segments", type=int, default=128)
    parser.add_argument("--axial-bins", type=int, default=240)
    parser.add_argument("--angular-bins", type=int, default=144)
    args = parser.parse_args()
    if args.refinement_rounds < 1 or args.validation_repeats < 2:
        parser.error("refinement rounds must be positive and validation repeats must be at least 2")
    if args.max_high_roc_mm <= 0 or args.validation_gap_pct < 0:
        parser.error("maximum ROC must be positive and validation gap cannot be negative")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_metrics(args)
    plans = plan_refinement(rows, args.max_high_roc_mm)
    write_rows(args.out / "roc_refinement_plan_round_1.csv", plans)
    validation, selected_groups = validation_plan(rows, args.validation_gap_pct,
                                                  args.max_validation_groups)
    write_rows(args.out / "roc_validation_plan.csv", validation)
    print(f"Fixed guide={GUIDE_MM:g} mm, frequency={FREQUENCY_GHZ:g} GHz; "
          f"{len(rows)} existing metrics, {len(plans)} initial ROC samples.")
    print(f"Validation plan: {selected_groups} groups, {len(validation)} candidates x "
          f"{args.validation_repeats} repeats. Plans saved under {args.out}.")
    if args.stage == "plan":
        return
    if args.stage in ("refine", "all"):
        rows = run_refinements(args, rows)
        write_optima(rows, args.out / "refined_optima.csv")
    validation_rows = []
    if args.stage in ("validate", "all"):
        if args.stage == "validate":
            rows = load_metrics(args)
        validation_rows = run_validation(args, rows)
    if args.stage != "validate":
        validation_rows = summarize_validation(read_rows(args.out / "roc_validation_runs.csv"), args.out)
    save_score_curves(rows, validation_rows, args.out)
    print("Only repeat-stable, interior minima should be treated as selected designs.")


if __name__ == "__main__":
    main()