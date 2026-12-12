"""Build reproducible P2-lite summaries from existing result tables."""
import argparse
from pathlib import Path

import pandas as pd

KEYS = ["split", "init_time", "target", "method"]
AOD_TARGETS = ["direct", "persistence", "residual"]


def markdown(frame):
    def cell(value):
        if pd.isna(value):
            return "NA"
        return f"{value:.5g}" if isinstance(value, float) else str(value)

    names = list(map(str, frame.columns))
    lines = ["| " + " | ".join(names) + " |", "| " + " | ".join(["---"] * len(names)) + " |"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def summarize(out):
    if not (out / "experiment_complete.json").is_file():
        raise ValueError("Missing completed experiment outputs")
    scores = pd.read_csv(out / "metrics.csv")
    tails = pd.read_csv(out / "tail_metrics.csv")
    spectrum = pd.read_csv(out / "spectrum.csv")
    focus = tails.query("domain == 'shared_backbone' and fraction == 0.01")
    joined = scores.merge(focus[KEYS + ["hotspot_sse", "hotspot_rmse", "outside_rmse", "hotspot_iou",
                                      "hotspot_recall", "hotspot_sign_accuracy"]],
                          on=KEYS, validate="one_to_one")
    keys = ["split", "target", "method", "coefficients", "uses_evaluation_target"]
    columns = ["rmse", "mae", "rrmse", "relative_sse_gain", "state_rmse", "raw_backbone_rmse",
               "hotspot_sse", "hotspot_rmse", "outside_rmse", "peak_ratio", "true_peak_site_ratio",
               "abs_p99_bias", "abs_p999_bias", "between_bin_energy_fraction", "hotspot_iou", "hotspot_recall", "hotspot_sign_accuracy"]
    grouped = joined.groupby(keys, sort=True)
    summary = grouped.size().rename("dates").to_frame().join(grouped[columns].mean()).reset_index()
    summary.to_csv(out / "method_summary.csv", index=False)
    is_coarse = summary["split"].eq("expanding") & summary["method"].str.startswith("coarse_")
    scale = summary.loc[is_coarse, ["target", "method", "between_bin_energy_fraction"]]
    daily = joined.query("split == 'expanding' and method == 'eof_r2'")
    rel = daily.pivot(index="init_time", columns="target", values="rrmse").reindex(columns=AOD_TARGETS)
    if len(rel) != 4 or rel.isna().any().any():
        order_notes = "The four-date rank-2 comparison contains undefined relative scores."
    else:
        counts = rel.eq(rel.min(axis=1), axis=0).sum()
        order_notes = "Lowest expanding rank-2 RRMSE, ties included: " + ", ".join(
            f"{name} {counts[name]}/4" for name in AOD_TARGETS) + "."
    rank2 = summary.query("method == 'eof_r2'")[["split", "target", "dates", "rrmse", "state_rmse"]]
    desc = spectrum.query("split == 'descriptive' and mode == 2")[["target", "cumulative_fraction"]]
    tail = summary.query("split == 'expanding'")[["target", "method", "coefficients", "state_rmse",
                                                 "hotspot_rmse", "peak_ratio", "hotspot_iou", "hotspot_sign_accuracy"]]
    lines = [
        "# P2-lite | AOD 12 h direct", "",
        "Exploratory analysis of one S1 date block. Eight-date fits are descriptive. Expanding and fixed fits",
        "use historical training dates. Evaluation-target projections and cell averages are Oracle reconstructions.",
        "", "## Relative compressibility and physical accuracy", "",
        "Rank-2 cumulative training variance on all eight dates:", "", markdown(desc), "",
        markdown(rank2), "", order_notes, "",
        "Use the paired date rows in metrics.csv to compare relative compressibility. A smaller absolute",
        "residual RMSE can coexist with a larger relative error. The tables characterize structure in the archive.",
        "These estimates provide no direct attribution to a transport mechanism.", "",
        "Between-bin energy fraction of the training-centered evaluation fields, before interpolation:", "", markdown(scale), "",
        "## Extreme-error fidelity and coefficient budgets", "", markdown(tail), "",
        "The shared hotspot is always selected by the observed AI-GAMFS residual. Peak ratio compares overall",
        "maximum magnitude; true_peak_site_ratio in method_summary.csv gives the ratio at the observed peak site.",
        "P99/P99.9 differences and hotspot sign accuracy separate amplitude and sign losses from location errors.",
        "Coarse-grid coefficients and EOF coefficients have different spatial support. Their counts are explicit.", "",
        "## Reading the result against Assumption 1", "",
        "Compare the expanding and fixed rank-2 results with their own rank-0 baselines, first in global score",
        "and then on the same hotspot. A training/evaluation gap points to limited temporal reuse. If global",
        "error falls while hotspot IoU or peak retention remains weak, prioritize a local or multiscale comparison.",
        "If a small rank improves both, it supports a focused repeat on an independent date block. The one-block",
        "archive cannot determine the conditional distribution, score regularity, or deployed forecast skill.", "",
        "Detailed counts, dates, cost and tail thresholds are in splits.csv, representation_cost.csv and tail_metrics.csv.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    summarize(parser.parse_args().out)
