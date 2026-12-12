"""Render English publication figures from saved P2-lite tables and arrays."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

COLORS = dict(direct="#2676a7", persistence="#ba641d", residual="#24775c")
LABELS = dict(direct="Reference state", persistence="Persistence residual", residual="AI-GAMFS residual")
SPLITS = {"descriptive": "In sample (all 8 dates)", "expanding": "Oracle / expanding",
          "fixed": "Oracle / fixed first 4 dates"}


def save(fig, out, name, dpi):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{name}.{extension}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def map_field(ax, field, lat, lon, title, limit=None, cmap="RdBu_r"):
    dx, dy = (lon[1] - lon[0])/2, (lat[1] - lat[0])/2
    maximum = None if limit is None else max(limit, 1e-15)
    image = ax.imshow(field, origin="lower", extent=(lon[0]-dx, lon[-1]+dx, lat[0]-dy, lat[-1]+dy),
                      aspect="auto", interpolation="nearest", cmap=cmap,
                      vmin=None if limit is None else -maximum, vmax=maximum, rasterized=True)
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (deg)", ylabel="Latitude (deg)", title=title,
           xticks=[-180, -90, 0, 90, 180], yticks=[-90, -45, 0, 45, 90])
    return image


def curves(metrics, spectrum, folder, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for target, frame in spectrum.query("split == 'descriptive'").groupby("target"):
        axes[0].semilogy(frame["mode"], frame.eigenvalue, "o-", color=COLORS[target], label=LABELS[target])
        axes[1].plot(frame["mode"], frame.cumulative_fraction, "o-", color=COLORS[target], label=LABELS[target])
    axes[0].set(xlabel="EOF mode", ylabel="Weighted eigenvalue")
    axes[1].set(xlabel="EOF modes retained", ylabel="Cumulative explained variance", ylim=(0, 1.04))
    axes[0].legend(frameon=False)
    fig.suptitle("S1 AOD, 12 h direct: descriptive spectrum")
    save(fig, folder, "01_eof_spectrum", dpi)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for axis, (split, label) in zip(axes, SPLITS.items(), strict=True):
        for target, frame in metrics[(metrics.split == split) & metrics["rank"].notna()].groupby("target"):
            curve = frame.groupby("rank").rrmse.agg(["mean", "min", "max"])
            axis.plot(curve.index, curve["mean"], "o-", label=LABELS[target], color=COLORS[target])
            axis.fill_between(curve.index, curve["min"], curve["max"], color=COLORS[target], alpha=.16)
        axis.axhline(1, color=".45", linewidth=.8, linestyle=":")
        axis.set(xlabel="Rank", ylabel="Relative reconstruction RMSE", title=label)
    axes[0].legend(frameon=False)
    save(fig, folder, "02_rank_reconstruction", dpi)


def maps(out, folder, dpi):
    with np.load(out / "inputs.npz", allow_pickle=False) as inputs:
        lat, lon = inputs["latitude"], inputs["longitude"]
        forecasts, references = inputs["forecast"], inputs["reference"]
        dates = inputs["init_time"].tolist()
    with np.load(out / "models/descriptive_08_residual.npz", allow_pickle=False) as model:
        use = model["support"]
        modes = model["basis"][:3]
        fields = np.full((len(modes), *use.shape), np.nan)
        fields[:, use] = modes / np.sqrt(model["weights"][use])
    fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 3.7), layout="constrained", squeeze=False)
    limit = np.nanpercentile(np.abs(fields), 99)
    for k, (axis, field) in enumerate(zip(axes.flat, fields, strict=True), 1):
        image = map_field(axis, field, lat, lon, f"EOF {k}", limit)
    fig.colorbar(image, ax=list(axes.flat), shrink=.75, label="Weighted-normalized loading")
    fig.suptitle("AI-GAMFS residual EOF modes: descriptive fit")
    save(fig, folder, "03_backbone_eof_modes", dpi)

    from metrics import top

    for path in sorted((out / "reconstructions").glob("*.npz")):
        day = path.stem
        idx = next(i for i, t in enumerate(dates) if t[:10] == day)
        with np.load(path, allow_pickle=False) as archive:
            first, second = (archive[f"expanding__residual__eof_r{k}"] for k in (1, 2))
        valid = np.isfinite(second)
        truth = np.where(valid, references[idx].astype(float) - forecasts[idx], np.nan)
        panels = (truth, first, second, truth - second)
        limit = max(np.nanpercentile(np.abs(field), 99) for field in panels)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for axis, field, title in zip(axes.flat, panels, ("Observed residual", "Rank-1 Oracle", "Rank-2 Oracle",
                                                       "Omitted residual (rank 2)"), strict=True):
            image = map_field(axis, field, lat, lon, title, limit)
        fig.colorbar(image, ax=list(axes.flat), shrink=.8, label="AOD residual (dimensionless)")
        fig.suptitle(f"S1 evaluation date {day} UTC / expanding EOF")
        save(fig, folder, f"04_residual_fields_{day}", dpi)

        truth_hot, predicted_hot = (top(field, valid, .01) for field in (truth, second))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
        for axis, mask, title in zip(axes, (truth_hot, predicted_hot, truth_hot & ~predicted_hot),
                                     ("Observed hotspots", "Rank-2 Oracle hotspots", "Missed hotspots"), strict=True):
            map_field(axis, np.where(mask, 1.0, np.nan), lat, lon, title, cmap="Greys")
            axis.images[0].set_clim(0, 1)
        fig.suptitle(f"S1 {day} UTC / top 1% by absolute residual")
        save(fig, folder, f"08_hotspot_maps_{day}", dpi)


def evaluation(metrics, tail, folder, dpi):
    temporal = metrics[metrics.split.isin(["expanding", "fixed"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, (target, frame) in zip(axes, temporal.groupby("target"), strict=True):
        for (split, rank), daily in frame[frame["rank"].notna()].groupby(["split", "rank"]):
            daily = daily.sort_values("init_time")
            axis.plot(daily.init_time.str[5:10], daily.rrmse, marker="o",
                      linestyle="--" if split=="fixed" else "-", label=f"{split}, r={int(rank)}")
        axis.axhline(1, color=".45", linestyle=":", linewidth=.8)
        axis.set(title=LABELS[target], xlabel="Evaluation date (UTC)", ylabel="RRMSE")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Temporal reconstruction: training-mean baselines and Oracle projections")
    save(fig, folder, "05_daily_reconstruction", dpi)

    expand = temporal.query("split=='expanding'")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, (target, frame) in zip(axes, expand.groupby("target"), strict=True):
        for coarse, group in frame.groupby(frame.method.str.startswith("coarse")):
            points = group.groupby("coefficients").rrmse.agg(["mean", "min", "max"])
            axis.plot(points.index, points["mean"], "o-", label="Coarse grid" if coarse else "EOF")
            axis.fill_between(points.index, points["min"], points["max"], alpha=.15)
        axis.set(title=LABELS[target], xlabel="Per-date coefficients", ylabel="RRMSE", xscale="symlog")
        axis.axhline(1, color=".45", linestyle=":", linewidth=.8)
    axes[0].legend(frameon=False)
    fig.suptitle("Expanding-window Oracle / coefficient budgets")
    save(fig, folder, "06_eof_vs_coarsening", dpi)

    hot = tail.query("split=='expanding' and domain=='shared_backbone' and fraction==0.01")
    joined = expand.merge(hot[["init_time", "target", "method", "hotspot_rmse", "hotspot_iou"]],
                          on=["init_time", "target", "method"], validate="one_to_one")
    summary = joined.groupby(["target", "method"])[["state_rmse", "hotspot_rmse", "hotspot_iou"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    markers = {"eof_r0": "s", "eof_r1": "o", "eof_r2": "^"}
    for axis, metric, label in zip(axes, ("hotspot_rmse", "hotspot_iou"),
                                    ("Shared Top 1% hotspot RMSE", "Shared Top 1% hotspot area IoU"), strict=True):
        for row in summary.itertuples(index=False):
            y = getattr(row, metric)
            axis.scatter(row.state_rmse, y, color=COLORS[row.target], marker=markers.get(row.method, "D"))
            axis.annotate(row.method.replace("coarse_", "").replace("eof_", ""), (row.state_rmse, y),
                          xytext=(3, 3), textcoords="offset points", fontsize=7)
        axis.set(xlabel="Future-state RMSE (AOD)", ylabel=label)
        for target, color in COLORS.items():
            axis.scatter([], [], color=color, label=LABELS[target])
    axes[0].legend(frameon=False)
    fig.suptitle("Global accuracy and extreme-error fidelity / 4-date means")
    save(fig, folder, "07_global_vs_tail", dpi)


def plot(out):
    sys.path.insert(0, str(Path(__file__).resolve().parent.with_name("P2_latent_residual_reconstruction")))
    if not (out / "experiment_complete.json").is_file():
        raise ValueError("Missing completed experiment outputs")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    dpi = yaml.safe_load((out / "config_snapshot.yaml").read_text(encoding="utf-8"))["figure_dpi"]
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    metrics = pd.read_csv(out / "metrics.csv")
    spectrum = pd.read_csv(out / "spectrum.csv")
    tail = pd.read_csv(out / "tail_metrics.csv")
    curves(metrics, spectrum, folder, dpi)
    maps(out, folder, dpi)
    evaluation(metrics, tail, folder, dpi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    plot(parser.parse_args().out)
