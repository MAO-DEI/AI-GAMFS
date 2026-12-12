"""Run the fixed S1 AOD 12 h representation experiment or regenerate its outputs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(HERE.with_name("P1B_multiseason_residual_dataset")),
    str(HERE.with_name("P2_latent_residual_reconstruction")),
]
from catalog import Dataset
from eof import EOF, area_weights
from metrics import TARGETS, fields, moments, ratio, top
from run_experiment import digest, environment, identity, write_json

DEFAULT_S1 = ROOT / "results/P1B_multiseason_residual_dataset/s1_son_block"
DEFAULT_OUTPUT = ROOT / "results/P2_lite_residual_representation/s1_aod12"
TEMPORAL = ("expanding", "fixed")
ORACLE = "oracle_uses_evaluation_target"


def load_samples(archive, config):
    dataset = Dataset(archive)
    dates = [t.isoformat().replace("+00:00", "Z") for t in
             pd.date_range(config["first_init"], periods=config["days"], freq="D")]
    selected = dataset.select("train", times=dates)
    if (list(selected.sort_values("init_time").init_time) != dates
            or set(selected.weather_block) != {"2024-09-02"}
            or set(selected.season) != {"SON"}):
        raise ValueError("The selected archive does not contain exactly the expected S1 training block")
    samples, provenance = [], []
    for stamp in dates:
        sample = dataset.sample(stamp, config["variable"], config["lead_hours"], config["path"])
        if (sample["path"] != config["path"] or
                pd.Timestamp(sample["valid_time"]) != pd.Timestamp(stamp) + pd.Timedelta(hours=config["lead_hours"])):
            raise ValueError(f"Unexpected path or valid time: {stamp}")
        samples.append(sample)
        folder = dataset.folder(stamp)
        provenance.append(dict(init_time=stamp, valid_time=sample["valid_time"], path=sample["path"],
                               source=[identity(folder / name) for name in (
                                   "data/forecasts.nc", "residuals.nc", "status.json")]))
    first = samples[0]
    lat, lon = first["latitude"], first["longitude"]
    for sample in samples:
        if (sample["units"] != first["units"] or not np.array_equal(sample["latitude"], lat)
                or not np.array_equal(sample["longitude"], lon)):
            raise ValueError("S1 shards disagree on the grid or units")
    if (np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0)
            or not np.isclose(lon[-1] - lon[0] + (lon[1] - lon[0]), 360)):
        raise ValueError("Expected ascending global grid with regular longitude")
    weight = area_weights(lat, lon)
    if not np.isfinite(weight).all() or not np.any(weight > 0) or not np.all(weight[abs(lat) == 90] == 0):
        raise ValueError("Invalid cosine latitude weights")
    physical = {key: np.stack([sample[key] for sample in samples]).astype(float)
                for key in ("reference", "initial_state", "forecast")}
    masks = np.stack([sample["valid_mask"] for sample in samples])
    for i, sample in enumerate(samples):
        observed = (physical["reference"][i] - physical["forecast"][i]).astype("f4")
        if not np.array_equal(observed[masks[i]], sample["residual"][masks[i]]):
            raise ValueError(f"Physical and saved residual differ at {dates[i]}")
    masks &= np.logical_and.reduce([np.isfinite(a) for a in physical.values()])
    targets = fields(physical)
    return dates, lat, lon, first["units"], weight, masks, physical, targets, provenance


def coarsen(field, mean, valid, weights, lat, lon, ny, nx):
    """Project the evaluation anomaly to area-weighted bin means and interpolate."""
    longitude = (lon + 180) % 360 - 180
    iy = np.clip(np.floor((lat + 90) * ny / 180).astype(int), 0, ny - 1)
    ix = np.clip(np.floor((longitude + 180) * nx / 360).astype(int), 0, nx - 1)
    index = iy[:, None] * nx + ix[None, :]
    cells = index[valid]
    mass = np.bincount(cells, weights=weights[valid], minlength=ny * nx)
    anomaly = (field - mean)[valid]
    total = np.bincount(cells, weights=weights[valid] * anomaly, minlength=ny * nx)
    if np.any(mass == 0):
        raise ValueError(f"At least one {ny} x {nx} bin has no observed positive area")
    centers_y = -90 + (np.arange(ny) + 0.5) * 180 / ny
    centers_x = -180 + (np.arange(nx) + 0.5) * 360 / nx
    coeff = (total / mass).reshape(ny, nx)
    periodic = np.column_stack([coeff[:, -1], coeff, coeff[:, 0]])
    x = np.r_[centers_x[-1] - 360, centers_x, centers_x[0] + 360]
    interpolate = RegularGridInterpolator((centers_y, x), periodic)
    coords = np.meshgrid(np.clip(lat, centers_y[0], centers_y[-1]), longitude, indexing="ij")
    energy = np.sum(weights[valid] * anomaly**2)
    between = ratio(np.sum(mass * coeff.ravel()**2), energy)
    return mean + interpolate(tuple(coords)), coeff.ravel(), between


def amplitude(truth, estimate, mask):
    a, b = abs(truth[mask]), abs(estimate[mask])
    peak = np.argmax(a)
    q = np.percentile(b, [99, 99.9]) - np.percentile(a, [99, 99.9])
    return dict(peak_ratio=ratio(b.max(), a.max()), true_peak_site_ratio=ratio(b[peak], a[peak]),
                abs_p99_bias=q[0], abs_p999_bias=q[1])


def hot_scores(truth, estimate, valid, weights, masks_by_fraction):
    """Score accuracy on true hotspots and localization against separately ranked hotspots."""
    for fraction, hot in masks_by_fraction.items():
        predicted = top(estimate, valid, fraction)
        outside = valid & ~hot
        delta2 = (truth - estimate) ** 2
        hot_error = moments(truth, estimate, hot, weights)
        outside_error = moments(truth, estimate, outside, weights)
        area = weights[hot].sum()
        overlap = weights[hot & predicted].sum()
        good_sign = hot & (np.sign(truth) == np.sign(estimate))
        yield dict(
            fraction=fraction, hotspot_grid_cells=int(hot.sum()), hotspot_weight=area,
            hotspot_sse=np.sum(weights[hot] * delta2[hot]), hotspot_rmse=hot_error["rmse"],
            hotspot_mae=hot_error["mae"], outside_sse=np.sum(weights[outside] * delta2[outside]),
            outside_rmse=outside_error["rmse"], outside_mae=outside_error["mae"],
            hotspot_iou=ratio(overlap, weights[hot | predicted].sum()),
            hotspot_recall=ratio(overlap, area),
            hotspot_sign_accuracy=ratio(weights[good_sign].sum(), area),
        )


def score(meta, truth, estimate, mean, reference, forecast, anchor, valid, weight, fractions):
    stats = moments(truth, estimate, valid, weight)
    mean_rmse = moments(truth, mean, valid, weight)["rmse"]
    relative = ratio(stats["rmse"], mean_rmse)
    state_rmse = moments(reference, anchor + estimate, valid, weight)["rmse"]
    raw_rmse = moments(reference, forecast, valid, weight)["rmse"]
    implied = anchor + estimate - forecast
    residual = reference - forecast
    overall = dict(**meta, **stats, **amplitude(residual, implied, valid), rrmse=relative,
                   relative_sse_gain=1 - relative**2, train_mean_rmse=mean_rmse,
                   state_rmse=state_rmse, raw_backbone_rmse=raw_rmse,
                   state_rmse_gain=1 - ratio(state_rmse, raw_rmse),
                   **{"target_" + k: v for k, v in amplitude(truth, estimate, valid).items()})
    rows = []
    for domain, observed, reconstructed in (("target", truth, estimate), ("shared_backbone", residual, implied)):
        hotspots = {p: top(observed, valid, p) for p in fractions}
        rows.extend(dict(**meta, domain=domain, **row) for row in
                    hot_scores(observed, reconstructed, valid, weight, hotspots))
    return overall, rows


def validate_config(config):
    fixed = dict(variable="AOD", lead_hours=12, path="12", first_init="2024-09-02T22:30:00Z",
                 days=8, initial_training_days=4, evaluation_ranks=[0, 1, 2])
    if any(config[k] != v for k, v in fixed.items()):
        raise ValueError("This entry point is fixed to the P2-lite S1 protocol")
    if any(len(grid) != 2 or any(type(n) is not int or n < 2 for n in grid)
           for grid in config["coarse_grids"]):
        raise ValueError("Coarse grids require two integer bin counts of at least two")
    if config["tail_fractions"] != [0.001, 0.01, 0.05] or config["gram_chunk"] < 1:
        raise ValueError("Invalid tail fractions or Gram chunk")


def experiment(archive, out, config):
    validate_config(config)
    if out == archive or archive in out.parents:
        raise ValueError("Choose a new output directory outside the S1 archive")
    out.mkdir(parents=True, exist_ok=False)
    models_dir = out / "models"
    maps_dir = out / "reconstructions"
    models_dir.mkdir()
    maps_dir.mkdir()
    dates, lat, lon, unit, w, masks, physical, targets, sources = load_samples(archive, config)
    write_json(out / "metadata.json", dict(
        protocol="P2-lite S1", s1_archive=str(archive), **environment(ROOT), dates=dates, units=unit,
        sources=sources, split_manifest_sha256=digest(archive / "p1b_split_manifest.csv"),
        implementation_sha256={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
        inference="existing archives only", interpretation="One historical block; projection is Oracle",
    ))
    (out / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    np.savez_compressed(out / "inputs.npz", latitude=lat, longitude=lon, weights=w, valid_mask=masks,
                        init_time=np.array(dates), **{k: v.astype("f4") for k, v in physical.items()})
    count, first = len(dates), config["initial_training_days"]
    descriptive = ("descriptive", count, range(count))
    runs = [descriptive, ("fixed", first, range(first, count))]
    runs += [("expanding", i, [i]) for i in range(first, count)]
    stats, tails, spectrum, latent, splits, costs = [], [], [], [], [], []
    maps = {i: {} for i in range(first, count)}
    for split, end, evaluations in runs:
        model_id = f"{split}_{end:02d}"
        training = list(range(end))
        if split != "descriptive" and max(training) >= min(evaluations):
            raise ValueError("A temporal evaluation date was included in training")
        support = masks[training].all(axis=0)
        models = {k: EOF.fit(targets[k][training], w, masks[training], config["gram_chunk"]) for k in TARGETS}
        common_rank = min(len(model.singular) for model in models.values())
        ranks = list(range(common_rank + 1)) if split == "descriptive" else config["evaluation_ranks"]
        if max(ranks) > common_rank:
            raise ValueError(f"{model_id}: requested rank {max(ranks)} exceeds common numerical rank {common_rank}")
        for target, model in models.items():
            model.save(models_dir / f"{model_id}_{target}.npz", lat, lon)
            s2 = model.singular ** 2
            for k, energy in enumerate(s2, 1):
                spectrum.append(dict(model_id=model_id, split=split, n_train=end, target=target,
                                     mode=k, eigenvalue=energy/(end-1),
                                     variance_fraction=ratio(energy, model.energy),
                                     cumulative_fraction=ratio(s2[:k].sum(), model.energy),
                                     numerical_rank=len(s2), orthogonality_error=model.diagnostics[0]))
        for i in evaluations:
            # Put fixed and expanding scores on the same evaluation footprint.
            evaluation_support = support if split == "descriptive" else masks[:i].all(axis=0)
            valid = evaluation_support & masks[i] & (w > 0)
            if not valid.any():
                raise ValueError(f"No common positive-area cells for {dates[i]}")
            splits.append(dict(model_id=model_id, split=split, init_time=dates[i], n_train=end,
                               training_dates=json.dumps(dates[:end]), valid_cells=int(valid.sum())))
            ref, init, forecast = (physical[key][i] for key in ("reference", "initial_state", "forecast"))
            anchors = dict(direct=0.0, persistence=init, residual=forecast)
            for target, model in models.items():
                truth = targets[target][i]
                previous = None

                def record(method, coeff, estimate, rank, uses_truth, modal_bytes, between_bin_energy=np.nan):
                    meta = dict(model_id=model_id, split=split, init_time=dates[i], target=target, method=method,
                                rank=rank, n_train=end, coefficients=len(coeff), uses_evaluation_target=uses_truth,
                                interpretation=ORACLE if uses_truth else "training_mean_baseline")
                    overall, detail = score(meta, truth, estimate, model.mean, ref, forecast, anchors[target],
                                            valid, w, config["tail_fractions"])
                    stats.append(dict(**overall, between_bin_energy_fraction=between_bin_energy))
                    tails.extend(detail)
                    latent.append(dict(**meta, values=json.dumps(coeff.tolist())))
                    costs.append(dict(**meta, coefficient_bytes=coeff.nbytes,
                                      mean_bytes=model.mean.nbytes, modal_bytes=modal_bytes,
                                      persistent_field_bytes=model.mean.nbytes + modal_bytes))
                    if split != "descriptive":
                        key = f"{split}__{target}__{method}"
                        maps[i][key] = np.where(valid, estimate, np.nan).astype("f4")
                    return overall["rmse"]

                for k in ranks:
                    coeff = model.encode(truth, k, valid)
                    rmse = record(f"eof_r{k}", coeff, model.decode(coeff), k, bool(k),
                                  k * model.basis.shape[1] * model.basis.itemsize)
                    if not np.isfinite(rmse) or (previous is not None and rmse > previous + 1e-10 + 1e-8 * previous):
                        raise ArithmeticError(f"Non-monotone EOF error: {model_id}/{dates[i]}/{target}/r{k}")
                    previous = rmse
                if split == "expanding":
                    for ny, nx in config["coarse_grids"]:
                        estimate, coeff, between = coarsen(truth, model.mean, valid, w, lat, lon, ny, nx)
                        record(f"coarse_{ny}x{nx}", coeff, estimate, None, True, 0, between)
    for i, bundle in maps.items():
        np.savez_compressed(maps_dir / f"{dates[i][:10]}.npz", **bundle)
    for name, rows in (("metrics", stats), ("tail_metrics", tails), ("spectrum", spectrum),
                       ("latent_coefficients", latent), ("splits", splits), ("representation_cost", costs)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    write_json(out / "experiment_complete.json", dict(state="complete", samples=count, temporal_evaluations=count-first,
                                                      metric_rows=len(stats), tail_rows=len(tails)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="all", choices=("all", "run", "plot", "summary"))
    parser.add_argument("--s1", type=Path, default=DEFAULT_S1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.phase in ("all", "run"):
        experiment(args.s1.resolve(), out, yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if not (out / "experiment_complete.json").is_file():
        parser.error(f"Results are incomplete: {out}")
    if args.phase in ("all", "plot"):
        from plot import plot
        plot(out)
    if args.phase in ("all", "summary"):
        from summarize import summarize
        summarize(out)
    print(out)


if __name__ == "__main__":
    main()
