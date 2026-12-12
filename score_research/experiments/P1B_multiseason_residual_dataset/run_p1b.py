"""P1-B staged inspection, inference, shard construction and seasonal reporting."""
import argparse
from html import escape
import logging
from pathlib import Path
import sys

import yaml

from catalog import ROOT, p1a, plan
import numpy as np
import pandas as pd
import xarray as xr
from data_io import utc
from diagnostics import weights
from run_experiment import atomic_text, environment, read_json, write_json
from storage import inspect
from utils.datasets import PRODUCTS

NAME = "P1B_multiseason_residual_dataset"
CANDIDATES = ROOT / "results/P1A_multi_init_residual_characterization/scientific_audit/p1b_candidate_dates.csv"
COMPARISONS = [[12], [6, 6], [3, 3, 3, 3], [9, 3], [3, 9]]


def config_for(args):
    cfg = yaml.safe_load((p1a.HERE / "config.yaml").read_text(encoding="utf-8"))
    cfg["experiment"] = {"name": NAME}
    cfg["data"].update(input_dir=str(args.geos_dir), reference_dir=str(args.reference_dir))
    cfg["forecast"].update(model_dir=str(args.model_dir), device=args.device, comparison_paths=[])
    return cfg


def inspect_all(root, run, cfg, dates, *, include_extra=True):
    result = inspect(root, run, cfg, list(map(utc, dates.init_time)), include_extra=include_extra)
    manifest = pd.read_csv(run / "data_manifest.csv", keep_default_na=False)
    metadata = dates.set_index("init_time")
    products = {p.name: p for p in PRODUCTS}
    rows = []
    for item in manifest.to_dict("records"):
        stamp = item["init_time"]
        if stamp not in metadata.index or not item["required"]:
            continue
        info = metadata.loc[stamp]
        product = products[item["product"]]
        date = pd.Timestamp(info.reference_date) if product.merra_host else utc(stamp)
        expected = info["M2T1NXAER_expected" if product.merra_host else product.name]
        rows.append(dict(init_time=stamp, weather_block=info.weather_block, season=info.season,
                         split=info.split, product=product.name, expected_filename=expected,
                         actual_filename=Path(item["file_path"]).name, file_path=item["file_path"],
                         file_size=item["file_size"], availability="present" if item["file_path"] else "missing",
                         validation_status=item["status"], missing_variables=item["missing_variables"],
                         decoded_time=item["decoded_time"], url=product.url(date),
                         validation_message=item["validation_message"]))
    atomic_text(run / "p1b_data_manifest.csv", pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
    table = pd.DataFrame(rows).drop_duplicates(["init_time", "product"])
    available = {x["init_time"] for x in result["initializations"] if x["status"] == "passed"}
    complete = dates[dates.init_time.isin(available)]
    block_sizes = complete.groupby("weather_block").size()
    result.update(candidate_files_expected=len(table), candidate_files_missing=int(table.availability.eq("missing").sum()),
                  candidate_files_present=sum(r["availability"] == "present" for r in rows),
                  runnable_dates=len(complete), runnable_blocks=block_sizes[block_sizes == 8].index.tolist(),
                  archive_status="Availability checked locally; remote URLs are expected archive locations.",
                  replacement_rule="Replace an entire unavailable block only after fixing an independently audited same-season block and versioning the split manifest.")
    write_json(run / "p1b_data_validation.json", result)
    atomic_text(run / "p1b_data_validation.md", f"""# P1-B 本地数据检查

- 候选起报 {len(dates)} 个，预计产品文件 {len(table)} 个。
- 本地候选文件 {result['candidate_files_present']} 个，缺失 {result['candidate_files_missing']} 个。
- 通过数据验收的起报 {len(complete)} 个，完整八日块 {len(result['runnable_blocks'])} 个。
- 本地同产品目录全部文件数 {result['files_by_product']}。

候选下载地址、实际路径或缺失状态见 p1b_data_manifest.csv。远端逐文件可用性待服务器核对。保留原候选清单。确认整块缺档后，按同季节、同集合、相同八日结构和现有时间缓冲筛选预先排序的完整候补块，更新清单版本后重新审计。
""")
    return available


def conditional_rows(folder, norm):
    with (xr.open_dataset(folder / "residuals.nc", decode_timedelta=False) as ds,
          xr.open_dataset(folder / "data/forecasts.nc", decode_timedelta=False) as f):
        area = weights(ds.latitude.values, ds.longitude.values)
        for i in np.flatnonzero(ds.primary.values):
            r = ds.isel(record=i)
            model = ds.model_variable.values.tolist()
            values = f.forecast.isel(record=i).sel(variable=model).values
            for j, var in enumerate(ds.variable.values):
                # P1-B uses frozen normalization scales for comparable diagnostic bins.
                center, scale = norm.loc[model[j], ["mean", "std"]]
                z = (values[j] - center) / scale
                edges = [-np.inf, -1, 0, 1, 2, 4, np.inf]
                err = r.residual.isel(variable=j).values.astype(float)
                mask = r.valid_mask.isel(variable=j).values.astype(bool)
                for k, (lo, hi) in enumerate(zip(edges, edges[1:])):
                    m = mask & (z >= lo) & (z < hi)
                    w = area[m]
                    yield dict(variable=var, lead_hours=int(r.lead_time.item()), bin=k, lower_z=lo, upper_z=hi,
                               count=m.sum(), weight_sum=w.sum(), error_sum=np.sum(w * err[m]),
                               error_square_sum=np.sum(w * err[m] ** 2))


def aggregate(run, selected, root):
    tables = run / "statistics"
    tables.mkdir(exist_ok=True)
    norm = pd.read_csv(root / "merra_norm.csv", index_col="index")
    merged = {}
    condition = []
    for row in selected.itertuples():
        folder = p1a.init_folder(run, utc(row.init_time))
        state = read_json(folder / "status.json")
        if not p1a.completed(state, folder, "analyze"):
            continue
        tags = dict(season=row.season, split=row.split, weather_block=row.weather_block)
        for name in ("residual_statistics", "persistence_skill", "tail_statistics", "spatial_correlation",
                     "cross_variable_correlation", "negative_statistics", "path_discrepancy", "path_statistics"):
            path = folder / "statistics" / (name + ".csv")
            if name not in state["analyze"]["tables"] or not path.exists():
                continue
            frame = pd.read_csv(path, dtype={"path": str, "a": str, "b": str})
            if name == "tail_statistics":
                frame = frame.query("field == 'residual' and fraction in [0.01,0.05]")
            if name == "spatial_correlation":
                frame = frame.query("field == 'residual'")
            merged.setdefault(name, []).append(frame.assign(**tags))
        condition.extend(dict(init_time=row.init_time, **tags, **x) for x in conditional_rows(folder, norm))
    if not merged:
        raise ValueError("No completed analyses in this batch")
    specs = {
        "residual_statistics": (["variable", "lead_hours", "path"], ["bias", "mae", "rmse"]),
        "persistence_skill": (["variable", "lead_hours", "path"], ["skill", "persistence_rmse"]),
        "tail_statistics": (["variable", "lead_hours", "path", "fraction"], ["contribution"]),
        "spatial_correlation": (["variable", "lead_hours", "direction", "lag", "band"], ["correlation"]),
        "cross_variable_correlation": (["lead_hours", "a", "b"], ["correlation"]),
        "negative_statistics": (["variable", "lead_hours", "path", "field"], ["area_negative_ratio", "magnitude_max"]),
        "path_discrepancy": (["variable", "a", "b"], ["discrepancy", "relative_discrepancy"]),
        "path_statistics": (["variable", "path"], ["bias", "mae", "rmse"]),
    }
    for name, frames in merged.items():
        data = pd.concat(frames, ignore_index=True)
        data.to_csv(tables / f"{name}.csv", index=False)
        groups, cols = specs[name]
        result = data.groupby(["season", "split", *groups])[cols].agg(["count", "mean", "median", "min", "max"])
        result.columns = ["_".join(x) for x in result.columns]
        result.reset_index().to_csv(tables / f"seasonal_{name}.csv", index=False)
    daily = pd.DataFrame(condition)
    daily.to_csv(tables / "conditional_moments.csv", index=False)
    sums = daily.groupby(["season", "split", "variable", "lead_hours", "bin", "lower_z", "upper_z"])[
        ["count", "weight_sum", "error_sum", "error_square_sum"]].sum().reset_index()
    den = sums.weight_sum.replace(0, np.nan)
    sums["mean"] = sums.error_sum / den
    sums["std"] = np.sqrt(np.maximum(0, sums.error_square_sum / den - sums["mean"] ** 2))
    sums.to_csv(tables / "seasonal_conditions.csv", index=False)
    return sorted({x for frame in merged["residual_statistics"] for x in frame.init_time})


def report(run):
    receipt = read_json(run / "aggregate.json")
    validation = read_json(run / "p1b_data_validation.json")
    if not receipt:
        raise ValueError("Run aggregate before report")
    files = sorted((run / "statistics").glob("*.csv"))
    links = "".join(f'<li><a href="statistics/{escape(f.name)}">{escape(f.name)}</a></li>' for f in files)
    table = pd.read_csv(run / "statistics/seasonal_persistence_skill.csv").query(
        "variable in ['AOD','DUAOD','DUSMC'] and lead_hours==12 and path=='12'").to_html(index=False)
    atomic_text(run / "report.html", f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>P1-B 多季节残差</title><h1>P1-B 多季节残差</h1>
<p>完成统计 {len(receipt['dates'])} 个起报，本地验收 {validation.get('runnable_dates',0)} 个。</p>
<p>四季按固定过程块划分。条件分箱以冻结的归一化均值和尺度界定，过程标签来自日期清单。</p>
<h2>12 h 持续性技巧</h2>{table}<h2>统计表</h2><ul>{links}</ul>
<p><a href="p1b_split_manifest.csv">日期划分</a> · <a href="p1b_data_manifest.csv">文件清单</a> · <a href="status.json">运行状态</a></p></html>""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inspect", "forecast", "build", "analyze", "aggregate", "report", "all"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--geos-dir", type=Path, default=Path("temp_asm"))
    parser.add_argument("--reference-dir", type=Path, default=Path("temp_asm"))
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, choices=(48, 96, 192), default=192)
    parser.add_argument("--init", action="append")
    parser.add_argument("--inspect-selected", action="store_true",
                        help="Inspect only dates selected by --init; replaces the validation receipt")
    parser.add_argument("--hash-sources", action="store_true")
    parser.add_argument("--refresh-forecast", action="store_true")
    parser.add_argument("--include-test-diagnostics", action="store_true",
                        help="Include test diagnostics after freezing and releasing P2")
    args = parser.parse_args()
    if args.inspect_selected and (not args.init or args.phase not in ("inspect", "all")):
        parser.error("--inspect-selected requires --init and inspect or all")
    args.resume, args.p0_cache = True, None
    run, root = args.run.resolve(), args.root.resolve()
    phases = ("inspect", "forecast", "build", "analyze", "aggregate", "report") if args.phase == "all" else (args.phase,)
    if "forecast" in phases and not sys.platform.startswith("linux"):
        parser.error("Formal forecasting requires Linux")
    cfg = config_for(args)
    dates, audit = plan(args.candidates)
    selected = dates.query("batch <= @args.batch")
    if args.init:
        requested = {p1a.iso(utc(t)) for t in args.init}
        selected = selected[selected.init_time.isin(requested)]
        if set(selected.init_time) != requested:
            parser.error("Selected init is outside the batch")
    run.mkdir(parents=True, exist_ok=True)
    with p1a.lock_run(run):
        logging.basicConfig(level=logging.INFO, handlers=[
            logging.StreamHandler(), logging.FileHandler(run / "run.log", encoding="utf-8")])
        snapshot = run / "config_snapshot.yaml"
        split = run / "p1b_split_manifest.csv"
        content = dates.to_csv(index=False, lineterminator="\n")
        if snapshot.exists() and yaml.safe_load(snapshot.read_text(encoding="utf-8")) != cfg:
            parser.error("Experiment configuration changed")
        if split.exists() and pd.read_csv(split).to_csv(index=False, lineterminator="\n") != content:
            parser.error("Candidate split changed")
        atomic_text(snapshot, yaml.safe_dump(cfg, sort_keys=False))
        atomic_text(split, content)
        write_json(run / "p1b_split_audit.json", audit)
        env = environment(root)
        write_json(run / "metadata.json", env)
        failed = False
        hash_cache = read_json(run / "file_hashes.json")
        check = read_json(run / "p1b_data_validation.json")
        available = {x["init_time"] for x in check.get("initializations", []) if x["status"] == "passed"}
        for phase in phases:
            if phase == "inspect":
                available = inspect_all(root, run, cfg, selected if args.inspect_selected else dates,
                                        include_extra=not args.inspect_selected)
                continue
            if phase == "forecast":
                if not available:
                    raise ValueError("No candidate passed inspection")
                import torch

                device = torch.device(args.device)
                if device.type != "cuda":
                    parser.error("Forecast device must be CUDA")
                gpu = torch.cuda.get_device_properties(device)
                env["execution"] = dict(device=str(device), cuda_runtime=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), gpu=gpu.name, capability=[gpu.major, gpu.minor])
            if phase in {"forecast", "build", "analyze"}:
                cohort = selected if phase != "analyze" or args.include_test_diagnostics else selected.query("split != 'test'")
                for row in cohort.itertuples():
                    if phase == "forecast" and row.init_time not in available:
                        logging.warning("Missing or invalid candidate input %s", row.init_time)
                        failed = True
                        continue
                    forecast = dict(cfg["forecast"], comparison_paths=COMPARISONS if row.path_subset else [])
                    date_cfg = dict(cfg, forecast=forecast)
                    failed |= not p1a.stage(root, run, utc(row.init_time), date_cfg, phase, args, env,
                                            dict.fromkeys(available, "passed"), hash_cache)
                write_json(run / "status.json", {t: read_json(p1a.init_folder(run, utc(t)) / "status.json")
                                                  for t in dates.init_time})
                if phase == "forecast" and args.hash_sources:
                    write_json(run / "file_hashes.json", hash_cache)
            elif phase == "aggregate":
                (run / "aggregate.json").unlink(missing_ok=True)
                cohort = selected if args.include_test_diagnostics else selected.query("split != 'test'")
                included = aggregate(run, cohort, root)
                write_json(run / "aggregate.json", {"batch": args.batch, "dates": included})
            else:
                report(run)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
