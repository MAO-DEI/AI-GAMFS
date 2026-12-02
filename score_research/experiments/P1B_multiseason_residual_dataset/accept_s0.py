"""Single-initialization acceptance for the original P1-B catalog, S0 only."""
import argparse
import csv
import logging
import os
from pathlib import Path
import subprocess
import sys

from run_p1b import COMPARISONS, ROOT, config_for, p1a, plan
from data_io import Inputs, plans, utc
from run_experiment import atomic_text, digest, environment, read_json, write_json
from storage import inspect, single_config
from catalog import Dataset
import numpy as np
import xarray as xr


STAMP = "2024-09-02T22:30:00Z"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(paths):
    rows = []
    for path in sorted(set(paths)):
        status = path.stat()
        rows.append(dict(path=str(path), bytes=status.st_size,
                         allocated_bytes=status.st_blocks * 512 if hasattr(status, "st_blocks") else None))
    return dict(files=rows, bytes=sum(row["bytes"] for row in rows),
                allocated_bytes=sum(row["allocated_bytes"] for row in rows)
                if all(row["allocated_bytes"] is not None for row in rows) else None)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check_download(args, report):
    existing = args.download_manifest
    status_path = existing / "p1b_download_status.csv"
    original_files = existing / "p1b_file_manifest.csv"
    previous = {row["sample_id"]: row["status"] for row in read_rows(status_path)} if status_path.is_file() else {}
    report["recorded_s0_status"] = previous.get("20240902_2230", "unavailable")
    recorded_hashes = {row["file_id"]: row["sha256"] for row in read_rows(original_files)} if original_files.is_file() else {}
    receipt = args.run / "download_verification"
    result = subprocess.run([
        sys.executable, "-B", str(ROOT / "p1b_original.py"), "--stage", "S0",
        "--verify-only", "--workers", "1", "--candidates", str(args.candidates),
        "--data-dir", str(args.geos_dir), "--manifest-dir", str(receipt),
        "--log-dir", str(receipt)], cwd=ROOT)
    files = read_rows(receipt / "current_stage_files.csv")
    samples = read_rows(receipt / "current_stage_samples.csv")
    report["download_files"] = files
    report["checks"]["download_integrity"] = "FAIL"
    require(result.returncode == 0 and len(files) == 4 and len(samples) == 1
            and samples[0]["init_time_utc"] == STAMP and samples[0]["data_status"] == "READY",
            "S0 offline verification did not produce four verified files and one READY sample")
    for row in files:
        old = recorded_hashes.get(row["file_id"])
        require(not old or old == row["sha256"], f"Downloaded SHA-256 disagrees for {row['file_id']}")
    report["checks"]["download_integrity"] = "PASS"
    report["raw_storage"] = inventory(Path(row["local_path"]) for row in files)


def check_arrays(cfg, folder, report):
    report["checks"]["forecast_arrays"] = "FAIL"
    source = Inputs(ROOT, cfg, include_initial=False)
    stamp, = source.initial_times
    forecast_path = folder / "data/forecasts.nc"
    residual_path = folder / "residuals.nc"
    records = {"+".join(map(str, path)): flags for path, flags in plans(cfg).items()}
    with (xr.open_dataset(forecast_path, decode_timedelta=False) as forecast,
          xr.open_dataset(residual_path, decode_timedelta=False) as residual):
        expected_shape = (len(records), 54, 361, 576)
        require(forecast.forecast.shape == expected_shape
                and forecast.initial_state.shape == (1, 54, 361, 576)
                and list(forecast.variable.values) == source.names
                and list(forecast.unit.values) == [source.model_units[n] for n in source.names],
                "Unexpected full-state forecast channels, dimensions or units")
        require(forecast.forecast.dtype == np.float32 and forecast.initial_state.dtype == np.float32
                and np.isfinite(forecast.initial_state.values).all(), "Invalid initial-state dtype or values")
        require(forecast.init_time.values[0] == stamp.to_datetime64()
                and set(forecast.path.values) == set(records), "Unexpected init time or path labels")
        for label, primary, comparison in zip(forecast.path.values, forecast.primary.values, forecast.comparison.values):
            require(records[label] == (bool(primary), bool(comparison)), f"Unexpected path flags for {label}")
        report["forecast_shape"] = expected_shape
        report["paths"] = list(records)
        report["primary_lead_hours"] = forecast.lead_time.values[forecast.primary.values.astype(bool)].tolist()
        report["checks"]["reference_alignment_and_residuals"] = "FAIL"
        for field in ("path", "lead_time", "valid_time", "primary", "comparison", "latitude", "longitude"):
            require(np.array_equal(forecast[field], residual[field]), f"Forecast/residual coordinate differs: {field}")
        require(residual.residual.shape == (len(records), 12, 361, 576)
                and residual.reference.shape == (8, 12, 361, 576)
                and residual.residual.dtype == np.float32
                and list(residual.variable.values) == list(source.mapping)
                and list(residual.model_variable.values) == source.channels
                and list(residual.reference_variable.values) == [v["reference"] for v in source.mapping.values()]
                and list(residual.unit.values) == source.units
                and residual.attrs.get("residual_sign") == "reference - forecast",
                "Unexpected residual variables, units, shape or sign")
        lookup = residual.reference_index_for_record.values
        require(np.array_equal(residual.reference_time.values[lookup], forecast.valid_time.values),
                "Reference index does not match forecast valid times")
        reference = next(row for row in report["download_files"] if row["dataset"] == "merra")
        require(all(Path(path).resolve() == Path(reference["local_path"]).resolve()
                    for path in residual.reference_file.values), "Reference provenance differs from verified input")
        counts = []
        for i, label in enumerate(forecast.path.values):
            prediction = forecast.forecast.isel(record=i)
            require(np.isfinite(prediction.values).all(), f"Nonfinite full forecast on {label}")
            raw_mask = residual.valid_mask.isel(record=i).values
            values = residual.residual.isel(record=i).values
            mask = raw_mask.astype(bool)
            require(np.isin(raw_mask, (0, 1)).all() and np.isfinite(values[mask]).all()
                    and np.isnan(values[~mask]).all(), f"Invalid missing-value mask on {label}")
            f = prediction.sel(variable=source.channels).values.astype(float)
            r = residual.reference.isel(reference_index=int(lookup[i])).values.astype(float)
            bound = 8 * np.finfo(np.float32).eps * np.maximum(abs(f), abs(r))
            require(np.all(abs((values - (r - f))[mask]) <= bound[mask]), f"Residual identity failed on {label}")
            valid = mask.sum(axis=(1, 2))
            require((valid > 0).all(), f"Empty valid field on {label}")
            counts.append(dict(path=str(label), valid_cells=valid.tolist(),
                               missing_cells=(mask.shape[1]*mask.shape[2]-valid).tolist(),
                               forecast_min=f.min(axis=(1, 2)).tolist(),
                               forecast_max=f.max(axis=(1, 2)).tolist(),
                               residual_min=np.nanmin(values, axis=(1, 2)).tolist(),
                               residual_max=np.nanmax(values, axis=(1, 2)).tolist()))
        report["checks"]["forecast_arrays"] = "PASS"
        report["checks"]["reference_alignment_and_residuals"] = "PASS"
        report["residual_variables"] = list(residual.variable.values)
        report["units"] = list(residual.unit.values)
        report["residual_shape"] = residual.residual.shape
        report["reference_shape"] = residual.reference.shape
        report["cells_by_path"] = counts
        report["max_reconstruction_error"] = residual.max_reconstruction_error.values.tolist()
        report["max_path_identity_error"] = residual.max_path_identity_error.values.tolist()


def check_artifacts(args, cfg, folder, report):
    check_arrays(cfg, folder, report)
    report["checks"]["provenance"] = "FAIL"
    forecast_meta = read_json(folder / "metadata.json")
    signed = {row["path"]: row["sha256"] for row in forecast_meta["signature"]["files"]}
    for row in report["download_files"]:
        if row["dataset"] == "geos":
            require(signed.get(str(Path(row["local_path"]).resolve())) == row["sha256"],
                    f"Forecast input provenance differs for {row['file_id']}")
        else:
            require(digest(Path(row["local_path"])) == row["sha256"],
                    f"Reference content changed after verify-only: {row['file_id']}")
    report["model_weights"] = [{"path": path, "sha256": signed[str(Path(path).resolve())]}
                               for path in forecast_meta["model_weights"]]
    require(len(report["model_weights"]) == 4, "Expected four frozen model weights")
    calls = read_json(folder / "model_calls.json")
    forwarded = [item for item in calls if item["mode"] == "forward"]
    require({item["model_hours"] for item in forwarded} == {3, 6, 9, 12},
            "Fresh GPU run did not call each of the four frozen models")
    report["model_forward_calls"] = len(forwarded)
    report["checks"]["provenance"] = "PASS"

    check_reader(args.run, STAMP, report)


def check_reader(run, stamp, report):
    report["checks"]["p1b_p2_reader"] = "FAIL"
    dataset = Dataset(run)
    require(dataset.available(stamp), "P1-B Dataset rejected the completed forecast/residual shard")
    sample = dataset.sample(stamp, "AOD", 12)
    condition = dataset.forecast_condition(stamp, 12)
    require(sample["residual"].shape == (361, 576) and condition.shape == (54, 361, 576),
            "P2 reader smoke test received unexpected array shapes")
    report["checks"]["p1b_p2_reader"] = "PASS"


def run(args, report):
    report["checks"]["original_catalog"] = "FAIL"
    dates, _ = plan(args.candidates)
    selected = dates[dates.init_time.eq(STAMP)]
    require(len(selected) == 1, "S0 initialization missing from original P1-B catalog")
    row = selected.iloc[0]
    require(row["split"] == "train" and row["season"] == "SON" and row["block_start"] == "2024-09-02"
            and row["path_subset"], "S0 membership differs from original P1-B path subset")
    (args.run / "p1b_split_manifest.csv").write_text(dates.to_csv(index=False), encoding="utf-8")
    report["checks"]["original_catalog"] = "PASS"
    check_download(args, report)
    cfg = config_for(args)
    cfg["forecast"]["comparison_paths"] = COMPARISONS
    stamp = utc(STAMP)
    folder = p1a.init_folder(args.run, stamp)
    report["checks"]["original_preprocessing"] = "FAIL"
    validation = inspect(ROOT, args.run, cfg, [stamp])["initializations"][0]
    report["inspection"] = validation
    require(validation["status"] == "passed" and validation["shape"] == [54, 361, 576]
            and validation["nonfinite_initial"] == 0, "Original preprocessing failed S0 54-channel inspection")
    report["checks"]["original_preprocessing"] = "PASS"
    env = environment(ROOT)
    report["environment"] = env
    require(sys.platform.startswith("linux"), "S0 frozen-model inference requires the Linux GPU server")
    import torch

    device = torch.device(args.device)
    report["cuda_probe"] = dict(torch_version=torch.__version__, compiled_cuda=torch.version.cuda,
                                cuda_available=torch.cuda.is_available(), device_count=torch.cuda.device_count(),
                                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                requested_device=str(device))
    require(device.type == "cuda", "S0 frozen-model inference requires --device cuda:N")
    require(torch.version.cuda is not None, "Installed PyTorch build has no CUDA support")
    require(report["cuda_probe"]["cuda_available"],
            "PyTorch was built with CUDA but cannot access a CUDA device in this container")
    gpu = torch.cuda.get_device_properties(device)
    env["execution"] = dict(device=str(device), gpu=gpu.name, capability=[gpu.major, gpu.minor],
                            cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    report["checks"]["forecast"] = "FAIL"
    torch.cuda.reset_peak_memory_stats(device)
    try:
        ok = p1a.stage(ROOT, args.run, stamp, cfg, "forecast", args, env, {STAMP: "passed"}, {})
    finally:
        report["gpu_memory"] = dict(peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                    peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device))
    require(ok, read_json(folder / "status.json").get("forecast", {}).get("error", "Forecast failed"))
    report["checks"]["forecast"] = "PASS"
    report["checks"]["residual_build"] = "FAIL"
    require(p1a.stage(ROOT, args.run, stamp, cfg, "build", args, env, {}, {}),
            read_json(folder / "status.json").get("build", {}).get("error", "Residual construction failed"))
    report["checks"]["residual_build"] = "PASS"
    check_artifacts(args, single_config(cfg, stamp), folder, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="New isolated S0 acceptance directory")
    parser.add_argument("--candidates", type=Path, default=ROOT / "data/p1b_candidate_dates.csv")
    parser.add_argument("--data-dir", dest="geos_dir", type=Path, default=ROOT / "temp_asm")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    parser.add_argument("--download-manifest", type=Path,
                        default=ROOT / "results/P1B_multiseason_residual_dataset/staged_download")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.run, args.candidates, args.geos_dir = (p.resolve() for p in (args.run,args.candidates,args.geos_dir))
    args.reference_dir = args.geos_dir
    args.model_dir = args.model_dir.resolve()
    args.resume, args.refresh_forecast, args.hash_sources, args.p0_cache = False, False, True, None
    args.run.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, handlers=[
        logging.StreamHandler(), logging.FileHandler(args.run / "run.log", encoding="utf-8")])
    checks = {key: "PENDING" for key in (
        "original_catalog", "download_integrity", "original_preprocessing", "forecast", "residual_build",
        "forecast_arrays", "reference_alignment_and_residuals", "provenance", "p1b_p2_reader")}
    report = dict(initialization=STAMP, checks=checks, scope="S0 only", eligible_for_s1=False)
    try:
        run(args, report)
        report["eligible_for_s1"] = all(value == "PASS" for value in checks.values())
    except Exception as exc:
        report["error"] = str(exc)
        logging.exception("S0 acceptance stopped")
    finally:
        folder = p1a.init_folder(args.run, utc(STAMP))
        report["stage_status"] = read_json(folder / "status.json")
        report["derived_storage"] = inventory(path for path in folder.rglob("*") if path.is_file())
        write_json(args.run / "s0_acceptance.json", report)
        lines = ["# P1-B S0 单起报验收", "", f"- UTC 起报 `{STAMP}`",
                 f"- S1 启动条件：{'满足' if report['eligible_for_s1'] else '尚未证实'}",
                 f"- 原下载清单状态：{report.get('recorded_s0_status', '未读取')}"]
        lines.extend(f"- {name}：{status}" for name, status in checks.items())
        if "error" in report:
            lines.append(f"- 阻塞或失败原因：{report['error']}")
        for phase in ("forecast", "build"):
            seconds = report["stage_status"].get(phase, {}).get("seconds")
            if seconds is not None:
                lines.append(f"- {phase} 阶段耗时：{seconds:.3f} s")
        for key in ("raw_storage", "derived_storage", "cuda_probe", "gpu_memory"):
            if key in report:
                summary = {k:v for k,v in report[key].items() if k!="files"}
                lines.append(f"- {key}：`{summary}`")
        lines.extend(["", "逐项数据、单位、缺测计数和来源指纹见 [验收 JSON](s0_acceptance.json)。",
                      "本报告只验收 S0 链路。完整天气块及正式科学验收仍按原 P1-B/P2 协议执行。"])
        atomic_text(args.run / "s0_acceptance.md", "\n".join(lines)+"\n")
    return int(not report["eligible_for_s1"])


if __name__ == "__main__":
    raise SystemExit(main())
