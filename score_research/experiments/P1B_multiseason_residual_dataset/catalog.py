"""Freeze candidate date blocks and open P1-A-compatible shards."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.with_name("P1A_multi_init_residual_characterization"))]
import run_batch as p1a
import numpy as np
import pandas as pd
import xarray as xr
from data_io import iso, utc
from run_experiment import read_json
from storage import init_folder

LEADS = tuple(range(3, 25, 3))
SEASONS = ("SON", "DJF", "MAM", "JJA")
SPLITS = ("train", "validation", "test")


def plan(path):
    dates = pd.read_csv(path, dtype=str)
    dates["init_time"] = dates.init_time.map(lambda x: iso(utc(x)))
    dates["weather_block"] = dates["block_start"]
    dates["event_label"] = "unclassified"
    if dates.init_time.duplicated().any() or set(dates.split) != set(SPLITS):
        raise ValueError("Duplicate initialization or invalid split")
    if not set(dates.season).issubset(SEASONS):
        raise ValueError("Invalid season")
    if dates.init_time.between("2024-07-26", "2024-08-02").any():
        raise ValueError("Candidate dates overlap the explored P0/P1-A period")
    targets = {s: set() for s in SPLITS}
    blocks = []
    for block, rows in dates.groupby("weather_block", sort=True):
        times = sorted(map(utc, rows.init_time))
        if (len(times) != 8 or len(rows.split.unique()) != 1 or len(rows.season.unique()) != 1
                or times != list(pd.date_range(times[0], periods=8, freq="D"))
                or times[0].date().isoformat() != block):
            raise ValueError(f"Invalid eight-day weather block: {block}")
        blocks.append((times[0], times[-1]))
        for row in rows.itertuples():
            t = utc(row.init_time)
            valid = [t + pd.Timedelta(hours=h) for h in LEADS]
            if (t.strftime("%H:%M") != "22:30" or utc(row.first_target) != valid[0]
                    or utc(row.last_target) != valid[-1] or row.reference_date != str(valid[0].date())):
                raise ValueError(f"Candidate target metadata mismatch: {t}")
            targets[row.split].update(valid)
    if len(set.union(*targets.values())) != len(dates) * len(LEADS):
        raise ValueError("Forecast valid times overlap")
    margins = [(right[0] - left[1]).total_seconds() / 3600 - 25
               for left, right in zip(blocks, blocks[1:])]
    if margins and min(margins) < 7 * 24 - 1:
        raise ValueError("Weather block target-window buffer is smaller than seven days")
    dates["batch"] = 192
    dates["path_subset"] = False
    for i, season in enumerate(SEASONS):
        train = dates[dates.split.eq("train") & dates.season.eq(season)]
        starts = sorted(train.weather_block.unique())
        if len(starts) != 4:
            raise ValueError(f"Expected four training blocks for {season}")
        dates.loc[dates.weather_block.eq(starts[0]), "batch"] = 48
        dates.loc[dates.weather_block.eq(starts[1]), "batch"] = 96
        dates.loc[dates.init_time.eq(train.init_time.min()), "path_subset"] = True
        dates.loc[dates.split.eq("validation") & dates.season.eq(season), "batch"] = 48 if i % 2 == 0 else 96
    audit = {"dates": len(dates), "blocks": len(blocks), "valid_times": len(set.union(*targets.values())),
             "minimum_window_buffer_hours": min(margins) if margins else None,
             "cohorts": dates.groupby(["split", "season"]).size().rename("dates").reset_index().to_dict("records"),
             "batches": {n: dates.query("batch <= @n").split.value_counts().to_dict() for n in (48, 96, 192)},
             "path_subset": dates.loc[dates.path_subset, "init_time"].tolist(),
             "event_coverage": "Calendar blocks; high-aerosol event labels have not been established."}
    return dates.sort_values("init_time"), audit


class Dataset:
    def __init__(self, run):
        self.run = Path(run)
        self.dates = pd.read_csv(self.run / "p1b_split_manifest.csv", dtype={"init_time": str})

    def select(self, split=None, times=None):
        dates = self.dates
        if split is not None:
            if split not in SPLITS:
                raise ValueError(f"Unknown split: {split}")
            dates = dates[dates.split.eq(split)]
        if times is not None:
            wanted = {iso(utc(t)) for t in times}
            dates = dates[dates.init_time.isin(wanted)]
            if set(dates.init_time) != wanted:
                raise ValueError("Requested dates do not belong to this split")
        return dates

    def folder(self, stamp):
        return init_folder(self.run, utc(stamp))

    def available(self, stamp):
        folder = self.folder(stamp)
        status = read_json(folder / "status.json")
        for phase in ("forecast", "build"):
            for artifact in status.get(phase, {}).get("artifacts", []):
                path = folder / "data/forecasts.nc" if artifact["path"].endswith("forecasts.nc") else folder / Path(artifact["path"]).name
                if not path.is_file() or path.stat().st_size != artifact["bytes"]:
                    return False
            if status.get(phase, {}).get("state") != "complete":
                return False
        return (folder / "residuals.nc").is_file() and (folder / "data/forecasts.nc").is_file()

    def sample(self, stamp, variable, lead, path="primary"):
        rows = self.select(times=[stamp])
        if not self.available(stamp):
            raise ValueError(f"Missing completed P1-B shard {stamp}")
        folder = self.folder(stamp)
        with (xr.open_dataset(folder / "residuals.nc", decode_timedelta=False) as r,
              xr.open_dataset(folder / "data/forecasts.nc", decode_timedelta=False) as f):
            if (pd.Timestamp(r.init_time.values) != utc(stamp)
                    or f.sizes["initialization"] != 1
                    or pd.Timestamp(f.init_time.values[0]) != utc(stamp)):
                raise ValueError(f"Shard initialization mismatch: {stamp}")
            paths = r.primary.values.astype(bool) if path == "primary" else r.path.values == path
            ix = np.flatnonzero(paths & (r.lead_time.values == lead))
            if len(ix) != 1:
                raise ValueError(f"Expected one {path} record for {stamp} at {lead} h")
            j = int(ix[0])
            record = r.isel(record=j).sel(variable=variable)
            if (str(f.path.values[j]) != str(record.path.item())
                    or f.valid_time.values[j] != record.valid_time.values
                    or pd.Timestamp(record.valid_time.values) != utc(stamp) + pd.Timedelta(hours=lead)):
                raise ValueError(f"Forecast/residual record mismatch: {stamp}")
            model = record.model_variable.item()
            ref = r.reference.isel(reference_index=int(record.reference_index_for_record.item())).sel(variable=variable)
            return dict(rows.iloc[0].to_dict(), path=str(record.path.item()),
                        valid_time=iso(pd.Timestamp(record.valid_time.values)), units=record.unit.item(),
                        latitude=r.latitude.values, longitude=r.longitude.values,
                        reference=ref.values, forecast=f.forecast.isel(record=j).sel(variable=model).values,
                        initial_state=f.initial_state.isel(initialization=0).sel(variable=model).values,
                        residual=record.residual.values, valid_mask=record.valid_mask.values.astype(bool))

    def forecast_condition(self, stamp, lead, path="primary"):
        self.select(times=[stamp])
        if not self.available(stamp):
            raise ValueError(f"Missing completed P1-B shard {stamp}")
        folder = self.folder(stamp)
        with xr.open_dataset(folder / "data/forecasts.nc", decode_timedelta=False) as f:
            selector = f.primary.values.astype(bool) if path == "primary" else f.path.values == path
            records = np.flatnonzero(selector & (f.lead_time.values == lead))
            if len(records) != 1:
                raise ValueError("Expected exactly one forecast record")
            return f.forecast.isel(record=int(records[0])).load()
