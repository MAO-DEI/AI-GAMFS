"""Download the original P1-B weather-block catalog in cumulative stages S0–S7."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import shutil
from urllib.parse import urlsplit

from download_data import DATA_ROOT, merra_stream
from p1b import atomic_json, catalog, csvout
from p1b_transfer import execute, manifest_lock, ready_samples
from utils.datasets import PRODUCTS


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/p1b_candidate_dates.csv"
OUTPUT = ROOT / "results/P1B_multiseason_residual_dataset/staged_download"
SEASONS = ("SON", "DJF", "MAM", "JJA")
STAGES = tuple(f"S{i}" for i in range(8))
SMOKE_BLOCK = "2024-09-02"
DAY = timedelta(days=1)


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"UTC offset required for {value}")
    return stamp.astimezone(timezone.utc)


def read_candidates(path):
    blocks = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            stamp = utc(row["init_time"])
            first, last = stamp + timedelta(hours=3), stamp + DAY
            if (stamp.strftime("%H:%M:%S.%f") != "22:30:00.000000"
                    or utc(row["first_target"]) != first or utc(row["last_target"]) != last
                    or row["reference_date"] != first.date().isoformat()):
                raise ValueError(f"Invalid target metadata for {stamp}")
            for product in PRODUCTS[:4]:
                target = first if product.merra_host else stamp
                column = "M2T1NXAER_expected" if product.merra_host else product.name
                if row[column] != product.filename(target, merra_stream(target)):
                    raise ValueError(f"Invalid {column} filename for {stamp}")
            blocks[row["block_start"]].append(dict(
                sample_id=stamp.strftime("%Y%m%d_%H%M"), split=row["split"],
                season=row["season"], block_start=row["block_start"],
                init_time_utc=stamp.strftime("%Y-%m-%dT%H:%M:%SZ")))

    cohorts = defaultdict(list)
    previous = None
    for start, members in sorted(blocks.items()):
        members.sort(key=lambda member: member["init_time_utc"])
        first = utc(members[0]["init_time_utc"])
        actual = [utc(member["init_time_utc"]) for member in members]
        cohort = {(member["split"], member["season"]) for member in members}
        if (len(cohort) != 1 or start != first.date().isoformat()
                or actual != [first + DAY*i for i in range(8)]
                or (previous is not None and first - previous < 8*DAY)
                or any("2024-07-26" <= member["init_time_utc"][:10] <= "2024-08-01" for member in members)):
            raise ValueError(f"Invalid weather block {start}")
        previous = actual[-1]
        cohorts[next(iter(cohort))].append(start)
    expected = {(split, season): count for season in SEASONS
                for split, count in (("train", 4), ("validation", 1), ("test", 1))}
    if {key: len(value) for key, value in cohorts.items()} != expected:
        raise ValueError("Expected four training, one validation and one test block per season")
    if cohorts["train", "SON"][0] != SMOKE_BLOCK:
        raise ValueError(f"Expected confirmed S0 SON block {SMOKE_BLOCK}")

    rows = []
    def add(start, stage):
        rows.extend(dict(member, stage_first_required=stage) for member in blocks[start])

    add(SMOKE_BLOCK, "S1")
    rows[0]["stage_first_required"] = "S0"
    for season in SEASONS[1:]:
        add(cohorts["train", season][0], "S2")
    for season in SEASONS:
        add(cohorts["validation", season][0], "S3")
    for index, stage in enumerate(("S4", "S5", "S6"), start=1):
        for season in SEASONS:
            add(cohorts["train", season][index], stage)
    for season in SEASONS:
        add(cohorts["test", season][0], "S7")
    return rows


def report_catalog(args, rows, files, mapping):
    folder = args.manifest_dir
    sample_files = defaultdict(set)
    blocks = defaultdict(list)
    for link in mapping:
        sample_files[link["sample_id"]].add(link["file_id"])
    for row in rows:
        blocks[row["block_start"]].append(row)
    ready = ready_samples(files, mapping)
    volume = args.data_dir
    while not volume.exists():
        volume = volume.parent
    free = shutil.disk_usage(volume).free

    def details(ids):
        names = set().union(*(sample_files[sid] for sid in ids))
        pending = {name for name in names if files[name]["verification_status"] != "verified"}
        return names, pending

    def size(names):
        return sum(int(files[name]["expected_size_bytes"]) for name in names)

    plans, current, current_ids = [], [], set()
    previous = set()
    full_ready = len(ready) == len(rows)
    for stage in STAGES:
        selected = [row for row in rows if row["stage_first_required"] <= stage]
        counts = Counter(row["split"] for row in selected)
        ids = {row["sample_id"] for row in selected}
        names, pending = details(ids)
        plan = dict(stage=stage, train=counts["train"], validation=counts["validation"],
                    test=counts["test"], samples=len(ids), ready_samples=len(ids & ready),
                    unique_files=len(names), verified_files=len(names-pending),
                    missing_files=sum(files[name]["local_status"]=="missing" for name in names),
                    files_added=len(names-previous), files_needing_transfer=len(pending),
                    estimated_added_bytes=size(names-previous), estimated_cumulative_bytes=size(names),
                    estimated_remaining_bytes=size(pending), free_bytes=free,
                    stage_data_status="READY" if ids <= ready else "PENDING",
                    full_192_data_status="READY" if full_ready else "PENDING",
                    formal_experiment_status="not_evaluated")
        plans.append(plan)
        previous = names
        if stage == args.stage:
            current, current_ids = selected, ids
            csvout(folder, "current_stage_files", [files[name] for name in sorted(names)])

    csvout(folder, "staged_download_plan", plans)
    csvout(folder, "current_stage_samples", [
        dict(row, data_status="READY" if row["sample_id"] in ready else "PENDING")
        for row in current])
    statuses = []
    for start, members in blocks.items():
        ids = {row["sample_id"] for row in members}
        names, pending = details(ids)
        statuses.append(dict(
            block_start=start, split=members[0]["split"], season=members[0]["season"],
            block_samples=len(ids), stage_planned_samples=len(ids & current_ids),
            ready_samples=len(ids & ready), stage_ready_samples=len(ids & current_ids & ready),
            missing_files=" | ".join(sorted(name for name in names if files[name]["local_status"]=="missing")),
            unverified_files=" | ".join(sorted(pending)),
            file_verification_status="verified" if not pending else "pending",
            block_data_status="READY" if ids <= ready else "PENDING"))
    csvout(folder, "weather_block_status", statuses)
    return plans[STAGES.index(args.stage)]


def run(args):
    rows = read_candidates(args.candidates)
    sample_ids = None
    if args.block:
        selected = [r for r in rows if r["block_start"] == args.block and r["stage_first_required"] == "S2"]
        if args.stage != "S2" or len(selected) != 8 or args.limit is not None:
            raise ValueError("--block requires one original eight-day S2 block, --stage S2, and no --limit")
        sample_ids = {r["sample_id"] for r in selected}
    files, mapping = catalog(rows, args.data_dir)
    source_record = args.manifest_dir / "original_catalog.json"
    identity = {"sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
                "protocol": "original_192_weather_blocks"}
    if source_record.exists():
        import json
        if json.loads(source_record.read_text(encoding="utf8")) != identity:
            raise ValueError("Original candidate CSV differs from the manifest source")
    elif (args.manifest_dir / "sampling.json").exists():
        raise ValueError("Use a separate manifest directory from the sparse workflow")
    else:
        atomic_json(source_record, identity)
    csvout(args.manifest_dir, "original_192_candidates", rows)
    csvout(args.manifest_dir, "p1b_sample_file_mapping", mapping)
    try:
        execute(args, rows, files, mapping, lambda _: None,
                report=lambda: report_catalog(args, rows, files, mapping), preflight_remote=True, sample_ids=sample_ids)
    finally:
        if sample_ids is not None:
            ids = {link["file_id"] for link in mapping if link["sample_id"] in sample_ids}
            csvout(args.manifest_dir, f"s2_{args.block}_files", [files[name] for name in sorted(ids)])
        print(report_catalog(args, rows, files, mapping), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="S0")
    parser.add_argument("--block", help="Select one new S2 weather block by its start date")
    parser.add_argument("--candidates", type=Path, default=SOURCE)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest-dir", type=Path, default=OUTPUT)
    parser.add_argument("--log-dir", type=Path, default=Path("logs/p1b_original"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--proxy", metavar="URL", help="HTTP(S) proxy for NASA archive and Earthdata requests")
    parser.add_argument("--allow-test", action="store_true",
                        help="Authorize S7 network access to held-out test archive files")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("dry-run", "download", "verify-only", "check-remote"):
        modes.add_argument("--"+mode, action="store_true")
    parser.set_defaults(dataset="all", split="all")
    args = parser.parse_args()
    if args.proxy:
        try:
            proxy = urlsplit(args.proxy)
            if proxy.scheme not in ("http", "https") or not proxy.hostname or proxy.port == 0:
                raise ValueError
        except ValueError:
            parser.error("--proxy requires an HTTP(S) proxy URL, for example http://127.0.0.1:17890")
    if args.stage=="S7" and (args.download or args.check_remote) and not args.allow_test:
        parser.error("S7 archive access requires explicit --allow-test")
    if args.workers < 1 or args.timeout < 1 or args.max_retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers, timeout and limit must be positive, max-retries must be nonnegative")
    args.data_dir = args.data_dir.resolve()
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with manifest_lock(args.manifest_dir):
            if args.download:
                args.data_dir.mkdir(parents=True, exist_ok=True)
                with manifest_lock(args.data_dir, ".p1b-data.lock"):
                    run(args)
            else:
                run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
