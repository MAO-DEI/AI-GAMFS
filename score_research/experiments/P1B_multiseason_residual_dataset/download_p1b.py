"""Pass the P1-B candidate weather blocks to the archive downloader."""

import argparse
from collections import defaultdict
import csv
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import download_data


ROOT = Path(download_data.__file__).resolve().parent
CANDIDATES = ROOT / "results/P1A_multi_init_residual_characterization/scientific_audit/p1b_candidate_dates.csv"
INIT_TIME = time(22, 30)
GEOS_PRODUCTS = ["tavg3_2d_aer_Nx", "tavg1_2d_flx_Nx", "tavg3_3d_asm_Nv"]


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"Candidate timestamp requires a UTC offset: {value}")
    return stamp.astimezone(timezone.utc)


def candidate_blocks(path):
    blocks = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            init = utc(row["init_time"])
            first, last = init + timedelta(hours=3), init + timedelta(hours=24)
            if (init.time() != INIT_TIME or utc(row["first_target"]) != first
                    or utc(row["last_target"]) != last
                    or date.fromisoformat(row["reference_date"]) != first.date()):
                raise ValueError(f"Candidate target metadata mismatch: {init.isoformat()}")
            block_start = date.fromisoformat(row["block_start"])
            blocks[block_start].append((init.date(), first.date(), row["split"], row["season"]))

    if len(blocks) != 24:
        raise ValueError(f"Expected 24 P1-B weather blocks, found {len(blocks)}")
    previous_end = date.min
    for start, members in sorted(blocks.items()):
        days, reference_days, splits, seasons = zip(*sorted(members))
        expected_days = tuple(start + timedelta(days=offset) for offset in range(8))
        if start <= previous_end or days != expected_days or len(set(splits)) != 1 or len(set(seasons)) != 1:
            raise ValueError(f"Invalid eight-day weather block: {start}")
        previous_end = days[-1]
        yield start, days[-1], reference_days[0], reference_days[-1], splits[0], seasons[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("geos-fp", "merra-2"))
    parser.add_argument("--block-start", type=date.fromisoformat, help="Select one existing block (YYYY-MM-DD)")
    parser.add_argument("--apply", action="store_true", help="Download files (the default is a local preview)")
    args = parser.parse_args()

    try:
        blocks = list(candidate_blocks(CANDIDATES))
        if args.block_start is not None:
            blocks = [block for block in blocks if block[0] == args.block_start]
            if not blocks:
                raise ValueError(f"Unknown P1-B weather block: {args.block_start}")

        download_data.ACTION = args.source
        download_data.DRY_RUN = not args.apply
        if args.source == "geos-fp":
            settings = download_data.GEOS_FP
            settings.update(products=GEOS_PRODUCTS, daily_time=INIT_TIME.strftime("%H%M"))
        else:
            settings = download_data.MERRA_2
            settings.update(products=["M2T1NXAER"], stream=None)

        failed = 0
        for start, end, reference_start, reference_end, split, season in blocks:
            print(f"P1-B {start} {split} {season} {args.source}", flush=True)
            first, last = (start, end) if args.source == "geos-fp" else (reference_start, reference_end)
            settings.update(start=f"{first:%Y%m%d}", end=f"{last:%Y%m%d}")
            failed += int(download_data.main() != 0)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
