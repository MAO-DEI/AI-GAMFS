"""Frozen sparse P1-B archive catalog. Default operation is offline."""
import argparse
import calendar
import csv
import json
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from download_data import DATA_ROOT, merra_stream, plan
from utils.datasets import PRODUCTS, geos_candidates, reference_path

OUT = Path("results/P1B_residual_characterization/data_manifest")
# Average bytes measured across the seven P1-A files of each product.
MEAN_BYTES = {'tavg3_2d_aer_Nx': 121675758, 'tavg1_2d_flx_Nx': 70267133, 'tavg3_3d_asm_Nv': 1270230960, 'M2T1NXAER': 499857019}
DAY = timedelta(days=1)
STAGES = ["p1b1", "p1b2", "p1b3", "p1b4"]


def groups(days, count):
    q, r = divmod(len(days), count)
    for i in range(count):
        start = i*q + min(i, r)
        yield days[start:start+q+(i < r)]


def sample(seed, guard):
    result = []
    for year, split in [(2023, "development"), (2024, "validation")]:
        rng = random.Random(f"{seed}:{split}")
        days = [datetime(year, 1, 1, 22, 30) + DAY*i for i in range(365 + calendar.isleap(year))]
        parents = groups(days, 26) if year == 2023 else (
            [d for d in days if d.month == m] for m in range(1, 13))
        for p, parent in enumerate(parents, 1):
            if year == 2023:
                subs = list(groups(parent, 4))
                first = rng.randrange(4)
                second = (2 if first < 2 else 0) + rng.randrange(2)
                stages = [4]*4
                stages[first], stages[second] = 1, 2
            else:
                subs = [parent[:15], parent[15:]]
                stages = [1, 3]
                rng.shuffle(stages)
            for s, (sub, stage) in enumerate(zip(subs, stages), 1):
                pool = [d for d in sub if not datetime(2024,7,26,22,30)-guard*DAY <= d <= datetime(2024,8,1,22,30)+guard*DAY]
                rng.shuffle(pool)
                sid = f"{split[0]}{p:02}-{s}"
                dates = [d.isoformat()+"Z" for d in pool]
                if not dates:
                    raise ValueError(f"No eligible dates for {sid}")
                result.append(dict(sample_id=sid, split=split, init_time_utc=dates[0], year=year,
                    month=pool[0].month, season=["DJF","MAM","JJA","SON"][(pool[0].month%12)//3],
                    stratum_id=p, sub_stratum_id=s, stage_first_required=STAGES[stage-1],
                    candidate_rank=1, original_candidate=dates[0], replacement_reason="",
                    sampling_seed=seed, status="selected", candidates=dates))
    return result


def csvout(folder, name, rows):
    path = folder / (name+".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def catalog(rows, root):
    files, mapping = {}, []
    for row in rows:
        init = datetime.fromisoformat(row["init_time_utc"][:-1])
        date = init.strftime("%Y%m%d")
        tasks = list(plan(PRODUCTS[:3], date, date, "2230"))
        tasks.extend((PRODUCTS[3], init+timedelta(hours=h)) for h in range(3,25,3))
        for product, stamp in tasks:
            stream = merra_stream(stamp)
            name = product.filename(stamp, stream)
            if name not in files:
                path = root/product.directory/name
                if product.merra_host:
                    path = reference_path(root,name)
                else:
                    candidates = geos_candidates(root,product,stamp)
                    if len(candidates)>1:
                        raise ValueError(f"Duplicate GEOS-FP archive files for {name}")
                    if candidates:
                        path = candidates[0]
            files.setdefault(name, dict(file_id=name, dataset="merra" if product.merra_host else "geos",
                product=product.name, version="5.12.4" if product.merra_host else "V01",
                remote_url=product.url(stamp, stream), filename=name, local_path=str(path),
                expected_size_bytes=MEAN_BYTES[product.name], size_source="P1A_mean", actual_size_bytes=path.stat().st_size if path.exists() else 0,
                sha256="", verified_mtime_ns="", provider_checksum="", remote_status="unchecked", local_status="present" if path.exists() else "missing",
                download_status="pending", verification_status="unchecked", retry_count=0,error_message=""))
            mapping.append(dict(sample_id=row["sample_id"], file_id=name, file_role=product.name,
                required_valid_time=stamp.isoformat()+"Z", required_time_index=stamp.hour if product.merra_host else 0))
    return files, mapping


def resolve_candidates(a, frozen, lock):
    from p1b_transfer import request, retry_delay
    import requests
    selected = [r for r in frozen["rows"] if r["stage_first_required"] <= a.stage
                and a.split in ("all",r["split"])][:a.limit]
    with requests.Session() as session:
        session.trust_env = False
        for row in selected:
            while True:
                files, _ = catalog([row], a.data_dir)
                missing = None
                for f in files.values():
                    if Path(f["local_path"]).exists() or a.dataset not in ("all", f["dataset"]):
                        continue
                    for retry in range(a.max_retries+1):
                        try:
                            with request(session,"HEAD",f["remote_url"],a.timeout,{"Accept-Encoding":"identity"}) as head:
                                if head is not None and head.headers.get("Content-Length"):
                                    a.remote_sizes[f["filename"]] = int(head.headers["Content-Length"])
                            break
                        except (ValueError, requests.RequestException) as exc:
                            if str(exc).startswith(("HTTP 404 ", "HTTP 410 ")):
                                missing = f["filename"]
                                break
                            if str(exc).startswith(("HTTP 401 ", "HTTP 403 ")) or retry==a.max_retries:
                                detail = str(exc) if isinstance(exc,ValueError) else type(exc).__name__
                                raise SystemExit(f"{f['filename']}: {detail}") from None
                            from time import sleep
                            sleep(retry_delay(exc,retry))
                    if missing:
                        break
                if missing is None:
                    break
                if row.get("frozen_ready"):
                    raise ValueError(f"{row['sample_id']}: frozen sample requires unavailable {missing}")
                rank = row["candidate_rank"]
                if rank >= len(row["candidates"]):
                    raise SystemExit(f"{row['sample_id']}: exhausted candidates; missing {missing}")
                row.update(init_time_utc=row["candidates"][rank],candidate_rank=rank+1,
                           replacement_reason=(row["replacement_reason"]+"; archive missing "+missing).strip("; "))
                stamp = datetime.fromisoformat(row["init_time_utc"][:-1])
                row.update(month=stamp.month,season=["DJF","MAM","JJA","SON"][(stamp.month%12)//3])
                atomic_json(lock,frozen)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2), encoding="utf8")
    tmp.replace(path)


def main():
    from p1b_transfer import manifest_lock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=OUT)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--stage", choices=STAGES, default="p1b1")
    parser.add_argument("--split", choices=["all","development","validation"], default="all")
    parser.add_argument("--dataset", choices=["all","geos","merra"], default="all")
    for name, default in [("seed",20261128),("guard-days",7),("workers",2),("max-retries",3),("timeout",60),("limit",None)]:
        parser.add_argument("--"+name,type=int,default=default)
    mode = parser.add_mutually_exclusive_group()
    for flag in ["download","dry-run","check-remote","verify-only"]:
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--resume",action="store_true")
    a = parser.parse_args()
    if min(a.guard_days,a.max_retries)<0 or min(a.workers,a.timeout,a.limit or 1)<1 or a.limit==0:
        parser.error("invalid numeric option")
    folder = a.manifest_dir
    a.data_dir = a.data_dir.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    for name,source in [("README.md","README.md"),("sampling_protocol.md","sampling_protocol.md")]:
        target = folder/name
        if not target.exists():
            shutil.copyfile(Path(__file__).parent/"docs"/"p1b"/source,target)
    with manifest_lock(folder):
        if a.download:
            a.data_dir.mkdir(parents=True,exist_ok=True)
            with manifest_lock(a.data_dir, ".p1b-data.lock"):
                run(a, parser)
        else:
            run(a, parser)


def run(a, parser):
    from p1b_transfer import execute
    folder = a.manifest_dir
    if (folder/"original_catalog.json").exists():
        parser.error("Use a separate manifest directory from the original weather-block workflow.")
    lock = folder/"sampling.json"
    if lock.exists():
        stored = json.loads(lock.read_text())
        if (stored["seed"],stored["guard"]) != (a.seed,a.guard_days):
            parser.error("Frozen parameters differ. Select a separate manifest directory.")
        frozen = stored
    else:
        frozen = dict(seed=a.seed,guard=a.guard_days,rows=sample(a.seed,a.guard_days))
        atomic_json(lock,frozen)
    a.remote_sizes = {}
    if a.check_remote or a.download:
        resolve_candidates(a,frozen,lock)
    rows = frozen["rows"]
    files, mapping = catalog(rows,a.data_dir)
    for name,size in a.remote_sizes.items():
        if name in files:
            files[name].update(expected_size_bytes=size,size_source="remote",remote_status="accessible")
    csvout(folder,"p1b_sampling_manifest",[{k:v for k,v in r.items() if k not in ("candidates","frozen_ready")} for r in rows])
    csvout(folder,"p1b_sample_file_mapping",mapping)
    def write_plan():
        plans = []
        prev = 0
        for stage in STAGES:
            ids = {r["sample_id"] for r in rows if r["stage_first_required"]<=stage}
            names = {m["file_id"] for m in mapping if m["sample_id"] in ids}
            stage_files = [files[name] for name in names]
            present = [file for file in stage_files if file["actual_size_bytes"]]
            pending = [file for file in stage_files if file["verification_status"]!="verified"]
            plans.append(dict(stage=stage,samples=len(ids),added=len(ids)-prev,unique_files=len(names),
                geos_files=sum(file["dataset"]=="geos" for file in stage_files),
                merra_files=sum(file["dataset"]=="merra" for file in stage_files),
                existing=len(present),missing=len(names)-len(present),verified=len(names)-len(pending),
                corrupt=sum(file["local_status"]=="corrupt" for file in stage_files),
                estimated_total_bytes=sum(int(file["expected_size_bytes"]) for file in stage_files),
                estimated_needed_bytes=sum(int(file["expected_size_bytes"]) for file in pending),
                existing_bytes=sum(int(file["actual_size_bytes"]) for file in present)))
            prev=len(ids)
        csvout(folder,"p1b_download_plan",plans)
        return plans[STAGES.index(a.stage)]

    def freeze(ready_ids):
        for row in rows:
            if row["sample_id"] in ready_ids:
                row["frozen_ready"] = True
        atomic_json(lock,frozen)

    print(write_plan(),flush=True)
    try:
        execute(a,rows,files,mapping,freeze)
    finally:
        write_plan()


if __name__=="__main__":
    main()
