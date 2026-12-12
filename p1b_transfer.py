"""P1-B transfers and sample acceptance."""
import csv
import hashlib
import json
import netrc
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests

from utils.datasets import classify, require_netcdf4, validate_file

NETCDF_LOCK = threading.Lock()
PROGRESS_INTERVAL = 5.0
AER = "BCEXTTAU BCSMASS DUEXTTAU DUSMASS OCEXTTAU OCSMASS SO4SMASS SSEXTTAU SSSMASS SUEXTTAU TOTEXTTAU TOTSCATAU".split()


@contextmanager
def manifest_lock(folder, filename=".run.lock"):
    with (folder/filename).open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Another P1-B process holds this directory lock") from exc
        yield


class ArchiveHTTPError(ValueError):
    def __init__(self, code, retry_after):
        super().__init__(f"HTTP {code} (401/403: check Earthdata credentials and application authorization)")
        self.code = code
        self.retry_after = retry_after


def retry_delay(exc, retry):
    value = getattr(exc,"retry_after","")
    if value.isdigit():
        return max(2**retry,int(value))
    if value:
        from email.utils import parsedate_to_datetime
        try:
            return max(2**retry, (parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError):
            pass
    return min(60,2**retry)


def verify(path, name):
    product, stamp, _ = classify(name)
    with NETCDF_LOCK:
        validate_file(path,product,stamp)
        with require_netcdf4().Dataset(path) as ds:
            shape = (361,576) if product.merra_host else (721,1152)
            for axis, length, origin, width in zip(("lat","lon"),shape,(-90,-180),(180,360)):
                coord = ds[axis][:]
                step = width / (length - (axis == "lat"))
                if (coord.shape != (length,) or np.ma.getmaskarray(coord).any()
                        or not np.allclose(coord, origin + np.arange(length)*step, rtol=0, atol=1e-5)):
                    raise ValueError("invalid "+axis)
            for var in AER if "aer" in product.collection else (*product.markers, "PBLH") if "flx" in product.collection else product.markers:
                v = ds[var]
                if var=="lev":
                    continue
                layered = var in ("QV","T","U","V")
                dims = ("time","lev","lat","lon") if layered else ("time","lat","lon")
                if v.dimensions != dims:
                    raise ValueError("invalid dimensions "+var)
                for t in (range(1,24,3) if product.merra_host else [0]):
                    if layered:
                        levels = list(ds["lev"][:])
                        for level in [45,48,51,53,56,60,63,68,72]:
                            v[t,levels.index(level),:,:]
                    else:
                        v[t,:,:]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def request(session, method, url, timeout, headers):
    from urllib.parse import urljoin
    allowed = {urlsplit(url).hostname,"urs.earthdata.nasa.gov"}
    for _ in range(12):
        host = urlsplit(url).hostname
        if host not in allowed or urlsplit(url).scheme!="https":
            raise ValueError("unexpected archive redirect")
        auth = None
        if host=="urs.earthdata.nasa.gov":
            try:
                entry=netrc.netrc().authenticators(host)
            except (OSError, netrc.NetrcParseError):
                raise ValueError("Check ~/.netrc entry for urs.earthdata.nasa.gov and file permissions") from None
            if not entry:
                raise ValueError("Check ~/.netrc entry for urs.earthdata.nasa.gov and file permissions")
            auth=(entry[0],entry[2])
        response=session.request(method,url,auth=auth,headers=headers,timeout=timeout,stream=True,allow_redirects=False)
        if not response.is_redirect:
            if response.status_code>=400:
                code=response.status_code
                retry_after=response.headers.get("Retry-After","")
                response.close()
                raise ArchiveHTTPError(code,retry_after)
            if "html" in response.headers.get("Content-Type","").lower():
                response.close()
                raise ValueError("HTML returned: check Earthdata authorization")
            return response
        url=urljoin(url,response.headers["Location"])
        response.close()
    raise ValueError("redirect limit")


def ready_samples(files,mapping):
    ready={m["sample_id"] for m in mapping}
    return ready-{m["sample_id"] for m in mapping if files[m["file_id"]]["verification_status"]!="verified"}


def print_progress(name, downloaded, total, speed):
    amount = f"{downloaded / (1 << 20):.2f} MiB"
    if total > 0:
        ratio = min(downloaded / total, 1)
        filled = int(20 * ratio)
        bar = "#" * filled + "-" * (20 - filled)
        amount = f"[{bar}] {int(100 * ratio):3d}%  {amount} / {total / (1 << 20):.2f} MiB"
    else:
        amount += " / unknown total"
    print(f"[DOWNLOAD] {name}  {amount}  {speed / (1 << 20):.2f} MiB/s", flush=True)


def execute(a,rows,files,mapping,freeze, *, report=None, preflight_remote=False, sample_ids=None):
    from p1b import csvout
    folder=a.manifest_dir
    manifest=folder/"p1b_file_manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf8") as f:
            for old in csv.DictReader(f):
                r=files.get(old["file_id"])
                if not r or r["local_path"]!=old["local_path"]:
                    continue
                if old["size_source"]=="remote" and r["size_source"]!="remote":
                    r.update(expected_size_bytes=int(old["expected_size_bytes"]),size_source="remote")
                if r["remote_status"]=="unchecked":
                    r["remote_status"]=old["remote_status"]
                r.update(retry_count=old["retry_count"],error_message=old["error_message"])
                if old["download_status"]=="failed":
                    r["download_status"]="failed"
                if r["actual_size_bytes"] and str(r["actual_size_bytes"])==old["actual_size_bytes"]:
                    for key in ("sha256","verified_mtime_ns","provider_checksum","download_status","verification_status","retry_count","error_message"):
                        r[key]=old.get(key,r[key])
                    if str(Path(r["local_path"]).stat().st_mtime_ns)!=r["verified_mtime_ns"]:
                        r["verification_status"]="unchecked"
    chosen=[r["sample_id"] for r in rows if r["stage_first_required"]<=a.stage
            and a.split in ("all",r["split"]) and (sample_ids is None or r["sample_id"] in sample_ids)][:a.limit]
    names=sorted({m["file_id"] for m in mapping if m["sample_id"] in chosen and a.dataset in ("all",files[m["file_id"]]["dataset"])})
    benchmarks=[]
    failed=[]
    def work(name, probe=False):
        r=files[name]
        path=Path(r["local_path"])
        if path.exists():
            if not a.verify_only and not a.check_remote and r["verification_status"]=="verified":
                return
            try:
                print(f"[VERIFY] {name} (local)", flush=True)
                digest=verify(path,name)
                if r["sha256"] and digest!=r["sha256"]:
                    raise ValueError("stored SHA-256 mismatch")
                r.update(sha256=digest,verified_mtime_ns=str(path.stat().st_mtime_ns),verification_status="verified",download_status="existing",error_message="")
                if not a.check_remote:
                    return
            except (OSError,ValueError,KeyError,RuntimeError):
                r.update(verification_status="invalid",local_status="corrupt")
                if a.verify_only:
                    raise
        if not (a.download or a.check_remote):
            if a.verify_only:
                raise ValueError("missing file")
            return
        with requests.Session() as session:
            session.trust_env=False
            proxy = getattr(a, "proxy", None)
            if proxy:
                session.proxies["https"] = proxy
            url=r["remote_url"]
            headers={"Accept-Encoding":"identity"}
            print(f"[HEAD] {name} (checking remote metadata)", flush=True)
            with request(session,"HEAD",url,a.timeout,headers) as head:
                size=int(head.headers.get("Content-Length",0))
                tag=head.headers.get("ETag","")
                r.update(remote_status="accessible",error_message="")
                if size:
                    r.update(expected_size_bytes=size,size_source="remote")
            if not a.download or probe:
                return
            path.parent.mkdir(parents=True,exist_ok=True)
            part=path.with_suffix(path.suffix+".part")
            meta=part.with_suffix(".part.etag")
            offset=part.stat().st_size if a.resume and tag and not tag.startswith("W/") and meta.exists() and meta.read_text()==tag and part.exists() else 0
            if size and offset>=size:
                offset=0
            if offset:
                headers.update(Range=f"bytes={offset}-")
                headers["If-Range"]=tag
            if shutil.disk_usage(path.parent).free < (size or int(r["expected_size_bytes"]))-offset:
                raise OSError("insufficient disk space")
            print(f"[GET] {name} (waiting for response)", flush=True)
            with request(session,"GET",url,a.timeout,headers) as response:
                if response.status_code==206:
                    if not offset or response.headers.get("Content-Range")!=f"bytes {offset}-{size-1}/{size}" or response.headers.get("ETag")!=tag:
                        meta.unlink(missing_ok=True)
                        raise ValueError("inconsistent partial response")
                elif response.status_code==200:
                    offset=0
                    size=int(response.headers.get("Content-Length",size))
                else:
                    raise ValueError("unexpected transfer status")
                checksum=response.headers.get("Content-MD5") if not offset else None
                start=time.time()
                started=time.monotonic()
                next_update=started+PROGRESS_INTERVAL
                count=0
                print_progress(name, offset, size, 0)
                with part.open("ab" if offset else "wb") as out:
                    meta.write_text(response.headers.get("ETag",""))
                    for chunk in response.iter_content(1<<20):
                        out.write(chunk)
                        count+=len(chunk)
                        now=time.monotonic()
                        if now>=next_update and (not size or offset+count<size):
                            print_progress(name, offset+count, size, count/max(.000001,now-started))
                            next_update=now+PROGRESS_INTERVAL
                elapsed=time.monotonic()-started
                print_progress(name, offset+count, size, count/max(.000001,elapsed))
                benchmarks.append(dict(filename=name,file_size=part.stat().st_size,transferred=count,
                    start_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),end_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=elapsed,bytes_per_second=count/max(.000001,elapsed),resumed=bool(offset),retry_count=r["retry_count"]))
            if size and part.stat().st_size!=size:
                raise ValueError("length mismatch")
            print(f"[VERIFY] {name} (downloaded)", flush=True)
            if checksum:
                import base64
                md5=hashlib.md5()
                with part.open("rb") as source:
                    for chunk in iter(lambda:source.read(4<<20),b""):
                        md5.update(chunk)
                if base64.b64encode(md5.digest()).decode()!=checksum:
                    raise ValueError("provider Content-MD5 mismatch")
            digest=verify(part,name)
            if path.exists():
                backup = path.with_name(path.name + ".corrupt." + str(time.time_ns()))
                backup.hardlink_to(path)
            part.replace(path)
            meta.unlink(missing_ok=True)
            r.update(actual_size_bytes=path.stat().st_size,sha256=digest,verified_mtime_ns=str(path.stat().st_mtime_ns),provider_checksum="Content-MD5:"+checksum if checksum else "",local_status="present",verification_status="verified",download_status="complete",error_message="")
            print(f"[SAVED] {name}", flush=True)
    def attempt(name, probe=False):
        for retry in range((a.max_retries if a.download or a.check_remote else 0)+1):
            try:
                files[name]["retry_count"]=retry
                work(name, probe)
                return
            except Exception as exc:
                msg=str(exc) if isinstance(exc,ValueError) or type(exc) is OSError else type(exc).__name__
                files[name]["error_message"]=msg
                code=getattr(exc,"code",None)
                if probe or a.check_remote or (a.download and code is not None):
                    files[name]["remote_status"]=f"HTTP {code}" if code is not None else "error"
                if getattr(exc,"code",None) in (401,403,404,410):
                    break
                if retry<a.max_retries and (a.download or a.check_remote):
                    delay=retry_delay(exc,retry)
                    print(f"[RETRY] {name} in {delay:.1f}s ({msg})", flush=True)
                    time.sleep(delay)
        files[name]["download_status"]="failed"
        print(f"[FAILED] {name} ({files[name]['error_message']})", flush=True)
        failed.append(name)

    def save():
        csvout(folder,"p1b_file_manifest",[dict(row) for row in files.values()])
        if report is not None:
            report()

    if a.download:
        a.data_dir.mkdir(parents=True,exist_ok=True)
        print(f"[PREPARE] {len(names)} files selected for {a.stage}", flush=True)
        for name in names:
            row=files[name]
            path=Path(row["local_path"])
            if path.exists() and row["verification_status"]!="verified":
                try:
                    print(f"[VERIFY] {name} (local)", flush=True)
                    digest=verify(path,name)
                    if row["sha256"] and row["sha256"]!=digest:
                        raise ValueError("stored SHA-256 mismatch")
                    row.update(sha256=digest,verified_mtime_ns=str(path.stat().st_mtime_ns),
                               verification_status="verified",download_status="existing")
                except (OSError,ValueError,KeyError,RuntimeError):
                    row.update(verification_status="invalid",local_status="corrupt")
        if preflight_remote:
            save()
            with ThreadPoolExecutor(a.workers) as pool:
                list(pool.map(lambda name: attempt(name, probe=True), names))
        counts={state:sum(files[n]["local_status"]==state for n in names)
                for state in ("present","missing","corrupt")}
        needed=sum(int(files[n]["expected_size_bytes"]) for n in names if files[n]["verification_status"]!="verified")
        free=shutil.disk_usage(a.data_dir).free
        print(dict(counts,verified=sum(files[n]["verification_status"]=="verified" for n in names),
                   required_bytes=needed, free_bytes=free),flush=True)
        if preflight_remote or report is not None:
            save()
        if free < needed:
            raise SystemExit("Insufficient space for estimated stage selection")
    if a.download or a.check_remote or a.verify_only:
        with ThreadPoolExecutor(a.workers) as pool:
            from concurrent.futures import as_completed
            tasks=[pool.submit(attempt,name) for name in names if name not in failed]
            for task in as_completed(tasks):
                task.result()
                csvout(folder,"p1b_file_manifest",[dict(row) for row in files.values()])
                if a.download or a.verify_only:
                    freeze(ready_samples(files,mapping))
    save()
    status=[]
    for row in rows:
        members={m["file_role"]:files[m["file_id"]] for m in mapping if m["sample_id"]==row["sample_id"]}
        states={k:v["verification_status"] for k,v in members.items()}
        ready=all(v=="verified" for v in states.values())
        status.append(dict(sample_id=row["sample_id"],**states,time_alignment="verified" if ready else "pending",
            integrity="verified" if ready else "pending", status="READY" if ready else "PENDING",
            failure_reason=" | ".join(filter(None,(v["error_message"] for v in members.values())))))
    csvout(folder,"p1b_download_status",status)
    bench=folder/"download_benchmark.csv"
    with bench.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames="filename file_size transferred start_utc end_utc elapsed_seconds bytes_per_second resumed retry_count".split())
        if f.tell()==0:
            w.writeheader()
        w.writerows(benchmarks)
    if failed:
        a.log_dir.mkdir(parents=True,exist_ok=True)
        with (a.log_dir/"p1b_errors.log").open("a") as f:
            for n in failed:
                print(n,files[n]["error_message"],file=f)
        raise SystemExit(f"{len(failed)} failed; see file manifest")
