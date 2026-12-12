"""Prepare the fixed S2 manifest, or audit the completed server archive independently."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/P1B_multiseason_residual_dataset"
S1 = BASE / "s1_son_block/scientific_analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "score_research/experiments/P1B_multiseason_residual_dataset")]
import s2_numerics as s1
from catalog import Dataset, plan
from p1b_original import read_candidates
from run_p1b import COMPARISONS, config_for
from data_io import plans

BLOCKS = ("2024-12-02", "2025-03-02", "2025-06-02")
SEASONS = ("DJF", "MAM", "JJA")
CANDIDATES = ROOT / "data/p1b_candidate_dates.csv"
PHASES = ("forecast", "build", "analyze")


def table(out, name, data):
    pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)


def sequence(run, candidates=CANDIDATES):
    dates, _ = plan(candidates)
    transfer = {r["init_time_utc"] for r in read_candidates(candidates) if r["stage_first_required"] == "S2"}
    dates = dates[dates.weather_block.isin(BLOCKS)].copy()
    if set(dates.init_time) != transfer:
        raise ValueError("P1-B and staged download disagree about S2 dates")
    cfg = config_for(argparse.Namespace(geos_dir="temp_asm", reference_dir="temp_asm", model_dir="model", device="cuda:0"))
    records = []
    for block, season in zip(BLOCKS, SEASONS, strict=True):
        cohort = dates[dates.weather_block.eq(block)]
        timestamps = pd.date_range(block + "T22:30:00Z", periods=8)
        if (cohort.init_time.tolist() != [t.isoformat().replace("+00:00","Z") for t in timestamps]
                or not cohort.split.eq("train").all() or not cohort.season.eq(season).all()
                or not cohort.batch.eq(48).all() or cohort.path_subset.tolist() != [True] + [False]*7):
            raise ValueError(f"Invalid S2 cohort or path subset: {block}")
        for row, stamp in zip(cohort.itertuples(), timestamps, strict=True):
            forecast = dict(cfg["forecast"], comparison_paths=COMPARISONS if row.path_subset else [])
            schedule = plans(dict(cfg, forecast=forecast))
            actual = {"+".join(map(str,p)): flags for p, flags in schedule.items()}
            expected = {p: (True, bool(row.path_subset and p=="12")) for p in s1.MAIN}
            if row.path_subset:
                expected.update({p: (False, True) for p in s1.EXTRA})
            if actual != expected:
                raise ValueError(f"Unexpected paths at {row.init_time}: {actual}")
            for path, (primary, comparison) in actual.items():
                lead = sum(map(int,path.split("+")))
                valid = stamp + pd.Timedelta(hours=lead)
                if not pd.Timestamp(row.first_target) <= valid <= pd.Timestamp(row.last_target) or str(valid.date()) != row.reference_date:
                    raise ValueError(f"Unexpected target at {row.init_time} / {path}: {valid}")
                records.append(dict(init_time=row.init_time,weather_block=block,season=season,split=row.split,
                                    path=path,lead_hours=lead,primary=primary,comparison=comparison,
                                    valid_time=valid.isoformat().replace("+00:00","Z")))
    records = pd.DataFrame(records)
    dates["expected_records"] = dates.init_time.map(records.groupby("init_time").size())
    status = s1.read_json(run / "status.json") if (run / "status.json").exists() else {}
    for phase in PHASES:
        dates[phase] = dates.init_time.map(lambda t: status.get(t, {}).get(phase, {}).get("state", "unverified"))
    return dates, records


def archive_output(run):
    run = run.resolve()
    protected = [p.resolve() for p in BASE.glob("s[01]*")]
    protected.append((BASE / "staged_download").resolve())
    if run == BASE.resolve() or any(run == p or p in run.parents for p in protected):
        raise ValueError(f"Refusing to write into historical results: {run}")
    out = run / "scientific_analysis"
    if out.is_symlink() or (out.exists() and out.resolve()!=out):
        raise ValueError(f"Refusing redirected audit output: {out}")
    return out


def win_summary(scores):
    return dict(cases=len(scores),wins_both=int(((scores.rmse < scores.persistence_rmse)
                                                & (scores.mae < scores.persistence_mae)).sum()))


def hotspot_sse(e, p, w, valid, fraction):
    ids = np.flatnonzero(valid)
    order = ids[np.argsort(-abs(e.ravel()[ids]),kind="stable")]
    hot = np.zeros(e.size,dtype=bool)
    hot[order[:int(np.ceil(len(ids)*fraction))]]=True
    total=np.sum(w[valid]*e[valid]**2)
    for region,mask in (("hotspot",hot.reshape(e.shape)),("outside",valid & ~hot.reshape(e.shape))):
        a,b = (np.sum(w[mask]*field[mask]**2) for field in (e,p))
        yield dict(region=region,forecast_sse=a,persistence_sse=b,sse_advantage=b-a,
                   forecast_sse_share=a/total if total else np.nan)


def spatial_block(block, timestamps, fields, masks, w, top):
    cube=np.stack(fields)
    average=np.nanmean(np.where(masks,cube,np.nan),axis=0)
    neighbors,pairs=[],[]
    for stamp,e,m in zip(timestamps,fields,masks,strict=True):
        edge=m[:-1] & m[1:]
        ww=((w[:-1]+w[1:])/2)[edge]
        a=e-average
        neighbors.append(dict(weather_block=block,init_time=stamp,raw=s1.corr(e[:-1][edge],e[1:][edge],ww),
                              demeaned=s1.corr(a[:-1][edge],a[1:][edge],ww)))
    hotspots=[top(e,m,.01) for e,m in zip(fields,masks,strict=True)]
    for i,j in combinations(range(len(fields)),2):
        m=masks[i] & masks[j]
        hit=(hotspots[i] & hotspots[j]) & m
        union=(hotspots[i] | hotspots[j]) & m
        pairs.append(dict(weather_block=block,init_a=timestamps[i],init_b=timestamps[j],
                          correlation=s1.corr(fields[i][m],fields[j][m],w[m]),
                          hotspot_iou=w[hit].sum()/w[union].sum() if w[union].sum() else np.nan))
    return neighbors,pairs


def path_order(cohort, metrics, pairs, source):
    rows=[]
    for r in pairs.itertuples():
        if r.variable not in s1.FOCUS or {str(r.a),str(r.b)} != {"3+9","9+3"}:
            continue
        if cohort=="P1-A" and str(r.init_time).startswith("2024-07-26"):
            continue
        v=metrics[(metrics.init_time==r.init_time)&(metrics.variable==r.variable)].set_index("path")
        a,b=v.at["3+9","rmse"],v.at["9+3","rmse"]
        rows.append(dict(cohort=cohort,source=source,init_time=r.init_time,variable=r.variable,rmse_3plus9=a,
                         rmse_9plus3=b,signed_gap=a-b,field_rms=r.discrepancy))
    return rows


def tail_by_block(tails, dates):
    focal=tails[tails.primary & tails.variable.isin(s1.FOCUS) & tails.field.eq("residual")].copy()
    focal["fraction"]=focal.fraction.round(14)
    focal=focal[focal.fraction.isin(s1.FRACTIONS)].drop_duplicates(["init_time","variable","path","fraction"])
    focal=focal.merge(dates[["init_time","weather_block"]],on="init_time",validate="many_to_one")
    grouped=focal.groupby(["weather_block","variable","fraction"]).contribution.agg(["count","mean","min","max"]).reset_index()
    if len(grouped)!=dates.weather_block.nunique()*len(s1.FOCUS)*len(s1.FRACTIONS) or not grouped["count"].eq(64).all():
        raise ValueError("Incomplete focal-variable tail aggregation")
    return grouped


def physical(dataset, row):
    sample = dataset.sample(row.init_time, row.variable, int(row.lead_hours), str(row.path))
    w = s1.weight(sample["latitude"], sample["longitude"])
    ref = sample["reference"].astype(float)
    return ref - sample["forecast"], ref - sample["initial_state"], w, sample["valid_mask"]


def science(dataset, out, dates):
    from metrics import top
    from representation import load_forecast_condition
    values = pd.DataFrame(s1.TABLE["metrics"]).merge(dates[["init_time","weather_block","season"]], on="init_time")
    main = values[values.primary]
    summary, weakness, neighbors, pairs, reader = [], [], [], [], []
    for block, days in dates.groupby("weather_block"):
        scores = main[main.weather_block.eq(block)]
        summary.append(dict(weather_block=block, dates=len(days), **win_summary(scores)))
        for label, cohort in (("weakest", scores), ("weakest_ocsmass", scores[scores.variable.eq("OCSMASS")])):
            row = cohort.loc[cohort.skill.idxmin()]
            e, p, w, valid = physical(dataset,row)
            for fraction in (.001,.01,.05,.10):
                weakness.extend(dict(row.to_dict(),case=label,fraction=fraction,**stats)
                                for stats in hotspot_sse(e,p,w,valid,fraction))
        fields, masks, timestamps = [], [], []
        for stamp in days.init_time:
            sample = dataset.sample(stamp,"AOD",12,"12")
            condition = load_forecast_condition(dataset,stamp,12)
            ref = sample["reference"].astype(float)
            e, p = ref-sample["forecast"],ref-sample["initial_state"]
            mask = sample["valid_mask"]
            assert condition.shape == (54,361,576) and np.isfinite(condition.values).all()
            assert np.isfinite(ref[mask]).all() and np.isfinite(e[mask]).all() and np.isfinite(p[mask]).all()
            assert np.array_equal(e.astype("f4"),sample["residual"])
            reader.append(dict(weather_block=block,init_time=stamp,channels=54,valid_cells=mask.sum(),passed=True))
            w = s1.weight(sample["latitude"],sample["longitude"])
            fields.append(e)
            masks.append(mask)
            timestamps.append(stamp)
        daily_rows, paired_rows = spatial_block(block,timestamps,fields,masks,w,top)
        neighbors.extend(daily_rows)
        pairs.extend(paired_rows)
    tail_summary=tail_by_block(pd.DataFrame(s1.TABLE["tail"]),dates)
    paths = path_order("S2",values,pd.DataFrame(s1.TABLE["paths"]),"metrics.csv + paths.csv")
    s1_paths, s1_metrics = S1 / "paths.csv", S1 / "metrics.csv"
    historical_s1_available = s1_paths.is_file() and s1_metrics.is_file()
    if historical_s1_available:
        paths += path_order("S1",pd.read_csv(s1_metrics,dtype={"path":str}),pd.read_csv(s1_paths),
                            str(S1.relative_to(ROOT)))
    p1a = ROOT / "results/P1A_multi_init_residual_characterization/scientific_audit"
    if (p1a / "paths.csv").is_file() and (p1a / "metrics.csv").is_file():
        pp=pd.read_csv(p1a/"paths.csv")
        mm=pd.read_csv(p1a/"metrics.csv",dtype={"path":str})
        if {"a","b","discrepancy","init_time","variable"}.issubset(pp) and {"init_time","variable","path","rmse"}.issubset(mm):
            paths += path_order("P1-A",mm,pp,str(p1a.relative_to(ROOT)))
    for name, data in (("block_skill",summary),("weak_cases",weakness),("aod12_daily_neighbors",neighbors),
                       ("aod12_day_pairs",pairs),("p2_reader_audit",reader),("tail_by_block",tail_summary),
                       ("path_order",paths)):
        table(out,name,data)
    west=pd.DataFrame(neighbors).groupby("weather_block")[["raw","demeaned"]].agg(["mean","min","max"])
    daily=pd.DataFrame(pairs).groupby("weather_block")[["correlation","hotspot_iou"]].agg(["mean","min","max"])
    directions=pd.DataFrame(paths)
    validation=dataset.select("validation").copy()
    validation["shard_ready"]=validation.init_time.map(dataset.available)
    table(out,"p2_validation_readiness",validation)
    validation_ready=int(validation.shard_ready.sum())
    lines=["# S2 跨块验收与科学复核","","三个新增块均通过数值审计及读取器检查，每块 8 起报、68 路径、816 变量–路径组合。",
           "S1 参考为南北近邻 0.853、去块均值后 0.842、跨日相关均值 0.108。",
           "S1 对应 Top 1% 均值为 AOD 73.9%、DUAOD 81.2%、DUSMC 91.7%。",
           f"与 S1 合并为 32 个训练起报。本运行目录中冻结验证分片就绪 {validation_ready}/{len(validation)}；"
           "另有验证运行时应先按冻结清单合并核验。最终测试集继续留出。",
           "P2 评价包括总体重构、共同 Top 1% SSE、热点 IoU、幅度及符号。本报告不执行选秩。",
           "", "## 持续性与弱例", "",pd.DataFrame(summary).to_string(index=False),"",
           pd.DataFrame(weakness).query("fraction==0.001 and region=='hotspot'")[
               ["weather_block","case","init_time","variable","lead_hours","mae","persistence_mae",
                "rmse","persistence_rmse","skill","forecast_sse_share"]].to_string(index=False),
           "见 weak_cases.csv，同一骨干掩码内外的 SSE 优势定义为持续性减骨干。",
           "S1 弱例技巧为 9 月 5 日 OCSMASS 18 h 的 0.00486 和 9 月 7 日 DUAOD 3 h 的 0.00631。",
           "S1 前一个个例 Top 0.1% SSE 份额为 99.17%。", "",
           "## AOD 12 h 空间与跨日", "",west.to_string(),"",daily.to_string(),"",
           "逐日及全部 28 日对见 aod12_daily_neighbors.csv 和 aod12_day_pairs.csv。去块均值仅作描述。",
           "", "## 尾部误差", "",tail_summary.query("fraction==0.01").to_string(index=False),
           "", "## 路径次序", "",directions.to_string(index=False),
           ("S1 逐值见路径表。" if historical_s1_available else
            "S1 逐值表未同步。历史 S1 审查记录首日三个焦点变量均为 9+3 较准。"),
           "", "有符号差为 RMSE(3+9) − RMSE(9+3)。S1 审查记录 P1-A 新六日各变量均为 3+9 较准。",
           "如 P1-A 原逐值表未同步，P1-A 的逐日绝对误差与差额待补。S0/S1 复跑敏感性见 S1 s0_s1_path_sensitivity.csv。",
           "每季目前一个日历块，同日起报参与多个日对。结论限于这些块。"]
    (out/"S2_scientific_audit.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


SPECS = {
    "residual_statistics": ("metrics", [], ["bias","mae","rmse","std"]),
    "persistence_skill": ("metrics", [], ["persistence_rmse","persistence_mae","skill"]),
    "path_statistics": ("metrics", [], ["bias","mae","rmse","std"]),
    "tail_statistics": ("tail", ["field","fraction"], ["contribution","tail_count"]),
    "spatial_correlation": ("spatial_audit", ["field","direction","band","lag"], ["correlation"]),
    "path_discrepancy": ("paths", ["a","b"], ["discrepancy","relative_discrepancy","correlation"]),
    "negative_statistics": ("negative", ["field"], ["negative_count","negative_ratio","area_negative_ratio","minimum"]),
    "clipping_comparison": ("clipping", ["subset","version"], ["bias","mae","rmse","std","valid"]),
    "condition_correlation": ("condition_audit", ["condition"], ["absolute","signed","squared"]),
    "cross_lead_correlation": ("cross_lead_audit", ["a","b"], ["correlation"]),
}
DIMENSIONAL = {"bias","rmse","mae","std","persistence_rmse","persistence_mae","discrepancy","minimum"}


def reconcile(archive, original, independent, keys, columns):
    errors, metrics = [], []
    a,b = original[keys+columns].copy(),independent[keys+columns].copy()
    if "fraction" in keys:
        # Only distinct floating representations of a tail node may share its rounded key.
        for frame in (a,b):
            frame["_fraction_raw"] = frame.fraction
            frame["fraction"] = frame.fraction.round(14)
    for label,frame in (("original",a),("independent",b)):
        aliases=set()
        for key, group in frame[frame.duplicated(keys,keep=False)].groupby(keys,dropna=False):
            if ("fraction" in keys and group._fraction_raw.is_unique
                    and group[columns].drop_duplicates().shape[0]==1):
                aliases.update(group.index)
            else:
                errors.append(dict(archive=archive,issue=f"duplicate_{label}",key=";".join(map(str,key))))
        if label=="independent" and aliases:
            b=b.drop_duplicates(keys)
    left=a[keys].drop_duplicates()
    right=b[keys].drop_duplicates()
    mapping=left.merge(right,on=keys,how="outer",indicator=True)
    for _,row in mapping[mapping._merge.ne("both")].iterrows():
        errors.append(dict(archive=archive,issue=str(row._merge),key=";".join(str(row[k]) for k in keys)))
    counts=dict(archive=archive,original_rows=len(original),independent_rows=len(independent),
                matched_keys=int(mapping._merge.eq("both").sum()),
                original_only=int(mapping._merge.eq("left_only").sum()),
                independent_only=int(mapping._merge.eq("right_only").sum()),
                original_duplicate_keys=sum(e["issue"]=="duplicate_original" for e in errors),
                independent_duplicate_keys=sum(e["issue"]=="duplicate_independent" for e in errors))
    if counts["original_duplicate_keys"] or counts["independent_duplicate_keys"]:
        return counts,metrics,errors
    m=a.merge(b,on=keys,suffixes=("_original","_audit"),validate="many_to_one")
    channel=m.variable.replace({"AOD":"TOTEXTTAU","DUAOD":"DUEXTTAU","DUSMC":"DUSMASS"})
    for col in columns:
        before,after=pd.to_numeric(m[col+"_original"]),pd.to_numeric(m[col+"_audit"])
        absdiff=(before-after).abs()
        relative=absdiff/np.maximum(abs(before),abs(after)).replace(0,np.nan)
        both_nan=before.isna()&after.isna()
        finite=np.isfinite(before)&np.isfinite(after)
        floor=channel.map(s1.NORM["std"])*1e-7 if col in DIMENSIONAL else 1e-7
        passed=both_nan|(finite & (absdiff<=floor+1e-6*abs(before)))
        i=absdiff.where(finite).idxmax() if finite.any() else None
        rowkey=lambda index: ";".join(str(m.at[index,k]) for k in keys)
        metrics.append(dict(archive=archive,metric=col,rows=len(m),finite=int(finite.sum()),both_nan=int(both_nan.sum()),
                            outside=int((~passed).sum()),max_abs=absdiff.where(finite).max(),max_rel=relative.where(finite).max(),
                            key_at_max=rowkey(i) if i is not None else "",
                            original_at_max=before.at[i] if i is not None else np.nan,
                            audit_at_max=after.at[i] if i is not None else np.nan))
        for i in m.index[~passed]:
            errors.append(dict(archive=archive,issue="outside",metric=col,key=rowkey(i),
                               original=before.at[i],audit=after.at[i]))
    return counts,metrics,errors


def agreement(days, out):
    checks, metrics, errors = [], [], []
    for archive,(name,more,columns) in SPECS.items():
        keys=["init_time","variable",*([] if "a" in more else ["path"]),*more]
        comparable=[day for day in days if archive not in {"path_statistics","path_discrepancy"}
                    or day.name[:8] in {block.replace("-","") for block in BLOCKS}]
        paths=[day/"statistics"/f"{archive}.csv" for day in comparable]
        present=[pd.read_csv(p,dtype={"path":str,"a":str,"b":str},float_precision="round_trip") for p in paths if p.is_file()]
        errors.extend(dict(archive=archive,issue="missing_file",key=str(p)) for p in paths if not p.is_file())
        original=pd.concat(present,ignore_index=True) if present else pd.DataFrame(columns=keys+columns)
        independent=pd.DataFrame(s1.TABLE[name])
        if archive=="path_statistics":
            independent=independent[independent.comparison]
        check,values,issues=reconcile(archive,original,independent,keys,columns)
        checks.append(check)
        metrics.extend(values)
        errors.extend(issues)
    table(out,"agreement_keys",checks)
    table(out,"agreement",metrics)
    table(out,"disagreements",pd.DataFrame(errors,columns=["archive","issue","metric","key","original","audit"]))
    if errors:
        raise ValueError(f"{len(errors)} statistics issues; see {out/'disagreements.csv'}")
    return sum(row["rows"] for row in metrics)


def audit(args, dates, records, out):
    run=args.run
    states=s1.read_json(run/"status.json")
    cfg=yaml.safe_load((run/"config_snapshot.yaml").read_text(encoding="utf-8"))
    hashes=s1.read_json(run/"file_hashes.json")
    val={x["init_time"]:x for x in s1.read_json(run/"p1b_data_validation.json")["initializations"]}
    sources=pd.read_csv(run/"p1b_data_manifest.csv").query("availability=='present' and validation_status=='passed'")
    sources=sources[sources.init_time.isin(dates.init_time)].copy()
    sources["forecast_signature_sha256"]=sources.file_path.map(lambda p:hashes.get(p,{}).get("sha256",""))
    if args.transfer_manifest:
        verified=pd.read_csv(args.transfer_manifest).query("verification_status=='verified'")
        sources=sources.merge(verified[["local_path","sha256","verified_mtime_ns"]],how="left",
                              left_on="file_path",right_on="local_path",validate="many_to_one")
    table(out,"sources",sources)
    dataset=Dataset(run)
    chosen=dataset.select("train",times=dates.init_time).set_index("init_time").sort_index()
    fields=["weather_block","season","path_subset"]
    if not chosen[fields].equals(dates.set_index("init_time").sort_index()[fields]):
        raise ValueError(f"Archived split differs from S2 plan: {run/'p1b_split_manifest.csv'}")
    days, failures = [], []
    s1.TABLE.clear()
    for row in dates.itertuples():
        folder=dataset.folder(row.init_time)
        try:
            print("Auditing",row.init_time,flush=True)
            for phase in PHASES:
                entry=states.get(row.init_time,{}).get(phase,{})
                if entry.get("state")!="complete":
                    raise ValueError(f"{phase}: {entry.get('state','missing')} {entry.get('error','')}")
            if val.get(row.init_time,{}).get("status")!="passed":
                raise ValueError("Source validation missing or unsuccessful")
            s1.day_audit(folder,row,states,sources,val,hashes,cfg)
            days.append(folder)
        except Exception as exc:
            location=traceback.extract_tb(exc.__traceback__)[-1]
            failures.append(dict(init_time=row.init_time,folder=str(folder),
                                 reason=f"{type(exc).__name__}: {exc or location.line}",
                                 location=f"{location.filename}:{location.lineno}"))
    table(out,"shard_failures",pd.DataFrame(failures,columns=["init_time","folder","reason","location"]))
    if failures:
        raise ValueError(f"{len(failures)} failed sharded audits: {out/'shard_failures.csv'}")
    actual=pd.DataFrame(s1.TABLE["records"])
    keys=["init_time","path","valid_time","lead_hours","primary","comparison"]
    if not actual[keys].sort_values(keys).reset_index(drop=True).equals(
            records[keys].sort_values(keys).reset_index(drop=True)):
        raise ValueError("Archived individual path records differ from the S2 plan")
    if len(s1.TABLE["metrics"])!=len(records)*12:
        raise ValueError("Missing variable–prediction combinations")
    for name,data in s1.TABLE.items():
        table(out,name,data)
    count=agreement(days,out)
    science(dataset,out,dates)
    inventory = pd.DataFrame(s1.TABLE["inventory"]).groupby("block").agg(
        forecast_complete=("init_time","size"),records=("records","sum"),main=("main","sum")).reset_index()
    readers=pd.read_csv(out/"p2_reader_audit.csv").groupby("weather_block").passed.sum()
    inventory["build_complete"]=inventory["forecast_complete"]
    inventory["analyze_complete"]=inventory["forecast_complete"]
    inventory["extra"]=inventory.records-inventory.main
    inventory["variable_combinations"]=12*inventory.records
    inventory["reader_passed"]=inventory.block.map(readers)
    table(out,"block_acceptance",inventory)
    return dict(state="passed",init_count=len(days),record_count=len(records),
                variable_combinations=len(s1.TABLE["metrics"]),metric_comparisons=count,
                blocks=inventory.to_dict("records"))


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("phase",choices=("plan","audit"))
    arg.add_argument("--run",type=Path,default=BASE/"s2_three_blocks")
    arg.add_argument("--candidates",type=Path,default=CANDIDATES)
    arg.add_argument("--block",choices=BLOCKS)
    arg.add_argument("--format",choices=("summary","init"),default="summary")
    arg.add_argument("--transfer-manifest",type=Path)
    args=arg.parse_args()
    args.run=args.run.resolve()
    dates, records=sequence(args.run,args.candidates)
    if args.phase=="plan":
        if args.block:
            dates=dates[dates.weather_block.eq(args.block)]
            records=records[records.weather_block.eq(args.block)]
        if args.format=="init":
            print("\n".join(dates.init_time))
        else:
            result=records.groupby("weather_block").agg(dates=("init_time","nunique"),main=("primary","sum"),paths=("path","size"))
            result["extra"]=result.paths-result.main
            result["variable_combinations"]=12*result.paths
            print(result.to_string())
        return
    if args.block or args.format!="summary":
        arg.error("Audit checks all three S2 blocks")
    out=archive_output(args.run)
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/"audit_status.json"
    receipt.write_text(json.dumps({"state":"running"}),encoding="utf-8")
    try:
        table(out,"s2_run_manifest",dates)
        table(out,"s2_record_plan",records)
        sys.path.insert(0,str(ROOT/"score_research/experiments/P2_latent_residual_reconstruction"))
        result=audit(args,dates,records,out)
    except Exception as exc:
        receipt.write_text(json.dumps({"state":"failed","error":str(exc)},ensure_ascii=False,indent=2),encoding="utf-8")
        arg.exit(1,f"S2 audit failed: {exc}\n")
    receipt.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
