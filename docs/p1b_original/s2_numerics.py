"""Independent field recomputation from the S1 audit, packaged for S2 deployment."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import skew, kurtosis


REPO = Path(__file__).resolve().parents[2]
TABLE = defaultdict(list)
LEADS = list(range(3, 25, 3))
MAIN = ("3", "6", "9", "12", "12+3", "12+6", "12+9", "12+12")
EXTRA = ("3+3+3+3", "3+9", "6+6", "9+3")
FOCUS = ("AOD", "DUAOD", "DUSMC")
FRACTIONS = (.001, .01, .05, .1)
CURVE = sorted({*FRACTIONS, *np.geomspace(.0001, 1, 21)})
LAGS = (1, 2, 4, 8, 16, 32)
NORM = pd.read_csv(REPO/"merra_norm.csv", index_col="index")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(table, key=None, **values):
    TABLE[table].append({**(key or {}), **values})


def weight(lat, lon):
    return np.broadcast_to(np.where(abs(lat)==90, 0, np.cos(np.deg2rad(lat)))[:,None],
                           (len(lat), len(lon)))


def avg(x, w):
    return (x*w).sum(dtype=float)/w.sum(dtype=float)


def corr(x, y, w):
    a, b = x-avg(x,w), y-avg(y,w)
    denom = np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))
    return float(np.clip(np.sum(w*a*b)/denom,-1,1)) if denom else np.nan


def moments(x, w):
    bias = avg(x,w)
    return dict(bias=bias, mae=avg(abs(x),w), rmse=np.sqrt(avg(x*x,w)),
                std=np.sqrt(avg((x-bias)**2,w)))


def spatial(e, w):
    for lag in LAGS:
        shifted = np.roll(e,-lag,axis=1)
        for lo,hi in zip(range(-90,90,30),range(-60,120,30),strict=True):
            low,high=(lo+90)*2,(hi+90)*2+int(hi==90)
            yield dict(direction="east-west",band=f"{lo} to {hi}",lag=lag,
                       correlation=corr(e[low:high],shifted[low:high],w[low:high]))
        wn=(w[:-lag]+w[lag:])*0.5
        yield dict(direction="north-south",band="global",lag=lag,correlation=corr(e[:-lag],e[lag:],wn))


def ordered_sse(e,w):
    order=np.argsort(-abs(e).ravel(),kind="stable")
    power=(w*e**2).ravel()
    return order,np.r_[0,np.cumsum(power[order],dtype=float)]


def day_audit(folder, info, states, sources, validation, hashes, cfg):
    day=info.init_time
    status=read_json(folder/"status.json")
    metadata=read_json(folder/"metadata.json")
    assert states[day]==status
    for phase in ("forecast","build","analyze"):
        stage=status[phase]
        assert stage["state"]=="complete"
        for item in stage["artifacts"]:
            local=folder/item["path"].split(folder.name+"/")[1]
            assert local.stat().st_size==item["bytes"],local
    calls=read_json(folder/"model_calls.json")
    call_counts=Counter(row["mode"] for row in calls)
    for row in calls:
        h=sum(map(int,row["prefix"].split("+")))
        assert pd.Timestamp(row["target_time"])==pd.Timestamp(day)+pd.Timedelta(hours=h)
        assert pd.Timestamp(row["source_time"])==pd.Timestamp(day)+pd.Timedelta(hours=h-row["model_hours"])
        assert row["init_time"]==day
    expected=set(MAIN)|set(EXTRA if info.path_subset else ())
    stamp=np.datetime64(day.removesuffix("Z"),"ns")
    source_rows=sources.loc[sources.init_time==day]
    assert len(source_rows)==4 and source_rows.validation_status.eq("passed").all()
    paths=source_rows.set_index("product").file_path.to_dict()
    checks=metadata["signature"]["files"]
    for row in checks:
        assert row==hashes[row["path"]] and len(row["sha256"])==64
    geos={row["path"] for row in checks if Path(row["path"]).name.startswith("GEOS.fp.asm.")}
    assert geos=={p for prod,p in paths.items() if prod!="M2T1NXAER"}
    val=validation[day]
    assert val["status"]=="passed" and val["shape"]==[54,361,576] and val["nonfinite_initial"]==0
    sf=folder/"data/forecasts.nc"
    sr=folder/"residuals.nc"
    with (xr.open_dataset(sf,decode_timedelta=False) as f,
          xr.open_dataset(sr,decode_timedelta=False) as r):
        assert f.init_time.values[0]==r.init_time.values==stamp
        for k in ("path","lead_time","latitude","longitude","valid_time","initial_index","primary","comparison"):
            assert np.array_equal(f[k].values,r[k].values),k
        lat,lon=r.latitude.values,r.longitude.values
        assert np.allclose(lat,np.arange(361)*.5-90,rtol=0,atol=1e-6)
        assert np.allclose(lon,np.arange(576)*.625-180,rtol=0,atol=1e-6)
        assert f.variable.values.tolist()==NORM.index.to_list()
        assert f.attrs["forecast_fingerprint"]==metadata["fingerprint"]==status["forecast"]["key"]
        assert r.attrs["residual_sign"]=="reference - forecast"
        assert f.attrs["initial_precision"]==r.attrs["initial_precision"]=="fp16_roundtrip"
        assert f.attrs["state_transfer"]==r.attrs["state_transfer"]=="full normalized model output without clipping or quantization"
        model=r.model_variable.values.tolist()
        names=r.variable.values.tolist()
        assert len(names)==12 and set(names)==set(cfg["variables"])
        for j,name in enumerate(names):
            assert model[j]==cfg["variables"][name]["model"]
            assert r.reference_variable.values[j]==cfg["variables"][name]["reference"]
            assert f.sel(variable=model[j]).unit.item()==r.unit.values[j]
        sel=[NORM.index.get_loc(x) for x in model]
        init=f.initial_state.values[0]
        assert init.dtype==np.float32 and np.isfinite(init).all()
        labels=r.path.values.tolist()
        lead=r.lead_time.values
        assert set(labels)==expected and len(labels)==len(expected)
        assert tuple(r.path.values[r.primary.values.astype(bool)])==MAIN
        assert set(r.path.values[r.comparison.values.astype(bool)])==(set(EXTRA)|{"12"} if info.path_subset else set())
        assert np.all(f.initial_index.values==0)
        assert np.array_equal(lead,[sum(map(int,p.split("+"))) for p in labels])
        assert np.array_equal(r.valid_time.values,stamp+lead.astype("timedelta64[h]"))
        ix=r.reference_index_for_record.values
        assert np.array_equal(r.reference_time.values[ix],r.valid_time.values)
        assert len(r.reference_time)==8
        assert set(r.reference_file.values)=={paths["M2T1NXAER"]}
        assert Path(paths["M2T1NXAER"]).name==info.M2T1NXAER_expected
        assert {item["path"] for item in json.loads(r.attrs["build_provenance"])["references"]}=={paths["M2T1NXAER"]}
        assert [str(pd.Timestamp(t).isoformat())+"Z" for t in r.reference_time.values]==[q["valid_time"] for q in val["references"]]
        w=weight(lat,lon)
        cache=folder/"cache"/metadata["fingerprint"]/folder.name
        all_prefixes={p.stem for p in cache.glob("*.npy")}
        assert all_prefixes=={row["prefix"] for row in calls}
        full_forecasts=f.forecast.values
        assert full_forecasts.dtype==np.float32 and np.isfinite(full_forecasts).all()
        for p in sorted(all_prefixes):
            z=np.load(cache/f"{p}.npy",mmap_mode="r",allow_pickle=False)
            assert z.dtype==np.float32 and z.shape==init.shape and np.isfinite(z).all()
            if p in labels:
                physical=(z.astype(float)*NORM["std"].values[:,None,None]+NORM["mean"].values[:,None,None]).astype("f4")
                assert np.array_equal(physical,full_forecasts[labels.index(p)])
        forecasts=full_forecasts[:,sel]
        ref=r.reference.values
        residual,persistence=r.residual.values,r.persistence_residual.values
        mask=r.valid_mask.values
        assert mask.dtype==np.uint8 and np.all(mask==1) and np.isfinite(ref).all()
        assert residual.dtype==persistence.dtype==ref.dtype==np.float32
        emit("inventory",dict(init_time=day),block=info.weather_block,split=info.split,season=info.season,
             records=len(labels),main=8,path_comparison=int(r.comparison.values.sum()),references=8,
             variables=12,state_channels=54,valid_cells=int(mask.sum()),invalid_cells=int((mask==0).sum()),
             forecast_seconds=status["forecast"]["seconds"],build_seconds=status["build"]["seconds"],
             analyze_seconds=status["analyze"]["seconds"],prefixes=len(all_prefixes),
             forward=call_counts["forward"],disk=call_counts["disk"],memory=call_counts["memory"],
             main_bytes=sf.stat().st_size+sr.stat().st_size,
             cache_bytes=sum(p.stat().st_size for p in cache.glob("*.npy")),gpu=metadata["execution"]["gpu"])
        for i,label in enumerate(labels):
            emit("records",dict(init_time=day),valid_time=str(pd.Timestamp(r.valid_time.values[i]).isoformat())+"Z",
                 lead_hours=int(lead[i]),path=label,primary=bool(r.primary.values[i]),
                 comparison=bool(r.comparison.values[i]),forecast_sha256=sha256(full_forecasts[i].tobytes()).hexdigest())
            for j,name in enumerate(names):
                key=dict(init_time=day,variable=name,unit=r.unit.values[j],lead_hours=int(lead[i]),path=label,
                         primary=bool(r.primary.values[i]),comparison=bool(r.comparison.values[i]))
                x,y=forecasts[i,j].astype(float),ref[ix[i],j].astype(float)
                e,p=y-x,y-init[sel[j]].astype(float)
                re,pe=residual[i,j],persistence[i,j]
                assert np.array_equal(e.astype("f4"),re) and np.array_equal(p.astype("f4"),pe)
                delta=abs(e-re)
                magnitude=np.maximum(abs(x),abs(y))
                relative=np.divide(delta,magnitude,out=np.zeros_like(delta),where=magnitude>0)
                emit("identity",key,max_abs=delta.max(),max_relative=relative.max(),persistence_abs=abs(p-pe).max())
                stats, ps, rs = moments(e,w), moments(p,w), moments(y,w)
                norm=NORM.loc[model[j],"std"]
                rmse_ok=ps["rmse"]>norm*1e-8
                mae_ok=ps["mae"]>norm*1e-8
                quant=dict(zip(("p1","p5","p25","median","p75","p95","p99"),np.percentile(e,[1,5,25,50,75,95,99]),strict=True))
                emit("metrics",key,**stats,**quant,skewness=skew(e.ravel()),excess_kurtosis=kurtosis(e.ravel()),
                     positive=(e>0).mean(),negative=(e<0).mean(),positive_area=avg(e>0,w),negative_area=avg(e<0,w),
                     abs_q95=np.quantile(abs(e),.95),abs_q99=np.quantile(abs(e),.99),abs_q999=np.quantile(abs(e),.999),
                     reference_mean=rs["bias"],reference_rms=rs["rmse"],reference_std=rs["std"],
                     persistence_rmse=ps["rmse"],persistence_mae=ps["mae"],
                     skill=1-stats["rmse"]/ps["rmse"] if rmse_ok else np.nan,
                     mae_skill=1-stats["mae"]/ps["mae"] if mae_ok else np.nan,
                     rmse_over_reference_rms=stats["rmse"]/rs["rmse"],rmse_over_model_std=stats["rmse"]/norm)
                for field,array in (("forecast",x),("reference",y)):
                    n=array<0
                    amp=-array[n]
                    quantiles=np.percentile(amp,[5,25,50,75,95,99]) if len(amp) else [np.nan]*6
                    emit("negative",key,field=field,negative_ratio=n.mean(),area_negative_ratio=avg(n,w),
                         negative_count=n.sum(),minimum=array.min(),magnitude_mean=amp.mean() if len(amp) else np.nan,
                         **dict(zip((f"magnitude_p{k}" for k in (5,25,50,75,95,99)),quantiles,strict=True)))
                select=x<0
                for subset,mask_c in (("all",np.ones(x.shape,bool)),("original_negative",select)):
                    wc=w[mask_c]
                    for version,err in (("raw",e),("clipped",y-np.maximum(x,0))):
                        v=err[mask_c]
                        cs=moments(v,wc) if wc.sum() else dict(bias=np.nan,mae=np.nan,rmse=np.nan,std=np.nan)
                        emit("clipping",key,subset=subset,version=version,valid=mask_c.sum(),**cs,
                             abs_q99=np.quantile(abs(v),.99) if len(v) else np.nan,
                             abs_max=abs(v).max() if len(v) else np.nan)
                for label_c,data in (("forecast",x),("initial_state",init[sel[j]].astype(float))):
                    emit("condition_audit",key,condition=label_c,signed=corr(data,e,w),absolute=corr(data,abs(e),w),
                         squared=corr(data,e**2,w))
                for tag,field in (("reference",y),("persistence_residual",p),("residual",e)):
                    order,sse=ordered_sse(field,w)
                    for frac in CURVE:
                        n=int(np.ceil(frac*len(order)))
                        emit("tail",key,field=tag,fraction=frac,tail_count=n,contribution=sse[n]/sse[-1])
                    if key["primary"]:
                        for result in spatial(field,w):
                            emit("spatial_audit",key,field=tag,**result)
        for selection, name in ((r.primary.values,"cross_lead_audit"),(r.comparison.values,"paths")):
            for a,b in combinations(np.flatnonzero(selection),2):
                for j,var in enumerate(names):
                    ap,bp=forecasts[a,j].astype(float),forecasts[b,j].astype(float)
                    ea,eb=ref[ix[a],j].astype(float)-ap,ref[ix[b],j].astype(float)-bp
                    key=dict(init_time=day,variable=var,unit=r.unit.values[j],a=labels[a],b=labels[b],
                             lead_a=int(lead[a]),lead_b=int(lead[b]))
                    if name=="cross_lead_audit":
                        emit(name,key,correlation=corr(ea,eb,w))
                        continue
                    da=ap-bp
                    assert ix[a]==ix[b]
                    err=abs(residual[a,j].astype(float)-residual[b,j].astype(float)+da)
                    scale=np.maximum.reduce([abs(ap),abs(bp),abs(ref[ix[a],j])])
                    gap=np.sqrt(avg(da*da,w))
                    order,sse=ordered_sse(ea,w)
                    n=int(np.ceil(.01*ea.size))
                    hotspot=np.zeros(ea.size,bool); hotspot[order[:n]]=True
                    hotspot=hotspot.reshape(ea.shape)
                    peak=np.unravel_index(np.argmax(abs(da)),da.shape)
                    emit(name,key,correlation=corr(ap,bp,w),discrepancy=gap,
                         relative_discrepancy=gap/(.5*(np.sqrt(avg(ea**2,w))+np.sqrt(avg(eb**2,w)))),
                         identity_abs=err.max(),identity_relative=np.divide(err,scale,out=np.zeros_like(err),where=scale>0).max(),
                         gap_rms_in_a_hotspot=np.sqrt(avg(da[hotspot]**2,w[hotspot])),
                         gap_rms_outside_a_hotspot=np.sqrt(avg(da[~hotspot]**2,w[~hotspot])),
                         peak_lat=lat[peak[0]],peak_lon=lon[peak[1]])

