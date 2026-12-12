"""Read-only S1 regression and isolated S2 planning/diagnostic checks."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import s2_audit as audit

sys.path.insert(0,str(audit.ROOT/"score_research/experiments/P2_latent_residual_reconstruction"))
from metrics import top


class S2Tests(unittest.TestCase):
    def test_plan_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)/"s2"
            dates,records=audit.sequence(run)
            self.assertEqual(len(dates),24)
            self.assertEqual(len(records),204)
            self.assertEqual(int(records.primary.sum()),192)
            self.assertEqual(len(records)*12,2448)
            self.assertEqual(records.valid_time.nunique(),192)
            for block in audit.BLOCKS:
                first=records[(records.weather_block==block)&records.init_time.str.startswith(block)]
                direct=first[first.path.eq("12")]
                self.assertEqual(len(direct),1)
                self.assertTrue(direct.primary.item() and direct.comparison.item())
                self.assertEqual(first[first.comparison].valid_time.nunique(),1)
                self.assertEqual(set(first[~first.primary].path),set(audit.s1.EXTRA))
            proc=subprocess.run([sys.executable,"-B",str(Path(audit.__file__)), "plan","--run",str(run),
                                 "--block","2025-03-02","--format","init"],capture_output=True,text=True,check=True)
            self.assertEqual(proc.stdout.splitlines(),dates[dates.weather_block.eq("2025-03-02")].init_time.tolist())
            self.assertFalse(run.exists())
            with self.assertRaises(ValueError):
                audit.archive_output(audit.S1.parent)
            with self.assertRaises(ValueError):
                audit.archive_output(audit.S1.parent/"nested")

    def test_block_download_dry_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            subprocess.run([sys.executable,"-B","p1b_original.py","--stage","S2","--block","2025-03-02",
                                 "--dry-run","--manifest-dir",str(path/"manifest"),"--data-dir",str(path/"data")],
                                capture_output=True,text=True,check=True)
            manifest=pd.read_csv(path/"manifest/s2_2025-03-02_files.csv")
            self.assertEqual(len(manifest),32)
            self.assertTrue(manifest.local_status.eq("missing").all())
            self.assertFalse((path/"data").exists())

    def test_scoped_inspect_without_data(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            date="2025-06-02T22:30:00Z"
            subprocess.run([sys.executable,"-B",
                            "score_research/experiments/P1B_multiseason_residual_dataset/run_p1b.py",
                            "inspect","--run",str(path/"run"),"--candidates",str(audit.CANDIDATES),
                            "--batch","48","--init",date,"--inspect-selected",
                            "--geos-dir",str(path/"raw"),"--reference-dir",str(path/"raw")],
                           capture_output=True,text=True,check=True)
            manifest=pd.read_csv(path/"run/p1b_data_manifest.csv")
            self.assertEqual(set(manifest.init_time),{date})
            self.assertEqual(len(manifest),4)
            self.assertTrue(manifest.availability.eq("missing").all())
            report=json.loads((path/"run/p1b_data_validation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["runnable_dates"],0)

    def test_s1_known_values(self):
        metrics=pd.read_csv(audit.S1/"metrics.csv",dtype={"path":str})
        paths=pd.read_csv(audit.S1/"paths.csv",dtype={"a":str,"b":str})
        self.assertEqual(audit.win_summary(metrics[metrics.primary]),dict(cases=768,wins_both=768))
        order=pd.DataFrame(audit.path_order("S1",metrics,paths,"S1 fixture"))
        self.assertEqual(len(order),3)
        self.assertGreater(order[order.variable.eq("AOD")].signed_gap.item(),0)
        self.assertLess(metrics[metrics.primary].skill.min(),.005)
        dates=pd.DataFrame({"init_time":metrics.init_time.unique(),"weather_block":"2024-09-02"})
        tail=audit.tail_by_block(pd.read_csv(audit.S1/"tail.csv",dtype={"path":str}),dates)
        self.assertEqual(len(tail),12)
        for variable,expected in (("AOD",.739),("DUAOD",.812),("DUSMC",.917)):
            value=tail.query("variable==@variable and fraction==.01")["mean"].item()
            self.assertAlmostEqual(value,expected,places=3)

    def test_s1_all_archived_metric_comparisons(self):
        days=sorted((audit.S1.parent/"per_init").iterdir())
        total=0
        for archive,(name,extra,columns) in audit.SPECS.items():
            keys=["init_time","variable",*([] if "a" in extra else ["path"]),*extra]
            independent=pd.read_csv(audit.S1/f"{name}.csv",dtype={"path":str,"a":str,"b":str},float_precision="round_trip")
            if archive=="path_statistics":
                independent=independent[independent.comparison]
            original=pd.concat([pd.read_csv(path,dtype={"path":str,"a":str,"b":str},float_precision="round_trip")
                                for day in days if (path:=day/"statistics"/f"{archive}.csv").exists()],ignore_index=True)
            _,measures,issues=audit.reconcile(archive,original,independent,keys,columns)
            self.assertEqual(issues,[],archive)
            total+=sum(row["rows"] for row in measures)
        self.assertEqual(total,246120)  # Historical fixture only.

    def test_sse_and_spatial(self):
        fields=[np.arange(20,dtype=float).reshape(4,5)*(i+1) for i in range(8)]
        w=np.ones((4,5))
        mask=np.ones(w.shape,dtype=bool)
        result=list(audit.hotspot_sse(fields[0],fields[0]/2,w,mask,.05))
        self.assertEqual(result[0]["forecast_sse"],19**2)
        self.assertAlmostEqual(sum(x["sse_advantage"] for x in result),-.75*np.sum(fields[0]**2))
        daily,pairs=audit.spatial_block("demo",list(range(8)),fields,[mask]*8,w,top)
        self.assertEqual((len(daily),len(pairs)),(8,28))
        self.assertTrue(all(np.isclose(x["correlation"],1) and x["hotspot_iou"]==1 for x in pairs))
        self.assertTrue(all(np.isclose(x["raw"],1) and np.isclose(x["demeaned"],1) for x in daily))

    def test_bad_agreement(self):
        keys=["init_time","variable","path"]
        common=dict(init_time="2025-03-02T22:30:00Z",variable="AOD")
        a=pd.DataFrame([dict(common,path="3",rmse=np.nan),dict(common,path="6",rmse=1),dict(common,path="9",rmse=2)])
        b=pd.DataFrame([dict(common,path="3",rmse=np.nan),dict(common,path="6",rmse=1.1),dict(common,path="12",rmse=2)])
        counts,rows,errors=audit.reconcile("toy",a,b,keys,["rmse"])
        self.assertEqual((counts["matched_keys"],counts["original_only"],counts["independent_only"]),(2,1,1))
        self.assertEqual((rows[0]["both_nan"],rows[0]["outside"]),(1,1))
        self.assertTrue(rows[0]["key_at_max"].endswith(";6"))
        self.assertEqual({e["issue"] for e in errors},{"left_only","right_only","outside"})
        counts,_,_=audit.reconcile("toy",pd.concat([a,a.iloc[[0]]],ignore_index=True),b,keys,["rmse"])
        self.assertEqual(counts["original_duplicate_keys"],1)


if __name__=="__main__":
    unittest.main()
