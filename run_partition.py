import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from ingest import put


def main():
    key=os.environ["PARTITION"]
    with (Path("/tmp")/os.environ["PLAN_ASSET"]).open() as f:
        job=json.load(f)[key]
    mode=job["mode"]
    from datetime import datetime,timezone
    deadline=datetime(2026,12,2,20,55 if mode in ("reduce","transfer","attach") else 30,tzinfo=timezone.utc)
    remaining=int((deadline-datetime.now(timezone.utc)).total_seconds())
    if remaining<=0: raise SystemExit("study's registered UTC cutoff has passed")
    signal.alarm(remaining)
    if mode=="stage":
        from study_stage import prepare
        prepare(job)
    elif mode=="matrix":
        if job.get("stage_slot"):
            from study_stage import promote_or_publish
            promote_or_publish(job)
        else:
            from matrix import publish
            publish(job)
    elif mode in ("cost","h3","carry"):
        if mode=="cost":
            from study_costs import run_from_plan
        elif mode=="carry":
            from study_funding_bound import run_from_plan
        else:
            from study_h3 import run_from_plan
        out=Path("scratch/diagnostics");out.mkdir(parents=True,exist_ok=True)
        result=run_from_plan(job,out)
        for path in sorted(out.iterdir()):
            if path.is_file() and path.suffix in (".csv",".parquet"):put(job["tag"],[path])
        receipt=out/"diagnostic_complete.json"
        receipt.write_text(json.dumps({"mode":mode,"inputs":job["inputs"],"metrics":result},default=str))
        put(job["tag"],[receipt])
    elif mode=="score":
        from score_job import score
        score(job)
    elif mode=="pit":
        from pit_followup import run_followup
        outputs=run_followup(job,Path("scratch/proofs"))
        put("events-"+job["version"]+"-"+job["symbol"],list(outputs))
    elif mode=="transfer":
        from transfer_study import run_transfer
        out=Path("scratch/transfer");out.mkdir(parents=True,exist_ok=True)
        def claim(j):
            d=dict(symbol=j["symbol"],freeze_id=j["freeze_id"],opened=True)
            path=out/(j["symbol"]+".opened.json");path.write_text(json.dumps(d))
            subprocess.run(["gh","release","upload","study-transfer-claims",str(path)],check=True)
            return d
        outputs=run_transfer(job,out,claim)
        put("study-transfer-evidence",list(outputs))
    elif mode=="attach":
        from transfer_study import attach_transfer
        root=Path("training");root.mkdir(exist_ok=True)
        for n in ("FEATURE_REGISTRY.csv","REVERSAL_ATLAS_TOP.csv","REVERSAL_ATLAS_FULL.parquet"):
            subprocess.run(["gh","release","download",job["frozen_tag"],"--pattern",n,"--dir",str(root)],check=True)
        dest=Path("attached")
        ans=attach_transfer(root,job["transfer_plan"],job["descriptors"],dest)
        for p in dest.glob("*"):
            if p.is_file(): put("atlas-transfer",[p])
        receipt=dest/"attachment_complete.json";receipt.write_text(json.dumps(ans,default=str))
        put("atlas-transfer",[receipt])
    elif mode=="reduce":
        path=Path("reduction_plan.json")
        path.write_text(json.dumps(job))
        root=Path("results")
        subprocess.run([sys.executable,"reduce_study.py","--plan",str(path),"--out",str(root)],check=True)
        if (root/"PIT_FOLLOWUP.csv").exists():
            from pit_followup import plan_followup
            follow=plan_followup(root,job,attempt=job.get("proof_attempt",0))
            (root/"PIT_FOLLOWUP_JOBS.json").write_text(json.dumps(follow))
        from transfer_study import plan_transfer
        planned=plan_transfer(root,dict(job,training_frozen=job.get("night_complete",False)),job.get("transfer_sources",[]))
        (root/"TRANSFER_PLAN.json").write_text(json.dumps(planned))
        for file in sorted(root.glob("*")):
            if file.is_file() and file.suffix in (".csv",".parquet",".md",".json"):
                put(job["tag"],[file])
        if (root/"REVERSAL_ATLAS_TOP.csv").exists() and job.get("charts"):
            import charts_study
            if hasattr(charts_study,"run_from_plan"):
                charts_study.run_from_plan(dict(job,shards=job.get("chart_shards",job["shards"])),root)
                import shutil
                if (root/"charts").is_dir():
                    pack=Path(shutil.make_archive("charts","zip",root,"charts"))
                    put(job["tag"],[pack])
        done=root/"reduction_complete.json"
        done.write_text(json.dumps({"inputs":len(job["shards"]),"tag":job["tag"]}))
        put(job["tag"],[done])
        if (job.get("make_projection") or job["tag"]=="atlas-night-final") and (root/"REVERSAL_ATLAS_FULL.parquet").is_file():
            remaining=(deadline-datetime.now(timezone.utc)).total_seconds()-100
            try:
                if remaining<=30:raise TimeoutError("insufficient remaining serialization time")
                subprocess.run([sys.executable,"study_projection.py","--out",str(root)],check=True,timeout=min(720,remaining))
                put(job["tag"],[root/"REVERSAL_ATLAS_MEASURED.parquet",root/"REVERSAL_ATLAS_MEASURED_RECEIPT.json"])
            except Exception as exc:
                issue=root/"PROJECTION_GAP.json";issue.write_text(json.dumps({"reason":str(exc)[:360]}))
                put(job["tag"],[issue])
    else:
        raise ValueError("unrecognized partition operation")


if __name__=="__main__": main()

