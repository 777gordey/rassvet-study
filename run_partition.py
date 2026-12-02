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
    deadline=datetime(2026,12,2,20,55 if mode=="reduce" else 30,tzinfo=timezone.utc)
    remaining=int((deadline-datetime.now(timezone.utc)).total_seconds())
    if remaining<=0: raise SystemExit("study's registered UTC cutoff has passed")
    signal.alarm(remaining)
    if mode=="matrix":
        from matrix import publish
        publish(job)
    elif mode=="score":
        from score_job import score
        score(job)
    elif mode=="pit":
        from pit_followup import run_followup
        outputs=run_followup(job,Path("scratch/proofs"))
        put("events-"+job["version"]+"-"+job["symbol"],list(outputs))
    elif mode=="reduce":
        path=Path("reduction_plan.json")
        path.write_text(json.dumps(job))
        root=Path("results")
        subprocess.run([sys.executable,"reduce_study.py","--plan",str(path),"--out",str(root)],check=True)
        if (root/"PIT_FOLLOWUP.csv").exists():
            from pit_followup import plan_followup
            follow=plan_followup(root,job,attempt=job.get("proof_attempt",0))
            (root/"PIT_FOLLOWUP_JOBS.json").write_text(json.dumps(follow))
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
    else:
        raise ValueError("unrecognized partition operation")


if __name__=="__main__": main()

