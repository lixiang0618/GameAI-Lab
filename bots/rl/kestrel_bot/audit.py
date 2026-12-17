"""Verify one immutable league run against the trainer log, without loading pickle."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def audit(root, run, first, last, stride=512):
    if not run.isalnum() or not 0<first<=last:
        raise ValueError("Expected a run ID and inclusive update range")
    prefix=f"league/{run}/"
    rows={}
    with (root/"metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row=json.loads(line)
            except ValueError:
                continue
            if not row.get("archive","").startswith(prefix):
                continue
            u=row["update"]
            if first<=u<=last:
                if u in rows:
                    raise ValueError(f"Duplicate update {u}")
                rows[u]=row
    result={}
    for u in range(first,last+1):
        row=rows.get(u)
        rel=f"{prefix}step{u*stride}.pt"
        if not row or row["steps"]!=u*stride or row["archive"]!=rel:
            raise ValueError(f"Missing or inconsistent update {u}")
        path=root/rel
        with zipfile.ZipFile(path) as z:
            if z.testzip() or not any(x.endswith("/data.pkl") for x in z.namelist()):
                raise ValueError(f"Invalid checkpoint {u}")
        result[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("run")
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    a=p.parse_args()
    manifest=audit(a.root,a.run,a.first,a.last)
    print(json.dumps(manifest,sort_keys=True))
