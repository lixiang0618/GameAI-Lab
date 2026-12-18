"""Read-only three-way live summary, or package an already audited block."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

ARMS=("control_v1","manual_v1","learned_v1")


def rows(root,arm):
    path=root/arm/"metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")]


def summary(root):
    streams={arm:rows(root,arm) for arm in ARMS}
    common=min((s[-1]["update"] if s else 5706) for s in streams.values())
    print("Common update",common,"steps",common*512)
    for arm,stream in streams.items():
        matched=[r for r in stream if r["update"]<=common]
        counts=Counter(g["result"] for r in matched for g in r["completed"])
        print(arm,"latest",stream[-1]["update"] if stream else 5706,
              "matched W/D/L/open",*(counts[k] for k in ("win","draw","loss","open")),
              "nonzero",sum(r["reward_nonzero"] for r in matched))


def package(root,start,end):
    files=[]
    for arm in ARMS:
        d=root/arm
        manifest=d/f"audit{end}.json"
        mapping=json.loads(manifest.read_text())
        block=[r for r in rows(root,arm) if start<r["update"]<=end]
        if ([r["update"] for r in block]!=list(range(start+1,end+1))
            or set(mapping)!={r["archive"] for r in block}):
            raise ValueError(f"Invalid block {arm}")
        for key,digest in mapping.items():
            p=d/key
            if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
                raise ValueError(key)
            files.append(p)
        files.extend((manifest,d/f"step{end*512}.pt"))
    dest=root/f"compare-{start}-{end}.tar"
    with tarfile.open(dest,"x") as tar:
        for p in files:
            tar.add(p,arcname=str(p.relative_to(root)))
        for arm in ARMS:
            # Snapshot complete rows, never include a partial write.
            import io
            data=b"".join(json.dumps(r).encode()+b"\n" for r in rows(root,arm) if r["update"]<=end)
            info=tarfile.TarInfo(f"{arm}/metrics.jsonl")
            info.size=len(data)
            tar.addfile(info,io.BytesIO(data))
    print(dest,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("outputs/kestrel"))
    parser.add_argument("--package",type=int,nargs=2)
    args=parser.parse_args()
    if args.package:
        package(args.root,*args.package)
    else:
        summary(args.root)
