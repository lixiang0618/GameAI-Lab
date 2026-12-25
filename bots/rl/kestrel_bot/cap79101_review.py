"""Verify both cutoff trials before frozen evaluation."""
from pathlib import Path
from hashlib import sha256
import json
import math
import sys


def audit(root, partial=False):
    folder = root / "cap79101"
    if not partial:
        log = folder.with_suffix(".log").read_text().splitlines()
        assert all(log.count(tag)==1 for tag in ("CAP_VERIFIED 78301","CAP_VERIFIED 78601","CAP_COMPLETE"))
    pins = {}
    for trial, first in ((78301,73),(78601,26)):
        if partial and trial == 78601:
            break
        old = root / f"credit{trial}/span512"
        new = folder / str(trial)
        def read(path):
            return (json.loads((path/"audit.json").read_text()),
                    list(map(json.loads,(path/"metrics.jsonl").read_text().splitlines())))
        base, ref = read(old)
        hashes, rows = read(new)
        assert len(rows)==len(hashes)==100
        steps = 3323904
        for i, row in enumerate(rows):
            steps += 2048 if i<80 else 4096
            key = f"step{steps}.pt"
            assert (row["block"],row["steps"],row["device"])==(i,steps,"cuda:0")
            assert math.isfinite(row["loss"]) and len(row["lanes"])==4
            assert sha256((new/"league"/key).read_bytes()).hexdigest()==hashes[key]
            if i<=first:
                assert (base[key]==hashes[key]) == (i<first)
            if (i+1)%20==0:
                assert (new/key).is_file()
                assert json.loads((new/f"audit{steps}.json").read_text())==dict(list(hashes.items())[:i+1])
            for j,lane in enumerate(row["lanes"]):
                assert lane["continuation_limit"]==12288 and lane["reward_mode"]=="control_v1"
                assert lane["reward_nonzero"]==len(lane["completed"])
                if i<first:
                    assert dict(lane,continuation_limit=8192)==ref[i]["lanes"][j]
                for g in lane["completed"]:
                    assert g["age"]<=12288
                    if g["age"]>8192:
                        print(trial,i,j,g["age"],g["result"],g["position"])
        for j,lane in enumerate(ref[first]["lanes"]):
            for g in lane["completed"]:
                if g["reason"]!="training_budget":
                    continue
                after = next(x for r in rows[first:] for x in r["lanes"][j]["completed"])
                assert after["age"]>8192 and all(g[k]==after[k] for k in ("seat","version","board"))
                print("first cutoff",trial,g["position"],after["age"],after["result"])
        assert steps==3569664 and (new/key).read_bytes()==(new/"latest.pt").read_bytes()
        for path in (old/key,new/key):
            pins[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return pins


if __name__=="__main__":
    print(audit(Path("outputs/kestrel/ccnu"),"--partial" in sys.argv))
