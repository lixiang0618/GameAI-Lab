"""Verify frozen checkpoints, matched credit prefix, and late exposure."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import math
import sys


def audit(root,partial=False,independent=False):
    dest = root/("credit78601" if independent else "credit78301")
    base = dest/"span512" if independent else root/"mixk70001/batch2048"
    prefix = json.loads((base/"audit.json").read_text())
    baseline = [json.loads(x) for x in (base/"metrics.jsonl").read_text().splitlines()]
    first = None
    pins = {}
    if not partial:
        log = dest.with_suffix(".log").read_text()
        assert all(s in log for s in ("ARM_VERIFIED 512","ARM_VERIFIED 1024","CREDIT_COMPLETE"))
    for span in ((512,) if partial else (512,1024)):
        folder = dest/f"span{span}"
        snapshots = json.loads((folder/"audit.json").read_text())
        rows = [json.loads(x) for x in (folder/"metrics.jsonl").read_text().splitlines()]
        assert len(rows)==len(snapshots)==100
        if independent:
            assert all(r["seed_offset"]==200000 for r in rows)
            old = root/"credit78301/span512/metrics.jsonl"
            assert rows[0]["digest"] != json.loads(old.read_text().splitlines()[0])["digest"]
        exposure,ends = Counter(),Counter()
        steps = 3323904
        for j,r in enumerate(rows):
            n = 512 if j<80 else 1024
            steps += 4*n
            assert (r["block"],r["steps"],r["horizon"],r["device"])==(j,steps,n,"cuda:0")
            assert math.isfinite(r["loss"]) and len(r["lanes"])==4
            f = f"step{steps}.pt"
            assert sha256((folder/"league"/f).read_bytes()).hexdigest()==snapshots[f]
            if (j+1)%20==0:
                assert (folder/f).is_file()
                assert json.loads((folder/f"audit{steps}.json").read_text())==dict(list(snapshots.items())[:j+1])
            if j<80:
                assert snapshots[f]==prefix[f] and r["digest"]==baseline[j]["digest"]
                continue
            assert r["gae_span"]==span and math.isfinite(r["anchor_kl"])
            for lane in r["lanes"]:
                assert lane["reward_mode"]=="control_v1" and lane["gae_lambda"]==.995
                assert lane["reward_nonzero"]==len(lane["completed"])
                total = 0
                for g in lane["completed"]+([lane] if lane["cut"] else []):
                    size = g["segment"]["steps"]
                    total += size
                    exposure[g["version"],g["seat"]] += size
                    if g is not lane:
                        ends[g["result"],g["reason"]] += 1
                assert total==n
        if first is not None:
            assert first["trajectory"]==rows[80]["trajectory"] and first["digest"]!=rows[80]["digest"]
            assert first["lanes"]==rows[80]["lanes"]
        first = rows[80]
        assert steps==3569664 and (folder/f).read_bytes()==(folder/"latest.pt").read_bytes()
        pins[str((folder/f).relative_to(root).as_posix())] = sha256((folder/f).read_bytes()).hexdigest()
        print(span,exposure,ends,"first seat",sum(v for (_,s),v in exposure.items() if s==1))
    return pins


if __name__=="__main__":
    print(audit(Path("outputs/kestrel/ccnu"),"--partial" in sys.argv,"--independent" in sys.argv))
