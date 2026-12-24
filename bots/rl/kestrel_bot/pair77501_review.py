"""Check matched PPO prefix and measure exposure in the intervention window."""
from pathlib import Path
from collections import Counter
import json
import hashlib
import sys

root = Path(next((s for s in sys.argv[1:] if not s.startswith("--")), "outputs/kestrel/ccnu"))
baseline,branch = ("long65401","pair77801") if "--no-k" in sys.argv else ("mixk70001","pair77501")
def read(arm):
    path = root/arm/"batch2048"
    return path,[json.loads(x) for x in (path/"metrics.jsonl").read_text().splitlines()]


control,base = read(baseline)
trial,rows = read(branch)
assert len(base)==120 and 0<len(rows)<=120
steps,opponents = Counter(),Counter()
for j,row in enumerate(rows):
    assert row["block"]==j and row["steps"]==3323904+2048*(j+1) and row["device"]=="cuda:0"
    if j<80:
        assert row["digest"]==base[j]["digest"] and row["loss"]==base[j]["loss"],j
    for lane in row["lanes"]:
        assert lane["reward_mode"]=="control_v1" and lane["gae_lambda"]==.995
        assert lane["reward_nonzero"]==len(lane["completed"])
        assert sum(lane["board_steps"].values())==512
        if j>=80:
            steps.update(lane["board_steps"])
            opponents.update(lane["opponents"])
print("verified batches",len(rows),"late actions",steps,"starts",opponents)
if "--partial" not in sys.argv:
    assert len(rows)==120 and "VERIFIED 4 120" in (root/f"{branch}.log").read_text()
    audit = json.loads((trial/"audit.json").read_text())
    original = json.loads((control/"audit.json").read_text())
    assert len(audit)==120
    for j,r in enumerate(rows):
        name = f"step{r['steps']}.pt"
        assert hashlib.sha256((trial/"league"/name).read_bytes()).hexdigest()==audit[name]
        if j<80:
            assert audit[name]==original[name]
    assert sum(steps.values())==81920 and any(k.startswith("pair_") for k in steps)

for arm,series in ((baseline,base),(branch,rows)):
    exposure,ends = Counter(),Counter()
    for row in series[80:]:
        for lane in row["lanes"]:
            counts = Counter(lane["board_steps"])
            for g in lane["completed"]:
                n = g["segment"]["steps"]
                counts[g["board"]] -= n
                exposure[g["opponent"],g["seat"],g["board"]!="valley"] += n
                ends[g["opponent"],g["result"],g["reason"]] += 1
            if lane["cut"]:
                remaining = [(k,v) for k,v in counts.items() if v]
                assert len(remaining)==1 and remaining[0][1]==lane["segment"]["steps"]
                board,n = remaining[0]
                exposure["K" if lane["version"]=="K" else "self",lane["seat"],board!="valley"] += n
            else:
                assert not any(counts.values())
    assert sum(exposure.values())==2048*max(0,len(series)-80)
    print(arm,exposure,ends)
    if "--no-k" in sys.argv:
        assert all(k[0]=="self" for k in exposure)
