"""Check matched PPO prefix and measure exposure in the intervention window."""
from pathlib import Path
from collections import Counter
import json
import hashlib
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else "outputs/kestrel/ccnu")
def read(arm):
    path = root/arm/"batch2048"
    return path,[json.loads(x) for x in (path/"metrics.jsonl").read_text().splitlines()]


control,base = read("mixk70001")
trial,rows = read("pair77501")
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
    assert len(rows)==120 and "VERIFIED 4 120" in (root/"pair77501.log").read_text()
    audit = json.loads((trial/"audit.json").read_text())
    original = json.loads((control/"audit.json").read_text())
    assert len(audit)==120
    for j,r in enumerate(rows):
        name = f"step{r['steps']}.pt"
        assert hashlib.sha256((trial/"league"/name).read_bytes()).hexdigest()==audit[name]
        if j<80:
            assert audit[name]==original[name]
    assert sum(steps.values())==81920 and any(k.startswith("pair_") for k in steps)
