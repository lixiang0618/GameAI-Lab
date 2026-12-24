from pathlib import Path
from collections import Counter
import json

root = Path("outputs/kestrel/ccnu/test75301")
log = root.with_suffix(".log").read_text()
assert "TEST_COMPLETE" in log and len(list(root.glob("*.json"))) == 80
reference = json.loads((root/"75301-1152.json").read_text())
for step in range(1024,1153,32):
    counts = Counter()
    for seed in range(75301,75317):
        g = json.loads((root/f"{seed}-{step}.json").read_text())
        assert (g["seed"],g["seat"],g["opponent"],g["sample_seed"],g["branch"]) == (73811,1,"K",seed,step)
        trace = g["trace"]
        assert [x[0] for x in trace] == list(range(1024,min(1275,g["decisions"])))
        i = step-1024
        assert trace[:i] == reference["trace"][:i]
        assert trace[i][:4] == reference["trace"][i][:4]
        assert g["entry"]["rounds"] == trace[i][1]
        assert g["invasion"] is None or step<=g["invasion"]<g["decisions"]
        counts[g["invasion"] is not None,g["result"],g["reason"]] += 1
    print(trace[i][:4],g["entry"],counts)
print([r[:4] for i,r in enumerate(reference["trace"][:129]) if i==0 or r[1:4]!=reference["trace"][i-1][1:4]])
