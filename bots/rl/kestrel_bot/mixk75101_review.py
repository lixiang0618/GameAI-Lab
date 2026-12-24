from pathlib import Path
from collections import Counter
import json

root = Path("outputs/kestrel/ccnu/test75101")
log = root.with_suffix(".log").read_text()
assert "TEST_COMPLETE" in log and len(list(root.glob("*.json"))) == 32
pairs = []
for seed in range(75101,75133):
    a,b = json.loads((root/f"{seed}.json").read_text())
    assert f"{seed} {a['result']} {b['result']}" in log
    for i,g in enumerate((a,b)):
        assert (g["seed"],g["seat"],g["opponent"],g["restore"]) == (73811,1,"K",bool(i))
        assert g["entry"]["rounds"] == 56 and g["entry"]["step"] < g["decisions"] <= 8192
        if pairs:
            ref = pairs[0][0]
            assert g["entry"] == ref["entry"]
            for key in ("potential_samples","checkpoints"):
                prefix = lambda row: [x for x in row[key] if x["step"] <= g["entry"]["step"]]
                assert prefix(g)==prefix(ref)
    assert a["entry"]==b["entry"]
    pairs.append((a,b))
print(pairs[0][0]["entry"])
print(Counter((a["result"],b["result"]) for a,b in pairs))
for arm in zip(*pairs):
    print(Counter(g["reason"] for g in arm),Counter(g["completed_rounds"] for g in arm))
