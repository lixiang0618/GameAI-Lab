from pathlib import Path
from collections import Counter
import json

root = Path("outputs/kestrel/ccnu/test75201")
old = json.loads((root.parent/"test74801/73811-K-1.json").read_text())
log = root.with_suffix(".log").read_text()
assert "TEST_COMPLETE" in log and len(list(root.glob("*.json"))) == 48
for step in (1024,1152,1216):
    pairs = []
    for seed in range(75201,75217):
        a,b = json.loads((root/f"{seed}-{step}.json").read_text())
        assert f"{seed} {step} {a['result']} {b['result']}" in log
        for i,g in enumerate((a,b)):
            assert (g["seed"],g["seat"],g["opponent"],g["restore"]) == (73811,1,"K",bool(i))
            assert (g["branch"],g["sample_seed"]) == (step,seed)
            assert step < g["decisions"] <= 8192
            assert g["invasion"] is None or step <= g["invasion"] < g["decisions"]
            for key in ("potential_samples","checkpoints"):
                prefix = lambda r: [p for p in r[key] if p["step"]<=step]
                assert prefix(g)==prefix(old)
            assert g["entry"]==a["entry"]==(pairs[0][0]["entry"] if pairs else a["entry"])
        pairs.append((a,b))
    print(step,a["entry"],Counter((x["result"],y["result"]) for x,y in pairs))
    for arm in zip(*pairs):
        print(Counter((g["invasion"] is not None,g["result"],g["reason"]) for g in arm))
