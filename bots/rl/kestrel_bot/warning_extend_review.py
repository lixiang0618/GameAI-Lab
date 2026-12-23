"""Compare archived telemetry exactly across the extended replay boundary."""
import json
from pathlib import Path

root = Path("outputs/kestrel/ccnu")
for first, seed, board in [(72901,72906,"valley"), (73201,73204,"open")]:
    a = json.loads((root/f"test{first}/{seed}-{board}-1-K-warning.json").read_text())
    b = json.loads((root/f"test73302/{seed}.json").read_text())
    for key in ("path","seat","board","opponent","seed"):
        assert a[key] == b[key]
    assert a["decisions"] == 8192 < b["decisions"] <= 16384
    assert a["result"] == "open"
    assert a["potential_samples"] == b["potential_samples"][:64]
    assert a["checkpoints"] == b["checkpoints"][:16]
    assert all(b["potential_samples"][64][k]==v for k,v in a["position"].items())
    print(seed, b["result"], b["reason"], b["decisions"], b["position"])
