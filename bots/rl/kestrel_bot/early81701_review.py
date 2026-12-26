"""Check each encoded starting point and compare with D301 policy controls."""
from collections import Counter
from control80701_review import ROOT, json

root = ROOT/"test81701"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json"))) == 96
for file in sorted((ROOT/"test81501").glob("*.json")):
    info = json.loads((ROOT/"test81401"/file.name).read_text())
    seed = int(info["source"][:5])
    old = ROOT/f"test{seed//100*100+1}"/info["source"]
    trace = json.loads(old.read_text())["games"][info["path"]]
    assert min(map(int,trace["hq"])) == info["turn"]
    rows = []
    for draw in range(81601,81633):
        name = f"{seed}-{draw}.json"
        row = json.loads((root/name).read_text())
        assert set(row)=={"1","3","5"}
        row["0"] = json.loads((ROOT/"test81601"/name).read_text())[0]
        rows.append(row)
    for gap in ("0","1","3","5"):
        turn = info["turn"]-int(gap)
        runs = [row[gap] for row in rows]
        assert len({r["signature"] for r in runs})==1
        assert all(r.get("turn",turn)==turn for r in runs)
        print(seed,gap,trace["forces"][str(turn)]["hp"],
              trace["local"][str(turn)]["nearest"],
              Counter((r["result"],r["reason"]) for r in runs))
