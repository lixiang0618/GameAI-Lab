"""Measure how much of each rollout precedes a terminal in the same GAE segment."""
from collections import Counter
import json
import math
from hashlib import sha256
from pathlib import Path


def coverage(arm):
    root = Path("outputs/kestrel/ccnu") / arm / "batch2048"
    rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    hashes = json.loads((root / "audit.json").read_text())
    count = 80 if arm in ("extend64201", "tether64501") else 20
    assert len(rows) == len(hashes) == count
    if count == 80:
        old = root.parents[1] / "streams6492" / "batch2048"
        baseline = list(map(json.loads, (old / "metrics.jsonl").read_text().splitlines()))
        print("Matching prefix digests", sum(a["digest"] == b["digest"]
              for a, b in zip(rows[:20], baseline, strict=True)))
        if arm == "tether64501":
            assert all(r["anchor_kl"] is None for r in rows[:20])
            assert all(math.isfinite(r["anchor_kl"]) and r["anchor_kl"] >= -1e-5 for r in rows[20:])
            assert all(a["digest"] == b["digest"] for a, b in zip(rows[:20], baseline, strict=True))
            print("KL by block", [sum(r["anchor_kl"] for r in rows[j:j+20])/20 for j in (20,40,60)])
        for j in range(20, 81, 20):
            step = 3323904 + j*2048
            assert (root / f"step{step}.pt").stat().st_size > 0
            assert json.loads((root / f"audit{step}.json").read_text()) == {
                name: hashes[name] for name in (f"step{r['steps']}.pt" for r in rows[:j])}
            print(j, Counter(g["result"] for r in rows[j-20:j]
                             for lane in r["lanes"] for g in lane["completed"]))
    assert (root / "latest.pt").read_bytes() == (root / f"step{3323904+count*2048}.pt").read_bytes()
    lam = .999 if arm == "decay64101" else .995
    sensitivity = {x: 0.0 for x in (.995, .999)}
    ages = [0]*4
    steps = direct = weight = substantial = 0
    results = Counter()
    for j, row in enumerate(rows):
        name = f"step{row['steps']}.pt"
        assert sha256((root / "league" / name).read_bytes()).hexdigest() == hashes[name]
        assert row["device"] == "cuda:0" and math.isfinite(row["loss"])
        assert row["width"] == (1 if arm == "segment64001" else 4)
        assert row["block"] == j*row["width"]//4
        h = row.get("horizon", 512)
        assert row["steps"] == 3323904 + (j+1)*2048 and len(row["lanes"])*h == 2048
        assert row["first"] == (j*row["width"]) % 4
        for i, lane in enumerate(row["lanes"], row["first"]):
            assert lane["continued"] == bool(ages[i])
            assert lane["reward_mode"] == "control_v1" and lane["gae_lambda"] == lam
            assert lane["continuation_limit"] == 8192
            assert all(g["version"] == "step3241984.pt" for g in [lane, *lane["completed"]])
            assert len(lane["completed"]) == lane["reward_nonzero"]
            assert lane["reward_sum"] == sum({"win":2,"loss":-2,"draw":-1,"open":-1}[g["result"]]
                                             for g in lane["completed"])
            remaining = h
            for g in lane["completed"]:
                n = g["age"] - ages[i]
                assert 0 < n <= remaining
                direct += n
                substantial += min(n, 1 + math.floor(math.log(.1)/math.log(lam)))
                for x in sensitivity:
                    sensitivity[x] += (1-x**n)/(1-x)
                weight += (1-lam**n)/(1-lam)
                remaining -= n
                ages[i] = 0
                results[g["result"]] += 1
            ages[i] += remaining
            assert ages[i] == (lane["age"] if lane["cut"] else 0)
            steps += h
    print("Fixed trajectories", {k: round(v, 2) for k, v in sensitivity.items()})
    print(arm, steps, direct, round(weight, 2), results, ages, substantial,
          round(sum(row["sample_s"] for row in rows), 1))


if __name__ == "__main__":
    coverage("streams6492")
    coverage("balanced63901")
    coverage("segment64001")
    coverage("decay64101")
