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
    count = 120 if arm in ("long65401", "credit65501", "base65801", "retry65801", "terrain66101", "terrain66201", "seats66501", "seats66601", "entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301") else 80 if arm in ("extend64201", "tether64501", "rotate64901") else 20
    assert len(rows) == len(hashes) == count
    if arm in ("entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301"):
        if arm in ("mixk70001", "mixk70301"):
            assert all("seat_weight" not in r for r in rows)
        elif arm in ("weight69601", "weight69801"):
            from .seat_weight import actor_weights
            for j, row in enumerate(rows):
                expected = actor_weights(row["lanes"], row["horizon"])[1] if j >= 80 else None
                assert row.get("seat_weight") == expected
        elif arm in ("anchor69001", "anchor69401"):
            assert [r["anchor_coef"] for r in rows] == [.1]*80 + [.05]*40
        elif arm in ("shift68501", "shift68701"):
            assert all("adv_cap" not in row for row in rows)
        elif arm == "adv68301":
            assert [r["adv_cap"] for r in rows] == [None]*80 + [3.0]*40
            stats = [r["adv_stats"] for r in rows]
            for x in stats:
                assert 0 <= x["tail_mass"] <= 1.000001
                assert 0 <= x["positive"] + x["negative"] <= 2048
            print("Late advantage tails", {k: sum(x[k] for x in stats[80:]) for k in ("positive", "negative")},
                  "mean mass", sum(x["tail_mass"] for x in stats[80:])/40)
        elif arm in ("clip67901", "clip68101"):
            assert [r["clip_eps"] for r in rows] == [.2]*80 + [.1]*40
            assert all(0 <= r["ratio_outside"] <= 1 for r in rows)
            print("Ratio outside by block", [sum(r["ratio_outside"] for r in rows[j:j+20])/20 for j in range(0,120,20)])
        elif arm == "entropy67201":
            assert [r["entropy_coef"] for r in rows] == [.01]*80 + [.005]*40
        else:
            initial = rows[0]["learning_rates"]
            assert initial and all(math.isfinite(x) and x > 0 for x in initial)
            assert [r["learning_rates"] for r in rows] == [initial]*80 + [[x/2 for x in initial]]*40
        control = root.parents[1] / ("base65801" if arm in ("lr67701", "clip68101", "anchor69401", "weight69801", "mixk70301") else "long65401") / "batch2048"
        for j in range(20, 81, 20):
            name = f"step{3323904 + j*2048}.pt"
            assert (root / name).read_bytes() == (control / name).read_bytes()
    if count == 120:
        prior = root.parents[1] / "rotate64901" / "batch2048" / "audit.json"
        prefix = json.loads(prior.read_text())
        assert len(prefix) == 80
        if arm in ("credit65501", "base65801", "retry65801", "terrain66101", "terrain66201", "seats66501", "seats66601", "entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301"):
            assert all(hashes[k] == v for k,v in prefix.items())
        print("Identical snapshots", sum(hashes[k] == v for k,v in prefix.items()))
    if count >= 80:
        old = root.parents[1] / "streams6492" / "batch2048"
        baseline = list(map(json.loads, (old / "metrics.jsonl").read_text().splitlines()))
        print("Matching prefix digests", sum(a["digest"] == b["digest"]
              for a, b in zip(rows[:20], baseline, strict=True)))
        if arm in ("tether64501", "rotate64901", "long65401", "credit65501", "base65801", "retry65801", "terrain66101", "terrain66201", "seats66501", "seats66601", "entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301"):
            assert all(r["anchor_kl"] is None for r in rows[:20])
            assert all(math.isfinite(r["anchor_kl"]) and r["anchor_kl"] > 0 for r in rows[20:])
            assert all(a["digest"] == b["digest"] for a, b in zip(rows[:20], baseline, strict=True))
            print("KL by block", [sum(r["anchor_kl"] for r in rows[j:j+20])/20 for j in range(20,count,20)])
        for j in range(20, count+1, 20):
            step = 3323904 + j*2048
            assert (root / f"step{step}.pt").stat().st_size > 0
            assert json.loads((root / f"audit{step}.json").read_text()) == {
                name: hashes[name] for name in (f"step{r['steps']}.pt" for r in rows[:j])}
            print(j, Counter(g["result"] for r in rows[j-20:j]
                             for lane in r["lanes"] for g in lane["completed"]))
    assert (root / "latest.pt").read_bytes() == (root / f"step{3323904+count*2048}.pt").read_bytes()
    lam = .999 if arm == "decay64101" else .995
    sensitivity = {x: 0.0 for x in (.995, .999)}
    pool = ("step3241984.pt", "extend64201/batch2048/step3364864.pt",
            "extend64201/batch2048/step3487744.pt", "tether64501/batch2048/step3487744.pt")
    cursors = list(range(4))
    current = [None]*4
    terrain = Counter()
    exposure = Counter()
    finishes = Counter()
    ages = [0]*4
    steps = direct = weight = substantial = 0
    results = Counter()
    for j, row in enumerate(rows):
        if arm in ("base65801", "retry65801", "terrain66201", "seats66501", "lr67701", "clip68101", "anchor69401", "weight69801", "mixk70301"):
            assert row["seed_offset"] == (100000 if j >= 80 else 0)
        if arm in ("credit65501", "retry65801") and j == 80:
            lam = .999
        if arm in ("mixk70001", "mixk70301") and j == 80:
            pool += ("K",)
        name = f"step{row['steps']}.pt"
        assert sha256((root / "league" / name).read_bytes()).hexdigest() == hashes[name]
        assert row["device"] == "cuda:0" and math.isfinite(row["loss"])
        assert row["width"] == (1 if arm == "segment64001" else 4)
        assert row["block"] == j*row["width"]//4
        h = row.get("horizon", 512)
        assert row["steps"] == 3323904 + (j+1)*2048 and len(row["lanes"])*h == 2048
        assert row["first"] == (j*row["width"]) % 4
        for i, lane in enumerate(row["lanes"], row["first"]):
            if arm.startswith(("terrain", "shift")):
                assert sum(lane["board_steps"].values()) == h
                if j < 80:
                    assert lane["board_steps"] == {"valley": h}
                else:
                    terrain.update(lane["board_steps"])
            assert lane["continued"] == bool(ages[i])
            assert lane["reward_mode"] == "control_v1" and lane["gae_lambda"] == lam
            assert lane["continuation_limit"] == 8192
            if arm in ("rotate64901", "long65401", "credit65501", "base65801", "retry65801", "terrain66101", "terrain66201", "seats66501", "seats66601", "entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301"):
                remaining_steps = h
                for game in lane["completed"] + ([lane] if lane["cut"] else []):
                    if current[i] is None:
                        current[i] = pool[0] if j < 20 else pool[cursors[i]]
                        if j >= 20:
                            cursors[i] = (cursors[i]+1)%len(pool)
                    assert game["version"] == current[i]
                    size = game["age"] - (ages[i] if remaining_steps == h else 0)
                    assert 0 < size <= remaining_steps
                    if j >= 20:
                        exposure[current[i]] += size
                    remaining_steps -= size
                    if game is not lane:
                        if j >= 20:
                            finishes[current[i], game["result"]] += 1
                        current[i] = None
                assert remaining_steps == 0
            else:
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
    if arm in ("rotate64901", "long65401", "credit65501", "base65801", "retry65801", "terrain66101", "terrain66201", "seats66501", "seats66601", "entropy67201", "lr67401", "lr67701", "clip67901", "clip68101", "adv68301", "shift68501", "shift68701", "anchor69001", "anchor69401", "weight69601", "weight69801", "mixk70001", "mixk70301"):
        assert sum(exposure.values()) == (count-20)*2048
        print("Post-anchor decisions", exposure)
        print("Post-anchor finishes", finishes)
        assert set(exposure) == set(pool)
    if arm.startswith(("terrain", "shift")):
        print("Terrain exposure", terrain)
        if arm == "shift68701":
            assert set(terrain) <= {"shift_x", "shift_y", "valley"} and sum(terrain.values()) == 81920
        else:
            assert set(terrain) == ({"shift_x", "shift_y", "valley"} if arm.startswith("shift") else {"partial2", "partial4", "valley"})
    print("Fixed trajectories", {k: round(v, 2) for k, v in sensitivity.items()})
    print(arm, steps, direct, round(weight, 2), results, ages, substantial,
          round(sum(row["sample_s"] for row in rows), 1))


if __name__ == "__main__":
    coverage("streams6492")
    coverage("balanced63901")
    coverage("segment64001")
    coverage("decay64101")
