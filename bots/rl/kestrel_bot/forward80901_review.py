"""Frozen forward losses by seat and cause, including paired reversals."""
from collections import Counter
from control80701_review import ROOT, json, product

root = ROOT / "test80901"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json"))) == 64
rows = []
for seed, seat in product(range(80901,80933), (1,2)):
    data = json.loads((root/f"{seed}-forward-{seat}.json").read_text())
    games = data["games"]
    assert data["board"] == "forward" and len(games) == 5
    assert all((g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K")
               and g["result"] in ("win","loss") for g in games.values())
    rows.append(games)
for key in rows[0]:
    losses = [r[key] for r in rows if r[key]["result"] == "loss"]
    print(key, len(losses), sum(g["round"]<=30 for g in losses),
          Counter((g["seat"],g["reason"]) for g in losses))
for trial in (78301,78601):
    paths = (f"credit{trial}/span512/step3569664.pt", f"cap79101/{trial}/step3569664.pt")
    print(trial,Counter(tuple(r[p]["result"] for p in paths) for r in rows))

# Preserve dependence across seats and training replicas within each seed.
from random import Random
rng = Random(80901)
samples = []
for first, size in ((79201,16),(79301,16),(80801,16),(80901,32)):
    cluster = []
    for seed in range(first,first+size):
        delta = 0
        for seat in (1,2):
            tag = "-K" if first < 80801 else ""
            row = json.loads((ROOT/f"test{first}/{seed}{tag}-forward-{seat}.json").read_text())["games"]
            for trial in (78301,78601):
                short = row[f"credit{trial}/span512/step3569664.pt"]
                long = row[f"cap79101/{trial}/step3569664.pt"]
                assert all((g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K") for g in (short,long))
                delta += (long["result"]=="win") - (short["result"]=="win")
        cluster.append(delta)
    print(first,sum(cluster))
    samples.append(cluster)
boot = sorted(sum(sum(rng.choices(c,k=len(c))) for c in samples) for _ in range(10000))
print("net wins",sum(map(sum,samples)),boot[250],boot[9749])
