"""Paired generalization and HQ safety audit, with separate action and round limits."""
from collections import Counter
from itertools import product
from pathlib import Path
import json

import sys
repeat_credit = "--repeat-credit" in sys.argv
independent = "--independent" in sys.argv
crossed = "--crossed" in sys.argv
assert not (crossed and independent)
credit = crossed or independent or repeat_credit or "--credit" in sys.argv
no_k = "--no-k" in sys.argv
assert not (credit and no_k)
replication = credit or no_k or "--replication" in sys.argv
first = 78701 if independent or crossed else 78501 if repeat_credit else 78401 if credit else 77701 if replication else 77601
root = Path(f"outputs/kestrel/ccnu/test{78801 if crossed else 77901 if no_k else first}")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==(288 if replication else 240)
names = ("B","K","old") if replication else ("B","K","AdvancedBot","MasterBot","old")
paths = ["mixk70001/batch2048/step3569664.pt","pair77501/batch2048/step3569664.pt"]
if no_k:
    paths = ["long65401/batch2048/step3569664.pt","pair77801/batch2048/step3569664.pt"]
if credit:
    paths = [f"credit{78601 if independent else 78301}/span{s}/step3569664.pt" for s in (512,1024)]
boards = ("valley","forward","open")
rows = []
for seed,name,b,s in product(range(first,first+(16 if replication else 8)),names,boards,(1,2)):
    r = json.loads((root/f"{seed}-{name}-{b}-{s}.json").read_text())
    assert (r["board"],r["opponent"],r["reference"])==(b,name,"control_v1/step3241984.pt")
    games = [r["games"][p] for p in paths]
    for g in games:
        assert (g["seed"],g["seat"])==(seed,s)
        g["steps"] = max(g["moves"]) if name=="old" else g["decisions"]
        assert g["steps"]<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    rows.append((name,b,s,games))
for key in ("all","scripts",*names,*boards,1,2):
    group = [games for name,b,s,games in rows if key in ("all",name,b,s) or key=="scripts" and name!="old"]
    print(key,Counter((a["result"],b["result"]) for a,b in group))
    if key in ("scripts","old","B","K"):
        for arm in zip(*group):
            print("wins",Counter((g["seat"]) for g in arm if g["result"]=="win"),
                  "loss",Counter((g["seat"],g["reason"]) for g in arm if g["result"]=="loss"),
                  "open",*[sum(g["steps"]>n or g["result"]=="open" for g in arm) for n in (4096,8192)],
                  "over200",sum(g["round"]>200 for g in arm))
for name in ("old","scripts"):
    for board in boards:
        group = [games for n,b,s,games in rows if b==board and (n=="old")== (name=="old")]
        print(name,board,[sum(g["result"]=="win" for g in arm) for arm in zip(*group)])

from random import Random
for key in ("B_hq","K_hq","old_all","old_transfer","old_first","old_second"):
    delta = Counter()
    for name,b,s,(a,z) in rows:
        if key.endswith("_hq"):
            if name!=key[0]:
                continue
            def score(g):
                return int(g["reason"]=="hq_capture" and g["result"]=="loss")
        else:
            if name!="old" or not {"old_all":True,"old_transfer":b!="valley","old_first":s==1,"old_second":s==2}[key]:
                continue
            def score(g):
                return int(g["result"]=="win")
        delta[a["seed"]] += score(z)-score(a)
    rng = Random(first)
    boot = sorted(sum(rng.choices(list(delta.values()),k=len(delta))) for _ in range(5000))
    print(key,"count delta and seed interval",sum(delta.values()),boot[125],boot[4875])

from statistics import median
for name in ("K","B"):
    for arm in zip(*(games for n,b,s,games in rows if n==name)):
        losses = [g for g in arm if g["reason"]=="hq_capture" and g["result"]=="loss"]
        ahead = [g for g in losses if all(g["position"][k][0]>g["position"][k][1] for k in ("units","hp"))]
        print(name,"HQ losses",len(losses),"median round",median(g["round"] for g in losses) if losses else None,
              "ahead at loss",len(ahead))
for arm in zip(*(games for n,b,s,games in rows if n=="old" and b!="valley")):
    for t in (512,2048):
        live = [(g,g["trace"][t//512]) for g in arm if len(g["trace"])>t//512]
        ahead = [g for g,f in live if all(f[k][0]>f[k][1] for k in ("units","hp"))]
        print("transfer",t,"live",len(live),"ahead",len(ahead),Counter(g["result"] for g in ahead))

if no_k:
    # Compare map effects with and without late K on the same evaluation seeds.
    for key in ("old_transfer","B_hq","K_hq"):
        contrasts, effects = Counter(),Counter()
        for name,b,s,(a,z) in rows:
            if key=="old_transfer":
                if name!="old" or b=="valley":
                    continue
                def score(g):
                    return int(g["result"]=="win")
            else:
                if name!=key[0]:
                    continue
                def score(g):
                    return int(g["result"]=="loss" and g["reason"]=="hq_capture")
            i = a["seed"]
            other = json.loads((root.parent/"test77701"/f"{i}-{name}-{b}-{s}.json").read_text())
            assert (other["board"],other["opponent"])==(b,name)
            x,y = [other["games"][f"{arm}/batch2048/step3569664.pt"] for arm in ("mixk70001","pair77501")]
            assert all((g["seed"],g["seat"])==(i,s) for g in (x,y))
            contrasts[i] += score(z)-score(a)-score(y)+score(x)
            effects[i] += (score(z)-score(a)+score(y)-score(x))/2
        assert len(contrasts)==16
        rng = Random(77901)
        boot = sorted(sum(rng.choices(list(contrasts.values()),k=16)) for _ in range(5000))
        print(key,"no-K minus K map effect",sum(contrasts.values()),boot[125],boot[4875])

        rng = Random(77901)
        boot = sorted(sum(rng.choices(list(effects.values()),k=16)) for _ in range(5000))
        print(key,"mean map effect across K settings",sum(effects.values()),boot[125],boot[4875])

# Same-seat comparisons for the two fixed opponents.
for opponent in ("B","K"):
    for seat in (1,2):
        pairs = [g for n,b,s,g in rows if n==opponent and s==seat]
        for arm in zip(*pairs):
            print(opponent,seat,"W/L/open/HQ loss/longer than 8192",
                  *[sum(g["result"]==r for g in arm) for r in ("win","loss","open")],
                  sum(g["result"]=="loss" and g["reason"]=="hq_capture" for g in arm),
                  sum(g["steps"]>8192 for g in arm))

if credit:
    # Include games that ended before the landmark, to avoid survivor selection.
    for limit in (512, 2048, 4096):
        for path, arm in zip(paths, zip(*(g for n, _, _, g in rows if n == "old"))):
            counts = Counter()
            for game in arm:
                # position_stats is candidate-relative even for the second seat.
                if game["reason"] == "elimination":
                    assert (game["position"]["units"][0] > 0) == (game["result"] == "win")
                frame = next((f for f in game["trace"] if sum(f["moves"]) == limit), None)
                if frame is None:
                    assert sum(game["moves"]) <= limit
                    label = "ended"
                else:
                    gaps = [frame[k][0] - frame[k][1] for k in ("hp", "units")]
                    label = "ahead" if min(gaps)>0 else "behind" if max(gaps)<0 else "mixed"
                counts[label, game["result"]] += 1
            print("landmark", limit, path, counts)

if credit:
    # Training limits the learner's actions. Duel limits either player.
    for path, arm in zip(paths, zip(*(g for n, _, _, g in rows if n == "old"))):
        for limit in (4096, 8192):
            late = Counter()
            for game in arm:
                if game["steps"] <= limit:
                    continue
                own = game["moves"][game["seat"] - 1]
                label = "candidate" if own > limit else "opponent_only"
                late[label, game["result"]] += 1
            print("late", limit, path, late)

if crossed:
    # Compare the span effect at identical evaluation seeds, not across test sets.
    other = root.parent / "test78701"
    assert "TEST_COMPLETE" in other.with_suffix(".log").read_text()
    effects = {k: Counter() for k in ("old", "B", "K")}
    for n, b, seat, (a, z) in rows:
        i = a["seed"]
        rec = json.loads((other / f"{i}-{n}-{b}-{seat}.json").read_text())
        assert (rec["board"], rec["opponent"], rec["reference"]) == (b, n, "control_v1/step3241984.pt")
        x, y = (rec["games"][f"credit78601/span{k}/step3569664.pt"] for k in (512, 1024))
        assert all((g["seed"], g["seat"]) == (i, seat) for g in (x, y))
        def score(g):
            if n == "old":
                return int(g["result"] == "win")
            return int(g["result"] == "loss" and g["reason"] == "hq_capture")
        effects[n][i] += score(y) - score(x) - score(z) + score(a)
    for n, delta in effects.items():
        assert len(delta) == 16
        rng = Random(first)
        boot = sorted(sum(rng.choices(list(delta.values()), k=16)) for _ in range(5000))
        print(n, "independent minus original span effect", sum(delta.values()), boot[125], boot[4875])
