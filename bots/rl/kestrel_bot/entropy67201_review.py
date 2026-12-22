"""Matched games and shared-state policy entropy in nats, equally weighted per game."""
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


def paired_tail(deltas):
    """Two-sided sign-flip diagnostic assuming exchangeability within seed blocks."""
    values = tuple(deltas)
    counts = Counter({0: 1})
    for value in values:
        updated = Counter()
        for total, n in counts.items():
            updated[total + value] += n
            updated[total - value] += n
        counts = updated
    observed = abs(sum(values))
    return sum(n for total, n in counts.items() if abs(total) >= observed) / (2 ** len(values))


def review(first=67201):
    root = Path(f"outputs/kestrel/ccnu/test{first}")
    candidate = "clip" if first in (67901, 68001, 68101, 68201) else "entropy" if first in (67201, 67301) else "lr"
    if first in (68301, 68401):
        candidate = "adv"
    if first in (68501, 68601, 68701, 68801, 68901):
        candidate = "shift"
    if first in (69001, 69101, 69201, 69301, 69401, 69501):
        candidate = "weak"
    if first in (69601, 69701, 69801, 69901):
        candidate = "weighted"
    if first in (70001, 70101, 70201, 70301, 70401, 70501, 70601):
        candidate = "mixk"
    branch = {"mixk": "mixk70301" if first in (70301, 70401) else "mixk70001", "weighted": "weight69801" if first in (69801, 69901) else "weight69601", "weak": "anchor69401" if first in (69401, 69501) else "anchor69001", "shift": "shift68701" if first in (68701, 68801, 68901) else "shift68501", "adv": "adv68301", "clip": "clip68101" if first in (68101, 68201) else "clip67901", "entropy": "entropy67201",
              "lr": "lr67701" if first in (67701, 67801) else "lr67401"}[candidate]
    scripts = first in (67301, 67501, 67801, 68001, 68201, 68401, 68601, 68801, 69101, 69301, 69501, 69701, 69901, 70101, 70401, 70501)
    opponents = ("B", "K", "MasterBot", "AdvancedBot") if scripts else ("old", "segment")
    boards = ("valley", "forward", "open")
    seed_start = {67701: 67601, 67801: 67501, 68101: 67901, 68201: 68001, 68701: 68501, 68801: 68601, 69401: 69001, 69501: 69101, 69801: 69601, 69901: 69701, 70301: 70001, 70401: 70101}.get(first, first)
    if first == 70601:
        opponents = ("old", "champion")
    seed_count = 20 if first == 70601 else 16 if seed_start == 67601 else 8
    delta = Counter()
    assert len(list(root.glob("*.json"))) == 12 * seed_count * len(opponents)
    entropy = defaultdict(list)
    drift = defaultdict(list)
    seat_wins = Counter()
    effects = {}
    windows = defaultdict(Counter)
    for opp in opponents:
        pairs, net = Counter(), Counter()
        for seed, board, seat in product(range(seed_start, seed_start+seed_count), boards, (1, 2)):
            pair = []
            for model in ("control", candidate):
                g = json.loads((root / f"{board}-{seed}-{opp}-{seat}-{model}.json").read_text())
                assert (g["board"], g["seed"], g["opponent"], g["seat"], g["model"]) == (board, seed, opp, seat, model)
                assert g["base"] == seed*100 + boards.index(board)*10
                assert g["paths"]["control"] == ("base65801" if first in (67701, 67801, 68101, 68201, 69401, 69501, 69801, 69901, 70301, 70401) else "long65401") + "/batch2048/step3569664.pt"
                assert g["paths"][candidate] == branch + "/batch2048/step3569664.pt"
                if first == 70601:
                    assert g["paths"]["champion"] == "slow/step1815552.pt"
                    assert g["paths"]["old"] == "control_v1/step3241984.pt"
                rows = defaultdict(list)
                for row, kl in zip(g["entropies"], g["kl"], strict=True):
                    step, attacked, n, a, b = row
                    assert row[:2] == kl[:2] and n >= 1
                    assert all(-1e-5 <= h <= math.log(n)+1e-5 for h in (a, b))
                    if n > 1:
                        assert all(math.isfinite(x) and x >= -1e-5 for x in kl[2:])
                        rows[attacked].append((a, b, *kl[2:]))
                for key, values in rows.items():
                    stats = tuple(map(mean, zip(*values)))
                    entropy[model, key].append(stats[:2])
                    drift[model, key].append(stats[2:])
                pair.append(g["result"])
                count = g["decisions"] if scripts else max(g["moves"])
                if not scripts and count > 8192:
                    before = max((v for v in g["trace"] if max(v["moves"]) <= 8192),
                                 key=lambda v: sum(v["moves"]))
                    print("late", model, seed, board, seat, opp, before["moves"], before["hp"], g["result"])
                for limit in (4096, 8192, 200):
                    beyond = (g["round"] if limit == 200 else count) > limit
                    windows[model, limit]["open" if beyond else g["result"]] += 1
                    if beyond:
                        net[model, limit] += 1
                if g["result"] == "win":
                    seat_wins[model, board, seat] += 1
                    net[model, board] += 1
                    net[model, seat] += 1
                elif g["reason"] == "hq_capture":
                    net[model, "hq"] += 1
            pairs[tuple(pair)] += 1
            effect = int(pair[1] == "win") - int(pair[0] == "win")
            effects[seed, board, seat, opp] = effect
            delta[seed] += effect
        print(opp, pairs, net)
    for key, tally in windows.items():
        assert sum(tally.values()) == seed_count * 6 * len(opponents)
        print("budget", key, tally)
    print("map seats", seat_wins)
    assert len(delta) == seed_count
    print("Net wins by seed", list(delta.values()), "sign-flip tail", paired_tail(delta.values()))
    for key, values in drift.items():
        print("anchor KL", key, len(values), *map(mean, zip(*values)), sum(a > b for a, b in values))
    for key, values in entropy.items():
        print(key, len(values), *map(mean, zip(*values)), sum(a > b for a, b in values))


    return effects


def compare_streams(scripts=False, clip=False, weak=False, weighted=False, mixk=False):
    """Reuse seed blocks across the two training streams, never pool as 32 seeds."""
    if mixk:
        a, b = (review(70101), review(70401)) if scripts else (review(70001), review(70301))
    elif weighted:
        a, b = (review(69701), review(69901)) if scripts else (review(69601), review(69801))
    elif weak:
        a, b = (review(69101), review(69501)) if scripts else (review(69001), review(69401))
    elif clip:
        a, b = (review(68001), review(68201)) if scripts else (review(67901), review(68101))
    else:
        a, b = (review(67501), review(67801)) if scripts else (review(67601), review(67701))
    assert a.keys() == b.keys() and len(a) == (96 if (clip or weak or weighted or mixk) and not scripts else 192)
    for seat in (None, 1, 2):
        keys = [k for k in a if seat is None or k[2] == seat]
        combined = Counter()
        for k in keys:
            combined[k[0]] += a[k] + b[k]
        print("seat", seat, "net by stream", sum(a[k] for k in keys), sum(b[k] for k in keys),
              "joint flips", Counter((a[k], b[k]) for k in keys),
              "clustered tail", paired_tail(combined.values()))


if __name__ == "__main__":
    review()
