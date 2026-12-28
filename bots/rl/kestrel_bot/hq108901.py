"""Frozen K last-decision resampling. No training or action replacement."""
import sys
from copy import deepcopy

ROUND_START = "--round-start" in sys.argv
from math import log, sqrt
from . import encode
from .hq107001_eval import s, torch, ordered, json, random, np


def reseed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def lost(g, seat):
    return g.end_reason == "hq_capture" and s.train.outcome(g, seat) == "loss"


@torch.no_grad()
def job(path, index):
    seed, seat, _, key = path.stem.split("-")
    seed, seat = int(seed), int(seat)
    row = json.loads(path.read_text())
    net = models[key]
    reseed(seed)
    g, enemy = s.train.setup(seed, seat, "K")
    s.train.respond(g, seat, enemy)
    if ROUND_START:
        base = deepcopy((g, enemy))
        start = 0
    for i in range(row["steps"] - 1):
        net.act(g)
        new_turn = g.current_player != seat
        s.train.respond(g, seat, enemy)
        if ROUND_START and new_turn:
            base = deepcopy((g, enemy))
            start = i + 1
    state, edges = encode(g)
    dist, v = net([state])
    if row["steps"] - row["start"] <= 513:
        assert abs(v.item() - row["values"][-1]) < 1e-5
    end_prob = sum(dist.probs[0, i].item() for i, e in enumerate(edges) if e.kind == "end_turn")
    if ROUND_START:
        state, edges = encode(base[0])
        dist, v = net([state])
        if 0 <= start - row["start"] < len(row["values"]):
            assert abs(v.item() - row["values"][start-row["start"]]) < 1e-5
        end_prob = sum(dist.probs[0, i].item() for i, e in enumerate(edges) if e.kind == "end_turn")
    else:
        base = deepcopy((g, enemy))
    net.act(g)
    s.train.respond(g, seat, enemy)
    assert lost(g, seat)
    count = 0
    n = 128
    for j in range(n):
        x, bot = deepcopy(base)
        assert bot.game_state is x
        r = (10900100 if ROUND_START else 10890100) + 1000 * index + 3 * j
        reseed(r)
        x.rng.seed(r + 1)
        bot._rng.seed(r + 2)
        if ROUND_START:
            net.turn(x)
        else:
            net.act(x)
        s.train.respond(x, seat, bot)
        count += int(lost(x, seat))
    lower = max(0., count / n - sqrt(log(9 / .05) / (2 * n)))
    return path.name, dict(actions=len(edges), end_prob=end_prob, value=v.item(),
                           losses=count, draws=n, upper=2 - 4 * lower)


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {k: s.load(k + "/span512/step3569664.pt")[0] for k in ("hq107701", "hq108101")}
    paths = []
    for p in sorted((s.train.OUT / "test108801").glob("*-K-*.json")):
        row = json.loads(p.read_text())
        stem, key = p.stem.rsplit("-", 1)
        game = json.loads((s.train.OUT / "test108601" / (stem + ".json")).read_text())[key]
        if game["reason"] == "cut":
            game = json.loads((s.train.OUT / "test108701" / p.name).read_text())
        assert game["steps"] == row["steps"]
        if row["result"] == "loss" and game["reason"] == "hq_capture":
            paths.append(p)
    assert len(paths) == 9
    root = s.train.OUT / ("test109001" if ROUND_START else "test108902")
    root.mkdir(exist_ok=False)
    for name, data in ordered(job, list(zip(paths, range(9))), 109001 if ROUND_START else 108902):
        with (root / name).open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(name, data, flush=True)
    print("TEST_COMPLETE")
