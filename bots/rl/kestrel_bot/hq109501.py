"""Pair opponent responses after identical sampled turns from archived K contacts."""
from copy import deepcopy
from collections import Counter
from . import encode
from .hq108901 import reseed, lost, s, torch, ordered, json


@torch.no_grad()
def job(index, path):
    ref = json.loads(path.read_text())
    seed, seat, key = path.stem.split("-")
    seed, seat = int(seed), int(seat)
    net = models[key]
    reseed(seed)
    g, enemy = s.train.setup(seed, seat, "K")
    s.train.respond(g, seat, enemy)
    while not g.game_over and g.turn_number < ref["rounds"]:
        net.turn(g)
        s.train.respond(g, seat, enemy)
    assert not g.game_over and g.current_player == seat
    assert all(ref[k] == v for k, v in s.train.position_stats(g, seat).items())
    assert any(u.player != seat and u.health == ref["attacker_hp"] and
               (t := g.grid.get_tile(u.x, u.y)).type == "h" and t.player == seat
               and t.health == ref["durability"] for u in g.units)
    state, edges = encode(g)
    assert len(edges) == ref["actions"] and abs(net([state])[1].item() - ref["value"]) < 1e-5
    pairs = Counter()
    for j in range(128):
        x, bot = deepcopy((g, enemy))
        assert bot.game_state is x
        r = 109501000 + 1000 * index + 3*j
        reseed(r)
        x.rng.seed(r+1)
        bot._rng.seed(r+2)
        net.turn(x)
        y = deepcopy(x)
        s.train.respond(x, seat, bot)
        reseed(r+2)
        s.train.respond(y, seat, None, old)
        pairs[f"{int(lost(x, seat))}{int(lost(y, seat))}"] += 1
    return path.name, dict(value=ref["value"], pairs=pairs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    paths = [p for run in ("test109101", "test109301")
             for p in sorted((s.train.OUT / run).glob("*.json")) if json.loads(p.read_text())["eligible"]]
    assert len(paths) == 28
    models = {key: s.load(key + "/span512/step3569664.pt")[0]
              for key in ("credit78601", "credit78301", "hq107701", "hq108101")}
    old, step = s.load(s.ROOT + "step3241984.pt")
    assert step == 3241984
    root = s.train.OUT / "test109501"
    root.mkdir(exist_ok=False)
    for name, row in ordered(job, list(enumerate(paths)), 109501):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, row, flush=True)
    print("TEST_COMPLETE")
