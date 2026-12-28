"""Prospective frozen K risk screen. Eligibility never depends on the outcome."""
import sys
from copy import deepcopy
from itertools import product
from . import encode
from .hq108901 import reseed, lost, s, torch, ordered, json

KEYS = ("hq107701", "hq108101")
FIRST = 109101
if "--control" in sys.argv:
    KEYS = ("credit78601", "credit78301")
    FIRST = 109301


@torch.no_grad()
def job(index, seed, seat, key):
    reseed(seed)
    net = models[key]
    g, enemy = s.train.setup(seed, seat, "K")
    s.train.respond(g, seat, enemy)
    name = f"{seed}-{seat}-{key}.json"
    contact = None
    while not g.game_over and g.turn_number <= 30:
        assert g.current_player == seat
        for u in g.units:
            if u.player == seat:
                continue
            t = g.grid.get_tile(u.x, u.y)
            if t.type != "h" or t.player != seat:
                continue
            if contact is None:
                contact = g.turn_number
            if u.health < t.health:
                continue
            state, edges = encode(g)
            _, v = net([state])
            out = dict(contact=contact, eligible=True, value=v.item(), actions=len(edges),
                       durability=t.health, attacker_hp=u.health, paralyzed=bool(u.paralyzed_turns),
                       **s.train.position_stats(g, seat))
            base = deepcopy((g, enemy))
            net.turn(g)
            s.train.respond(g, seat, enemy)
            out["original_loss"] = lost(g, seat)
            losses = 0
            for j in range(128):
                x, bot = deepcopy(base)
                assert bot.game_state is x
                r = FIRST * 1000 + 1000 * index + 3 * j
                reseed(r)
                x.rng.seed(r + 1)
                bot._rng.seed(r + 2)
                net.turn(x)
                s.train.respond(x, seat, bot)
                losses += lost(x, seat)
            return name, dict(out, losses=losses, draws=128)
        net.turn(g)
        s.train.respond(g, seat, enemy)
    return name, dict(eligible=False, contact=contact, missed_capture=lost(g, seat),
                      reason=g.end_reason if g.game_over else "cut")


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {k: s.load(k + "/span512/step3569664.pt")[0] for k in KEYS}
    root = s.train.OUT / f"test{FIRST}"
    root.mkdir(exist_ok=False)
    jobs = [(i, *args) for i, args in enumerate(product(range(FIRST, FIRST+128), (1, 2), KEYS))]
    for name, row in ordered(job, jobs, FIRST):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, row["eligible"], flush=True)
    print("TEST_COMPLETE")
