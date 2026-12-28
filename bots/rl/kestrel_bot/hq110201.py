"""Observe first natural Seize opportunities by persistent engine unit ID."""
from itertools import product
import sys

FOLLOW = "--follow" in sys.argv
from . import KINDS, TERRAIN
from .hq108901 import reseed, s, torch, ordered, json


@torch.no_grad()
def job(seed, seat):
    reseed(seed)
    g, enemy = s.train.setup(seed, seat, "K")
    s.train.respond(g, seat, enemy)
    seen = {}
    steps = 0
    while not g.game_over and ((g.turn_number <= 60 and len(seen) < 2) or
                               (FOLLOW and any("next" not in r for r in seen.values()))):
        turn = g.turn_number
        moved = set()
        initial = {u.unit_id: (u.x, u.y) for u in g.units if u.player == seat}
        pending = []
        for r in seen.values():
            if FOLLOW and "next" not in r:
                raw = r["pos"] if seat == 1 else 224-r["pos"]
                xy = (raw % 15, raw // 15)
                tile = g.grid.get_tile(*xy)
                r["next"] = dict(turn=turn, present=initial.get(r["uid"]) == xy,
                                 alive=r["uid"] in initial, owned=tile.player == seat,
                                 hp=tile.health, events=[], options=[])
                pending.append(r)
        first = True
        while not g.game_over and g.current_player == seat:
            units = {(u.x, u.y): u.unit_id for u in g.units if u.player == seat}
            assert None not in units.values() and len(set(units.values())) == len(units)
            state, slot, _, _ = policy.act(g)
            steps += 1
            board, _, edges = state
            action = KINDS[edges[slot, 0].item()]
            if first:
                for r in pending:
                    r["next"]["options"] = sorted({KINDS[int(e[0])] for e in edges if e[2] == r["pos"]})
                first = False
            for i in (edges[:, 0] == KINDS.index("seize")).nonzero().flatten().tolist():
                pos = int(edges[i, 2])
                cell = board.flatten(1)[:, pos]
                kind = TERRAIN[int(cell[:9].argmax())]
                if turn > 60 or kind not in ("b", "t") or kind in seen:
                    continue
                raw = pos if seat == 1 else 224-pos
                xy = (raw % 15, raw // 15)
                uid = units[xy]
                alternatives = sorted({KINDS[int(e[0])] for e in edges if e[2] == pos and e[0] != KINDS.index("seize")})
                seen[kind] = dict(turn=turn, pos=pos, uid=uid, initial=initial.get(uid)==xy,
                                  moved=uid in moved, neutral=bool(cell[9]==0), alternatives=alternatives,
                                  first_step=steps, events=[])
            src = int(edges[slot, 2])
            if src < 225:
                raw = src if seat == 1 else 224-src
                actor = units[raw % 15, raw // 15]
                if action == "move":
                    moved.add(actor)
                for r in pending:
                    if src == r["pos"]:
                        r["next"]["events"].append([steps, actor, action])
                for record in seen.values():
                    if record["turn"] == turn and src == record["pos"]:
                        record["events"].append([steps, actor, action])
        s.train.respond(g, seat, enemy)
    return f"{seed}-{seat}.json", dict(seen=seen, steps=steps, ended=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy, step = s.load(s.ROOT+"step3241984.pt")
    assert step == 3241984
    first = 110301 if FOLLOW else 110201
    root = s.train.OUT / f"test{first}"
    root.mkdir(exist_ok=False)
    for name, row in ordered(job, product(range(first,first+64), (1,2)), first):
        with (root/name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, list(row["seen"]), flush=True)
    print("TEST_COMPLETE")
