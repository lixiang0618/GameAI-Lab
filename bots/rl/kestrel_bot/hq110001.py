"""First natural Seize offers in fresh frozen PPO vs K games."""
from itertools import product
from . import KINDS, TERRAIN
from .hq108901 import reseed, s, torch, ordered, json

FIRST = 110001
STEPS = (15360, 25600, 31744, 236544, 543744, 927744)


@torch.no_grad()
def job(seed, seat):
    reseed(seed)
    g, enemy = s.train.setup(seed, seat, "K")
    s.train.respond(g, seat, enemy)
    seen = {}
    steps = 0
    while not g.game_over and g.turn_number <= 60 and len(seen) < 2:
        turn = g.turn_number
        state, slot, _, _ = panel["3241984"].act(g)
        steps += 1
        board, _, edges = state
        for i in (edges[:, 0] == KINDS.index("seize")).nonzero().flatten().tolist():
            pos = int(edges[i, 2])
            cell = board.flatten(1)[:, pos]
            kind = TERRAIN[int(cell[:9].argmax())]
            if kind not in ("b", "t") or kind in seen:
                continue
            assert cell[20] == 1 and cell[9] <= 0
            seen[kind] = dict(turn=turn, steps=steps, choices=len(edges), selected=slot == i,
                              neutral=bool(cell[9] == 0), pos=pos,
                              p={k: m([state])[0].probs[0, i].item() for k, m in panel.items()})
        s.train.respond(g, seat, enemy)
    return f"{seed}-{seat}.json", dict(seen=seen, steps=steps, ended=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    panel = {}
    for step in (*STEPS, 1815552, 3241984):
        prefix = "early109801/" if step in STEPS else s.ROOT
        panel[str(step)], actual = s.load(prefix + f"step{step}.pt")
        assert actual == step
    root = s.train.OUT / "test110001"
    root.mkdir(exist_ok=False)
    for name, row in ordered(job, product(range(FIRST, FIRST+64), (1, 2)), FIRST):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, list(row["seen"]), flush=True)
    print("TEST_COMPLETE")
