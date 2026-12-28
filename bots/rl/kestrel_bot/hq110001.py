"""First natural Seize offers in fresh frozen PPO vs K games."""
from itertools import product
import sys

TRACE = "--trace" in sys.argv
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
    traces = {}
    ref = json.loads((s.train.OUT / "test110001" / f"{seed}-{seat}.json").read_text())["seen"] if TRACE else {}
    while not g.game_over and g.turn_number <= 60 and (len(seen) < 2 or TRACE):
        if TRACE and len(seen) == len(ref) and all(g.turn_number > v["turn"] for v in seen.values()):
            break
        turn = g.turn_number
        state, slot, _, _ = panel["3241984"].act(g)
        steps += 1
        board, _, edges = state
        for i in (edges[:, 0] == KINDS.index("seize")).nonzero().flatten().tolist():
            pos = int(edges[i, 2])
            cell = board.flatten(1)[:, pos]
            kind = TERRAIN[int(cell[:9].argmax())]
            if TRACE and kind in ("b", "t"):
                if kind not in seen:
                    if kind not in ref:
                        continue
                    traces[kind] = []
                if ref[kind]["turn"] == turn and ref[kind]["pos"] == pos:
                    end, = (edges[:, 0] == KINDS.index("end_turn")).nonzero().flatten().tolist()
                    same = (edges[:, 2] == pos) & (edges[:, 0] != KINDS.index("seize"))
                    metrics = {}
                    for key, net in panel.items():
                        logits = net([state])[0].logits[0]
                        metrics[key] = [logits[i].item(), (logits[i]-logits[end]).item(),
                                        (logits[i]-logits[same].max()).item() if same.any() else None]
                    traces[kind].append([len(edges), KINDS[edges[slot, 0].item()], slot == i, metrics])
            if kind not in ("b", "t") or kind in seen:
                continue
            assert cell[20] == 1 and cell[9] <= 0
            seen[kind] = dict(turn=turn, steps=steps, choices=len(edges), selected=slot == i,
                              neutral=bool(cell[9] == 0), pos=pos,
                              p={k: m([state])[0].probs[0, i].item() for k, m in panel.items()})
        s.train.respond(g, seat, enemy)
    if TRACE:
        assert seen == ref and all(traces.values())
        return f"{seed}-{seat}.json", dict(seen=seen, traces=traces)
    return f"{seed}-{seat}.json", dict(seen=seen, steps=steps, ended=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    panel = {}
    for step in (*STEPS, 1815552, 3241984):
        prefix = "early109801/" if step in STEPS else s.ROOT
        panel[str(step)], actual = s.load(prefix + f"step{step}.pt")
        assert actual == step
    root = s.train.OUT / ("test110101" if TRACE else "test110001")
    root.mkdir(exist_ok=False)
    for name, row in ordered(job, product(range(FIRST, FIRST+64), (1, 2)), FIRST):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, list(row["seen"]), flush=True)
    print("TEST_COMPLETE")
