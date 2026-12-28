"""Pair opponent responses after identical sampled turns from archived K contacts."""
from copy import deepcopy
from collections import Counter
from . import encode, KINDS, TERRAIN
import sys

TRACE = "--trace" in sys.argv
BUILDINGS = "--buildings" in sys.argv
BOUNDARY = "--boundary" in sys.argv
AUDIT = "--audit" in sys.argv or BUILDINGS or BOUNDARY
PANEL = "--panel" in sys.argv or AUDIT

def building_scores(g):
    state, edges = encode(g)
    candidates = []
    for i, e in enumerate(edges):
        if e.kind == "seize":
            tile = g.grid.get_tile(*e.src)
            hp = g.get_unit_at_position(*e.src).health
            candidates.append((i, tile.type, hp >= tile.health))
    scores = {k: m([state])[0].probs[0] for k, m in panel.items()} if candidates else {}
    return [dict(kind=kind, finish=finish, choices=len(edges),
                 p={k: a[i].item() for k, a in scores.items()}) for i, kind, finish in candidates]


def audit(g):
    from . import play
    state, options = encode(g)
    board, _, indices = state
    player = g.current_player
    for i, edge in enumerate(options):
        if edge.kind != "seize":
            continue
        x, y = edge.src
        tile = g.grid.get_tile(x, y)
        u = g.get_unit_at_position(x, y)
        if tile.type != "h" or tile.player != 3-player or u.health < tile.health:
            continue
        pos = y*15+x if player == 1 else 224-y*15-x
        assert indices[i, 0] == KINDS.index("seize") and indices[i, 2] == pos
        f = board.flatten(1)[:, pos]
        assert f[TERRAIN.index("h")] == 1 and f[9] == -1 and f[20] == 1
        assert round(f[10].item()*tile.max_health) == tile.health and round(f[21].item()*20) == u.health
        clone = deepcopy(g)
        play(clone, edge)
        assert clone.game_over and clone.winner == player and clone.end_reason == "hq_capture"
        for seat, target in ((player, 2.), (3-player, -2.)):
            assert s.train.finish_reward(s.train.outcome(clone, seat), 1, 0., 0.) == (target, True)
        if BOUNDARY:
            moves = (indices[:, 0] == KINDS.index("move")) & (indices[:, 2] == pos)
            scores = {}
            for offset in (0, 1, 2):
                variant = deepcopy(g)
                target_tile = variant.grid.get_tile(x, y)
                assert 0 < u.health + offset <= target_tile.max_health
                target_tile.health = u.health + offset
                obs, choices = encode(variant)
                assert choices == options and torch.equal(obs[2], indices)
                expected = board.clone()
                expected.flatten(1)[10, pos] = target_tile.health / target_tile.max_health
                assert torch.equal(expected, obs[0]) and torch.equal(state[1], obs[1])
                play(variant, choices[i])
                assert variant.game_over == (offset == 0)
                scores[offset] = {}
                for k, model in panel.items():
                    dist, value = model([obs])
                    logits = dist.logits[0]
                    scores[offset][k] = [logits[i].item(), value.item(),
                        (logits[i]-logits[moves].max()).item() if moves.any() else None]
            return scores
        return dict(player=player, features=indices[i].tolist(), choices=len(options),
                    probs={k: m([state])[0].probs[0,i].item() for k,m in panel.items()})
    return None



class Trace:
    def __init__(self, net):
        self.net = net
        self.probs = []
        self.exit = "unavailable"

    def turn(self, g):
        player = g.current_player
        while not g.game_over and g.current_player == player:
            state, slot, _, _ = self.net.act(g)
            board, _, edges = state
            home = ((board[TERRAIN.index("h")] > 0) & (board[9] < 0)).flatten().nonzero().item()
            if board[20].flatten()[home] <= 0:
                continue
            if round(board[21].flatten()[home].item()*20) < round(board[10].flatten()[home].item()*50):
                continue
            mask = (edges[:, 0] == KINDS.index("seize")) & (edges[:, 2] == home)
            if mask.any():
                probs = self.net([state])[0].probs[0]
                self.probs.append(probs[mask].sum().item())
                if edges[slot, 2].item() == home or edges[slot, 0].item() == KINDS.index("end_turn"):
                    self.exit = KINDS[edges[slot, 0].item()]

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
    records = []
    for j in range(16 if PANEL else 128):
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
        if AUDIT:
            records.append([lost(x, seat), None if y.game_over else (building_scores(y) if BUILDINGS else audit(y))])
            continue
        if PANEL:
            responses = {}
            for label, policy in panel.items():
                z = deepcopy(y)
                reseed(r+2)
                trace = Trace(policy)
                s.train.respond(z, seat, None, trace)
                responses[label] = [lost(z, seat), trace.exit, len(trace.probs), max(trace.probs, default=0.)]
            records.append([lost(x, seat), responses])
            continue
        actor = Trace(old) if TRACE else old
        s.train.respond(y, seat, None, actor)
        if TRACE:
            records.append([lost(x, seat), actor.exit, len(actor.probs), max(actor.probs, default=0.)])
        pairs[f"{int(lost(x, seat))}{int(lost(y, seat))}"] += 1
    if AUDIT:
        return path.name, records
    if PANEL:
        prior = json.loads((s.train.OUT / "test109601" / path.name).read_text())
        assert all([k, *a["old"][1:]] == prior[i] and not a["old"][0]
                   for i, (k, a) in enumerate(records))
        return path.name, records
    if TRACE:
        assert pairs == json.loads((s.train.OUT / "test109501" / path.name).read_text())["pairs"]
        return path.name, records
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
    if PANEL:
        panel = dict(models, old=old, champion=s.load(s.ROOT + "step1815552.pt")[0])
        root = s.train.OUT / "test109701"
        if AUDIT:
            for step in (15360,25600,31744,236544,543744,927744):
                panel[str(step)], actual = s.load(f"early109801/step{step}.pt")
                assert step == actual
            root = s.train.OUT / ("test110501" if BOUNDARY else "test109901" if BUILDINGS else "test109801")
    else:
        root = s.train.OUT / ("test109601" if TRACE else "test109501")
    root.mkdir(exist_ok=False)
    for name, row in ordered(job, list(enumerate(paths)), 109501):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, len(row), flush=True)
    print("TEST_COMPLETE")
