"""Replay fixed complete rounds before inspecting eventual leader labels."""
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def replay(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    buys, deaths, trace = [0,0], [0,0], []
    events, clerics, pending, active = [], [], [], {}
    attacks = [0,0]
    counters = [0,0]
    while not g.game_over and g.turn_number < 10:
        p, t = g.current_player, g.turn_number
        before = [sum(u.player == k for u in g.units) for k in (1,2)]
        cells = {(u.y*15+u.x if p == 1 else 224-u.y*15-u.x): (u,u.health)
                 for u in g.units}
        state, i, logp, _ = (policy if p == seat else ref).act(g)
        for u, hp in cells.values():
            if u.player == p and u.type == "C" and id(u) not in active:
                row = dict(p=p,t=t,hp=hp,attack=False,heal=False,hits=[],heals=0)
                active[id(u)] = row
                clerics.append(row)
        edges = state[2]
        if any(u.type == "C" and u.player == p and hp <= 2 for u,hp in cells.values()):
            attack, heal = (edges[:,0] == KINDS.index(k) for k in ("attack","heal"))
            for src in sorted(set(edges[attack,2].tolist()) | set(edges[heal,2].tolist())):
                u, hp = cells[src]
                if hp > 2 or u.type != "C":
                    continue
                assert u.type == "C"
                scores = []
                with torch.no_grad():
                    for net in (policy,ref):
                        dist = net([state])[0]
                        if net is (policy if p == seat else ref):
                            assert abs(float(dist.logits[0,i])-logp) < 1e-5
                        prob = dist.probs[0]
                        a,h = [float(prob[mask & (edges[:,2]==src)].sum()) for mask in (attack,heal)]
                        scores.append([a,h,a/(a+h)])
                row = active[id(u)]
                dual = bool((attack & (edges[:,2]==src)).any() and (heal & (edges[:,2]==src)).any())
                if dual:
                    row.setdefault("scores",scores)
                    row["last"] = scores
                    row["frames"] = row.get("frames",0)+1
                if int(edges[i,2]) == src and (attack[i] or heal[i]):
                    row.setdefault("acted",[]).append([KINDS[int(edges[i,0])],dual,scores])
        kind = KINDS[int(edges[i,0])]
        for k in ("attack","heal"):
            sources = set(edges[edges[:,0] == KINDS.index(k),2].tolist())
            for src in sources:
                uid = id(cells[src][0])
                if uid in active:
                    active[uid][k] = True
        if kind == "heal":
            active[id(cells[int(edges[i,2])][0])]["heals"] += 1
        if kind == "attack":
            attacks[p-1] += 1
            a, hp0 = cells[int(edges[i,2])]
            b, hp1 = cells[int(edges[i,3])]
            assert a.player == p and b.player != p
            alive = {id(u) for u in g.units}
            lost = hp0-(a.health if id(a) in alive else 0)
            dealt = hp1-(b.health if id(b) in alive else 0)
            assert 0 <= lost <= hp0 and 0 <= dealt <= hp1
            events.append([p,t,a.type,hp0,b.type,hp1,lost,dealt])
            for original, target, hit in pending:
                if b is target and a is not original and dealt == hp1:
                    hit["follow"] = True
            if a.type == "C":
                hit = dict(hp=hp0,dead=lost==hp0,kill=dealt==hp1,follow=False,
                           can_heal=int(edges[i,2]) in sources)
                active[id(a)]["hits"].append(hit)
                pending.append((a,b,hit))
        if p != g.current_player:
            active.clear()
            pending.clear()
        if kind == "create_unit":
            buys[p-1] += 1
        for j in (0,1):
            n = sum(u.player == j+1 for u in g.units)
            if before[j] > n:
                assert kind == "attack"
                deaths[j] += before[j]-n
                if j+1 == p:
                    counters[j] += before[j]-n
            assert n == buys[j]-deaths[j]
        if p != g.current_player and not g.game_over:
            hp = [sum(u.health for u in g.units if u.player == k) for k in (1,2)]
            trace.append([t+1, p, buys.copy(), deaths.copy(), hp, counters.copy()])
    return dict(seed=seed, seat=seat, trace=trace, clerics=clerics, events=events, attacks=attacks, over=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    jobs = [(s,p) for a in (114301,114401,115001) for s in range(a,a+32) for p in (1,2)]
    for result in ordered(replay, jobs, 115601):
        print(json.dumps(result), flush=True)
    print("COMPLETE")
