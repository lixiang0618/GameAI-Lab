"""Match round-level purchases and survivors by type against frozen replays."""
from collections import Counter
from .history104601 import s, torch, json, random, np, ordered
from . import KINDS, TYPES


@torch.no_grad()
def job(seed,seat):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test104801"/name).read_text())["marks"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    assert not g.units
    players = (seat,3-seat)
    buys = [Counter(),Counter()]
    spent = [Counter(),Counter()]
    marks = {}
    while not g.game_over and g.turn_number<80:
        p = g.current_player
        i = players.index(p)
        gold = g.player_gold[p]
        state,a,*_ = (s.policy if i==0 else s.lane.enemy).act(g)
        edge = state[2][a]
        if KINDS[int(edge[0])]=="create_unit":
            t = TYPES[int(edge[1])]
            buys[i][t] += 1
            cost = gold-g.player_gold[p]
            assert cost>0
            spent[i][t] += int(cost)
        if p==2 and g.current_player==1:
            n = g.turn_number
            m = saved[n-1]
            assert all(m[k]==v for k,v in s.train.position_stats(g,seat).items())
            if n in (10,20,40,60,80):
                rows = []
                for j,owner in enumerate(players):
                    alive = Counter(u.type for u in g.units if u.player==owner)
                    assert alive<=buys[j]
                    dead = buys[j]-alive
                    assert sum(dead.values())==m["losses"][j]
                    rows.append(dict(buy=dict(buys[j]),dead=dict(dead),spent=dict(spent[j])))
                marks[n] = rows
    assert 80 in marks
    return name,marks


if __name__=="__main__":
    root = s.train.OUT/"test104901"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,104901):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
