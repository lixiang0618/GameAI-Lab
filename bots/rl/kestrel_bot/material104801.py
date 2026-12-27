"""Replay frozen duels to separate recruitment and attrition at equal rounds."""
from collections import Counter
from .history104601 import s, torch, json, random, np, ordered
from . import KINDS


@torch.no_grad()
def job(seed,seat):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test104701"/name).read_text())["old"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    players = (seat,3-seat)
    initial = s.train.position_stats(g,seat)["units"]
    counts = [Counter(),Counter()]
    moves = [0,0]
    marks = []
    checked = set()
    while not g.game_over and max(moves)<4096:
        k = str(max(moves))
        if k in saved["marks"] and k not in checked:
            assert dict(moves=moves.copy(),**s.train.position_stats(g,seat))==saved["marks"][k]
            checked.add(k)
        p = g.current_player
        idx = players.index(p)
        state,a,*_ = (s.policy if idx==0 else s.lane.enemy).act(g)
        kind = KINDS[int(state[2][a,0])]
        counts[idx][kind] += 1
        moves[p-1] += 1
        if p==2 and g.current_player==1 and not g.game_over:
            pos = s.train.position_stats(g,seat)
            losses = [initial[i]+counts[i]["create_unit"]-pos["units"][i] for i in range(2)]
            assert min(losses)>=0
            marks.append(dict(**pos,losses=losses,counts=[dict(c) for c in counts],
                              gold=[int(g.player_gold[j]) for j in players]))
            if len(marks)==80 and "2048" in checked:
                break
    assert {"256","512","1024","2048"}<=checked
    return name,dict(seed=seed,seat=seat,marks=marks,checked=sorted(checked))


if __name__=="__main__":
    root = s.train.OUT/"test104801"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,104801):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
