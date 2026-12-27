"""Observe immediate first-attack HP exchanges on the same frozen paths."""
from .history104601 import s, torch, json, random, np, ordered
from . import KINDS


@torch.no_grad()
def job(seed,seat,probe=None):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test105201"/name).read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    records = {}
    owners = (seat,3-seat)
    while not g.game_over and g.turn_number<80:
        n = g.turn_number+1
        p = g.current_player
        before = {u.y*15+u.x:(u,int(u.health)) for u in g.units}
        state,a,*_ = (s.policy if p==seat else s.lane.enemy).act(g)
        edge = state[2][a]
        alive = {id(u) for u in g.units}
        if KINDS[int(edge[0])]=="attack":
            src,dst = (int(x) if p==1 else 224-int(x) for x in edge[2:4])
            u,hp = before[src]
            v,target = before[dst]
            assert u.player==p and v.player!=p
            if u.type=="W" and records[id(u)][3] is None:
                dealt = target-(int(v.health) if id(v) in alive else 0)
                taken = hp-(int(u.health) if id(u) in alive else 0)
                assert 0<=dealt<=target and 0<=taken<=hp
                records[id(u)][3] = [n,hp,v.type,target,dealt,taken]
                if probe is not None:
                    records[id(u)][3].append(probe(state,a))
        for u in g.units:
            if u.type=="W" and id(u) not in records:
                records[id(u)] = [u,owners.index(u.player),n,None]
    assert len(records)==len(saved)
    out = []
    for (_,i,b,hit),r in zip(records.values(),saved):
        assert (i,b,hit and hit[0])==(r[0],r[1],r[4])
        out.append(hit)
    return name,out


if __name__=="__main__":
    root = s.train.OUT/"test105301"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105301):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
