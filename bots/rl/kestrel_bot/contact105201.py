"""Measure first health loss and first attack, without modifying play."""
from .history104601 import s, torch, json, random, np, ordered
from . import KINDS


@torch.no_grad()
def job(seed,seat):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test105001"/name).read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    records = {}
    owners = (seat,3-seat)
    while not g.game_over and g.turn_number<80:
        n = g.turn_number+1
        p = g.current_player
        state,a,*_ = (s.policy if p==seat else s.lane.enemy).act(g)
        edge = state[2][a]
        if KINDS[int(edge[0])]=="attack":
            src = int(edge[2]) if p==1 else 224-int(edge[2])
            assert bool(state[0][12].flatten()[int(edge[2])])==any(
                r[2] is None and u.player==p and u.y*15+u.x==src for u,r in records.values())
            for u,r in records.values():
                if r[2] is None and u.player==p and u.y*15+u.x==src:
                    if r[4] is None:
                        r[4] = n
                    break
        alive = {id(u):u for u in g.units if u.type=="W"}
        for uid,u in alive.items():
            if uid not in records:
                records[uid] = (u,[owners.index(u.player),n,None,None,None])
        for uid,(u,r) in records.items():
            if r[2] is None:
                if uid not in alive:
                    r[2] = n
                if r[3] is None and (uid not in alive or u.health<u.max_health):
                    r[3] = n
    rows = [r for _,r in records.values()]
    assert [r[:3] for r in rows]==saved
    return name,rows


if __name__=="__main__":
    root = s.train.OUT/"test105201"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105201):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
