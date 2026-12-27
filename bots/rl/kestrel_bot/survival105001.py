"""Frozen Warrior survival by purchase round, with equal follow-up."""
from .history104601 import s, torch, json, random, np, ordered


@torch.no_grad()
def job(seed,seat):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test104901"/name).read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    records = {}
    owners = (seat,3-seat)
    while not g.game_over and g.turn_number<80:
        n = g.turn_number+1
        p = g.current_player
        (s.policy if p==seat else s.lane.enemy).act(g)
        alive = {id(u):u for u in g.units if u.type=="W"}
        for uid,u in alive.items():
            if uid not in records:
                records[uid] = (u,[owners.index(u.player),n,None])
        for uid,(_,r) in records.items():
            if r[2] is None and uid not in alive:
                r[2] = n
        if p==2 and g.current_player==1 and str(n) in saved:
            for i,row in enumerate(saved[str(n)]):
                group = [r for _,r in records.values() if r[0]==i]
                assert len(group)==row["buy"].get("W",0)
                assert sum(r[2] is not None for r in group)==row["dead"].get("W",0)
    assert g.turn_number==80
    return name,[r for _,r in records.values()]


if __name__=="__main__":
    root = s.train.OUT/"test105001"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105001):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
