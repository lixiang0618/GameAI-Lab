"""Exact chain-rule KL by action kind and within-kind choice on frozen paths."""
from .history104601 import s, torch, json, random, np, ordered
from . import KINDS


@torch.no_grad()
def job(seed,seat):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = json.loads((s.train.OUT/"test104801"/name).read_text())["marks"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    out = np.zeros((4,2,len(KINDS),5))
    while not g.game_over and g.turn_number<80:
        n,p = g.turn_number,g.current_player
        i = int(p!=seat)
        actor,other = (s.policy,s.lane.enemy) if not i else (s.lane.enemy,s.policy)
        state,a,logp,_ = actor.act(g)
        if (sum(out[n//20,i,:,0])%8)==0:
            lp,lq = [net([state])[0].logits[0].double() for net in (actor,other)]
            assert abs(float(lp[a])-logp)<1e-5
            x,y = lp.softmax(0),lq.softmax(0)
            kind = state[2][:,0]
            def group(v):
                return v.new_zeros(len(KINDS)).scatter_add_(0,kind,v)
            u,v = group(x),group(y)
            kl = group(x*(x.log()-y.log()))-u+v
            between = u*(u.clamp_min(1e-100).log()-v.clamp_min(1e-100).log())-u+v
            assert (kl>=between-1e-9).all() and torch.isfinite(kl).all()
            out[n//20,i,:,1:] += torch.stack((u,v,between,kl-between),1).numpy()
        out[n//20,i,int(state[2][a,0]),0] += 1
        if p==2 and g.current_player==1:
            assert all(saved[n][k]==v for k,v in s.train.position_stats(g,seat).items())
    assert g.turn_number==80
    return name,dict(kinds=KINDS,stats=out.tolist())


if __name__=="__main__":
    root = s.train.OUT/"test105501"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105501):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
