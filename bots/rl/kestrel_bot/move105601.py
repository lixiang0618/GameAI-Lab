"""Split movement KL into source choice and conditional destination choice."""
from .drift105501 import s, torch, json, random, np, ordered, KINDS


@torch.no_grad()
def job(seed,seat,probe=None):
    s.init()
    name = f"{seed}-{seat}.json"
    saved = np.array(json.loads((s.train.OUT/"test105501"/name).read_text())["stats"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self")
    counts = np.zeros((4,2),dtype=int)
    out = np.zeros((4,2,8,3))
    move = KINDS.index("move")
    while not g.game_over and g.turn_number<80:
        j,i = g.turn_number//20,int(g.current_player!=seat)
        actor,other = (s.policy,s.lane.enemy) if not i else (s.lane.enemy,s.policy)
        state,a,*_ = actor.act(g)
        counts[j,i] += 1
        if counts[j,i]%8!=1:
            continue
        mask = state[2][:,0]==move
        if not mask.any():
            continue
        src,idx = torch.unique(state[2][mask,2],return_inverse=True)
        types = state[0][12:20].flatten(1)[:,src]
        assert (types.sum(0)==1).all()
        x,y = [net([state])[0].logits[0].double().softmax(0)[mask] for net in (actor,other)]
        def group(v):
            return v.new_zeros(len(src)).scatter_add_(0,idx,v)
        u,v = group(x),group(y)
        if probe is not None:
            probe(j,i,state[0],src,u,v)
        q = v*(u.sum()/v.sum())
        source = u*(u.log()-q.log())-u+q
        dest = group(x*((x/u[idx]).log()-(y/v[idx]).log()))
        out[j,i] += (types.double()@torch.stack((u,source,dest),1)).numpy()
    assert np.array_equal(counts,saved[...,0].sum(2))
    assert np.allclose(out[...,0].sum(2),saved[:,:,move,1],rtol=0,atol=1e-7)
    assert np.allclose(out[...,1:].sum((2,3)),saved[:,:,move,4],rtol=0,atol=1e-7)
    return name,out.tolist()


if __name__=="__main__":
    root = s.train.OUT/"test105601"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105601):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
