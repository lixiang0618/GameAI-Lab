"""Compare conditional source preferences with identical state weights."""
from .move105601 import job as replay, s, torch, json, np, ordered


def job(seed,seat):
    out = np.zeros((4,2,2,2,6))

    def probe(j,i,board,src,u,v):
        b = board.flatten(1)
        enemies = torch.where(b[20]<0)[0]
        if not len(enemies):
            return
        dist = ((src[:,None]//15-enemies//15).abs()+
                (src[:,None]%15-enemies%15).abs()).amin(1)
        f = torch.stack([torch.ones_like(dist),dist,dist<=3,b[22,src],b[24,src],
                         b[12,src]],1).double()
        for k,mask in enumerate((torch.ones_like(src,dtype=torch.bool),b[12,src]>0)):
            if int(mask.sum())<2:
                continue
            x,y = (u[mask],v[mask]) if i==0 else (v[mask],u[mask])
            weight = (x.sum()+y.sum())/2
            for l,p in enumerate((x,y)):
                out[j,i,k,l] += (weight*(p/p.sum() @ f[mask])).numpy()

    name,_ = replay(seed,seat,probe)
    return name,out.tolist()


if __name__=="__main__":
    root = s.train.OUT/"test105701"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105701):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
