"""Track same-turn unit identity during HQ threats, without changing selection."""
from itertools import product
import json
import torch
from . import KINDS
from .hq_trace import HQTrace
from .duel import load, duel
from .evaluate import match
from .eval_pool import ordered
from .independent_trial import Independent
from .train import OUT


class Track(HQTrace):
    def act(self, game):
        turn = game.turn_number
        seat = game.current_player
        units = {(u.y*15+u.x if seat==1 else 224-u.y*15-u.x):u for u in game.units if u.player==seat}
        if getattr(self,"turn",None) != turn:
            self.turn = turn
            self.ids = []
        def uid(src):
            if src not in units:
                return None
            obj = units[src]
            if not any(x is obj for x in self.ids):
                self.ids.append(obj)
            return next(i for i,x in enumerate(self.ids) if x is obj)
        decision = super().act(game)
        (board,_,edges),slot,_,_ = decision
        if turn in self.turns:
            k,_,src,dst = edges[slot].tolist()
            targets = [uid(i) for a,_,i,j in edges.tolist() if a==KINDS.index("attack") and j==self.hq]
            assert None not in targets
            self.turns[turn].setdefault("events",[]).append([targets,uid(src),KINDS[k],src,dst,self.hq])
        return decision


def run(first=72301):
    assert first in (72301,72401)
    torch.set_num_threads(1)
    root=OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    net,_=load("mixk70001/batch2048/step3569664.pt")

    def play(seed,board,seat=1):
        a=Track(Independent(net,True,seed*100))
        if first==72401:
            g=match(a,"K",seed,seat,8192,board)
            return dict(g,board=board,turns=[a.turns],digest=a.policy.digest.hexdigest())
        if board=="B":
            g=match(a,"B",seed,2,16384,"valley")
            old=json.loads((OUT/"test71901"/f"{seed}-2-B-base.json").read_text())
            assert a.policy.digest.hexdigest()==old["digest"]
            return dict(seed=seed,board=board,result=g["result"],turns=[a.turns],digest=old["digest"])
        b=Track(Independent(net,True,seed*100+1))
        g=duel(a,b,seed,1,8192,board)
        return dict(g,board=board,turns=[a.turns,b.turns])

    jobs=[(s,"B") for s in (71903,71904,71908,71909,71912,71915)]
    jobs.extend(product(range(72301,72309),("valley","open","forward")))
    if first==72401:
        jobs=product(range(72401,72417),("valley","open","forward"),(1,2))
    for g in ordered(play,jobs,first):
        p=root/"{seed}-{board}.json".format(**g)
        if first==72401:
            p=root/"{seed}-{board}-{seat}.json".format(**g)
        with p.open("x") as out:
            json.dump(g,out,allow_nan=False)
        print(p.name,g["result"],list(map(len,g["turns"])),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 72301)
