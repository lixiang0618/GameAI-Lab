"""Collect paired starts, sampling before actions. No PPO updates."""
import json
import torch
from .duel import load
from .train import setup, check, OUT, REV
from .potentials import features, NAMES


def play(a,b,seed,seat):
    g,_ = setup(seed,1,"self")
    torch.manual_seed(seed)
    moves=[0,0]
    frames=[]
    while not g.game_over:
        p=g.current_player
        if moves[p-1] >= 8192:
            break
        if sum(moves)%64 == 0:
            check()
            frames.append([g.turn_number, *features(g,1)])
        (a if p==seat else b).act(g)
        moves[p-1]+=1
    result = (1 if g.winner==1 else -1 if g.winner==2 else 0) if g.game_over else None
    return dict(seed=seed,seat=seat,frames=frames,moves=moves,rounds=g.turn_number,
                result=result,reason=g.end_reason)


def main():
    torch.set_num_threads(1)
    root=OUT/"potential_v1"
    root.mkdir(exist_ok=True)
    pairs=[(3241984,2921472),(1815552,2921472),(3241984,1815552),
           (2921472,3853312),(3853312,3241984),(1815552,3853312)]
    # Each matchup appears twice in training, once on independent seeds.
    for i,(left,right) in enumerate(pairs*3):
        def policy(step):
            folder="slow" if step==3853312 else "finish"
            net,n=load(f"{folder}/step{step}.pt")
            assert n==step
            return net
        a,b=policy(left),policy(right)
        for seat in (1,2):
            seed=63101+i
            path=root/f"game-{seed}-{seat}.json"
            if path.exists():
                continue
            row=play(a,b,seed,seat)
            row.update(left=left,right=right,rev=REV,names=NAMES,split="train" if i<12 else "test")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
            print(path.name,row["result"],row["moves"],flush=True)


if __name__=="__main__":
    main()
