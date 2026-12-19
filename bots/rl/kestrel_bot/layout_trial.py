"""Matched map perturbations without orientation correction or retraining."""
from itertools import product
import json
import torch
from .train import OUT
from .duel import load
from .evaluate import match
from .eval_pool import ordered


def run(arm,first):
    ck = f"{arm}/batch2048/step3364864.pt"
    policy,_ = load(ck)
    root = OUT/f"layout{first}"/arm
    root.mkdir(parents=True,exist_ok=True)

    def play(board,bot,seed,seat):
        game = match(policy,bot,seed,seat,8192,board)
        game.update(checkpoint=ck,board=board)
        return game

    jobs = product(("valley","forward","open"),("AdvancedBot","MasterBot","K"),
                   range(first,first+4),(1,2))
    todo = {root/("-".join(map(str,key))+".json"):key for key in jobs}
    todo = {p:key for p,key in todo.items() if not p.exists()}
    for path,r in zip(todo,ordered(play,todo.values(),first),strict=True):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(r))
        temp.replace(path)
        print(arm,path.name,r["result"],r["decisions"],flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first",type=int,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for arm in ("streams6492","mixed6492"):
        run(arm,args.first)
    print("LAYOUT_COMPLETE",flush=True)
