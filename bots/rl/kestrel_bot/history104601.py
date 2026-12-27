"""Frozen paired games against historical policies with symmetric decision limits."""
from .coverage82901 import s, torch, json, random, np
from .eval_pool import ordered


@torch.no_grad()
def play(candidate, reference, seed, seat, board=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,_ = s.train.setup(seed,seat,"self",s.train.VALLEY if board is None else board)
    moves = [0,0]
    marks = {}
    while not g.game_over and max(moves)<8192:
        if max(moves) in (256,512,1024,2048) and str(max(moves)) not in marks:
            marks[str(max(moves))] = dict(moves=moves.copy(),**s.train.position_stats(g,seat))
        for key, due in (("4096",max(moves)>=4096),("round200",g.turn_number>=200)):
            if due and key not in marks:
                marks[key] = dict(moves=moves.copy(),**s.train.position_stats(g,seat))
        p = g.current_player
        (candidate if p==seat else reference).act(g)
        moves[p-1] += 1
    return dict(seed=seed,seat=seat,moves=moves,result=s.train.outcome(g,seat),
                marks=marks,position=s.train.position_stats(g,seat),
                reason=g.end_reason if g.game_over else "open")


def job(seed,seat,old_only=False):
    s.init()
    if old_only:
        return f"{seed}-{seat}.json",dict(old=play(s.policy,s.lane.enemy,seed,seat))
    champion,step = s.load(s.ROOT+"step1815552.pt")
    assert step==1815552
    rows = {tag:play(s.policy,net,seed,seat)
            for tag,net in (("champion",champion),("old",s.lane.enemy))}
    return f"{seed}-{seat}.json",rows


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-only",action="store_true")
    old_only = parser.parse_args().old_only
    first = 104701 if old_only else 104601
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat,old_only) for seed in range(first,first+64) for seat in (1,2)]
    for name,rows in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
