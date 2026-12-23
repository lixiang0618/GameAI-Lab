"""Replay frozen B games without changing action selection."""
import json
import torch
from . import KINDS, TYPES, encode
from .hq_trace import HQTrace
from .conditional71701_trial import Conditional
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .train import OUT


class Logged(Conditional):
    def choose(self, dist):
        self.probs = dist.probs[0].tolist()
        return super().choose(dist)


class Watch(HQTrace):
    def act(self, game):
        turn = game.turn_number
        decision = super().act(game)
        (board, _, edges), slot, _, _ = decision
        if board[20].flatten()[self.hq] < 0:
            entry = self.turns[turn]
            entry.setdefault("responses", [])
            choices = [KINDS[k] for k, _, _, dst in edges.tolist()
                       if dst == self.hq and KINDS[k] in ("attack","paralyze")]
            k, _, _, dst = edges[slot].tolist()
            if choices or KINDS[k] == "end_turn":
                entry["responses"].append([self.policy.steps,choices,KINDS[k],dst==self.hq,
                                           round(board[21].flatten()[self.hq].item()*20)])
            if choices:
                from .reflect_eval import undo_clockwise
                state = decision[0]
                for _ in range(self.policy.rotation):
                    state = undo_clockwise(state)
                rows = state[2].tolist()
                order = sorted(range(len(rows)), key=rows.__getitem__)
                probs = dict(zip(order,self.policy.probs))
                def unit(i):
                    src = int(edges[i,2])
                    return [src,TYPES[int(board[12:20].reshape(8,-1)[:,src].argmax())] if src<225 else None,probs[i]]
                targets = [unit(i) for i,e in enumerate(edges.tolist()) if e[0]==KINDS.index("attack") and e[3]==self.hq]
                if "first" not in entry:
                    with torch.no_grad():
                        x,y,z = state
                        distributions = [m([(x,y,z[order])])[0].probs[0].tolist() for m in self.refs]
                    distributions.append(self.policy.probs)
                    ids = [j for j,i in enumerate(order) if int(edges[i,0])==KINDS.index("attack") and int(edges[i,3])==self.hq]
                    sources = {rows[order[j]][2] for j in ids}
                    entry["first"] = []
                    for ps in distributions:
                        attack = sum(ps[j] for j in ids)
                        same = sum(ps[j] for j,i in enumerate(order) if rows[i][2] in sources)
                        competing = sum(ps[j] for j,i in enumerate(order) if rows[i][2] in sources and rows[i][0]==KINDS.index("attack") and j not in ids)
                        entry["first"].append([attack,same,competing])
                    assert abs(attack-sum(t[2] for t in targets))<1e-6
                after = encode(game)[0][2] if not game.game_over and game.turn_number==turn and KINDS[k]!="end_turn" else []
                remaining = sum(int(e[0])==KINDS.index("attack") and int(e[3])==self.hq for e in after)
                entry.setdefault("options",[]).append([targets, unit(slot), KINDS[k], dst, self.hq, remaining])
        return decision


def run():
    torch.set_num_threads(1)
    root = OUT / "test72201"
    root.mkdir(exist_ok=False)
    net, _ = load("mixk70001/batch2048/step3569664.pt")

    refs = [load(p)[0] for p in ("slow/step1815552.pt","control_v1/step3241984.pt",
            "extend64201/batch2048/step3364864.pt","long65401/batch2048/step3569664.pt")]
    def replay(seed):
        original = json.loads((OUT/"test71901"/f"{seed}-2-B-base.json").read_text())
        actor = Logged(net,True,seed*100)
        actor.arm = "base"
        observer = Watch(actor)
        observer.refs = refs
        g = match(observer,"B",seed,2,16384,"valley")
        assert actor.digest.hexdigest() == original["digest"]
        assert all(g[k]==original[k] for k in ("result","reason","decisions","round"))
        return dict(seed=seed,result=g["result"],digest=original["digest"],turns=observer.turns)

    for g in ordered(replay,[(i,) for i in (71903,71904,71908,71909,71912,71915)],72201):
        with (root/f"{g['seed']}.json").open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(g["seed"],g["result"],len(g["turns"]),flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
