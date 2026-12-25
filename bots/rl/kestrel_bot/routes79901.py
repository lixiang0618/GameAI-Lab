"""Passive move diagnostics. Distances ignore occupancy and movement costs."""
from collections import Counter, deque
from functools import lru_cache
from itertools import product
from .mixk75901 import torch, json, OUT, load, ordered
from .evaluate import match, approach
from . import TERRAIN, KINDS
from .cap79101_review import audit


@lru_cache(maxsize=256)
def distances(water, enemies):
    d = [999]*225
    q = deque(enemies)
    for i in enemies:
        d[i] = 0
    while q:
        i = q.popleft()
        for j in (i-15,i+15,i-1,i+1):
            if 0<=j<225 and (abs(i-j)==15 or i//15==j//15) and j not in water and d[j]==999:
                d[j] = d[i]+1
                q.append(j)
    return d


class Probe:
    def __init__(self, net, choices=False, policy=False, visibility=False, masked=False):
        self.masked = masked
        self.visibility = visibility
        self.policy = policy
        self.choices = choices
        self.net = net
        self.steps = 0
        self.stats = [Counter() for _ in range(3)]

    def act(self, game):
        if self.policy:
            outputs = []
            hook = self.net.register_forward_hook(lambda module, args, out: outputs.append(out[0].logits[0]))
            try:
                result = self.net.act(game)
            finally:
                hook.remove()
            assert len(outputs)==1
        else:
            result = self.net.act(game)
        state, slot = result[:2]
        edge = state[2][slot]
        counts = self.stats[min(2,self.steps//2048)]
        self.steps += 1
        counts["actions"] += 1
        if KINDS[edge[0]] == "move":
            board = state[0]
            src,dst = edge[2:4].tolist()
            enemies = tuple((board[20].flatten()<0).nonzero().flatten().tolist())
            water = frozenset((board[TERRAIN.index("w")].flatten()>0).nonzero().flatten().tolist())
            d = distances(water,enemies)
            if max(d[src],d[dst])<999:
                direct = approach(board,src,dst)
                gain = d[src]-d[dst]
                assert water or gain==direct
                if self.choices:
                    edges = state[2]
                    same = edges[(edges[:,0]==edge[0]) & (edges[:,2]==src),3].tolist()
                    assert dst in same
                    if self.policy:
                        logits = outputs[0][(edges[:,0]==edge[0]) & (edges[:,2]==src)]
                        closer = torch.tensor([d[x] < d[src] for x in same])
                        if self.visibility:
                            # Both convolutions are 3x3. Test the union of all local patches.
                            def sees_enemy(pos):
                                y,x = divmod(pos,15)
                                return any(max(abs(y-e//15),abs(x-e%15))<=2 for e in enemies)
                            label = "near" if any(sees_enemy(p) for p in [src,*same]) else "far"
                            if self.masked and label=="far" and self.steps%4==0:
                                # Offline input ablation only. Keep the same actions and local patches.
                                hidden = board.clone()
                                hidden[12:40].flatten(1)[:,list(enemies)] = 0
                                assert not (hidden[20]<0).any()
                                mask = (edges[:,0]==edge[0]) & (edges[:,2]==src)
                                with torch.no_grad():
                                    alt = self.net([(hidden,state[1],edges)])[0].logits[0,mask].softmax(0)
                                probs = logits.softmax(0)
                                change = probs[closer].sum().item()-alt[closer].sum().item()
                                counts["positive_mass"] += max(0., change)
                                counts["negative_mass"] += max(0., -change)
                                counts["mixed_options"] += int(closer.any() and not closer.all())
                                gains = torch.tensor([d[src]-d[x] for x in same],dtype=torch.float32)
                                counts["gain_change"] += ((probs-alt)*gains).sum().item()
                                counts["samples"] += 1
                                counts["original"] += probs[closer].sum().item()
                                counts["masked"] += alt[closer].sum().item()
                                counts["baseline"] += closer.sum().item()/len(same)
                                counts["tv"] += (alt-probs).abs().sum().item()/2
                            counts[label+"_moves"] += 1
                            counts[label+"_uniform"] += closer.sum().item()/len(same)
                            counts[label+"_policy"] += logits.softmax(0)[closer].sum().item()
                            counts[label+"_actual"] += int(gain>0)
                        counts["uniform_sum"] += closer.sum().item()/len(same)
                        counts["policy_sum"] += logits.softmax(0)[closer].sum().item()
                        counts["top_closer"] += int(closer[logits.argmax()].item())
                    best = d[src]-min(d[x] for x in same)
                    counts["available"] += int(best>0)
                    counts["missed"] += int(best>0 and gain<=0)
                    counts["forced_nonprogress"] += int(best<=0)
                    counts["options"] += len(same)
                counts["moves"] += 1
                counts["progress"] += int(gain>0)
                counts["detour"] += int(gain>0 and direct<=0)
                counts["false_progress"] += int(gain<=0 and direct>0)
        return result


def main(choices=False, policy=False, visibility=False, masked=False, paired=False):
    masked = masked or paired
    visibility = visibility or masked
    policy = policy or visibility
    first = 80401 if paired else 80301 if masked else 80201 if visibility else 80101 if policy else 80001 if choices else 79901
    torch.set_num_threads(1)
    models = {k:load(k)[0] for k in audit(OUT) if k.startswith("cap79101/")}
    assert len(models)==2 and distances(frozenset({1}), (2,))[0]==4
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        games = {}
        for key, net in models.items():
            probe = Probe(net, choices or policy, policy, visibility, masked)
            g = match(probe,"K",seed,seat,16384,board)
            assert probe.steps==g["decisions"]
            games[key] = dict(g, route=probe.stats)
        return f"{seed}-{board}-{seat}.json", dict(board=board,games=games)

    jobs = product(range(first,first+16),("valley","open"),(1,2))
    for name, data in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(data,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--choices",action="store_true")
    parser.add_argument("--policy",action="store_true")
    parser.add_argument("--visibility",action="store_true")
    parser.add_argument("--masked",action="store_true")
    parser.add_argument("--paired", action="store_true")
    main(**vars(parser.parse_args()))
