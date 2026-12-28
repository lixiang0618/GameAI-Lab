"""Threshold sensitivity after one paired PPO update. Diagnostic inputs only."""
from .aux110901 import run, torch


class Threshold:
    def split(self, wins, other):
        # verified_wins traverses ascending seeds, one positive per seed.
        assert len(wins) == 25 and len(other) == 592
        self.groups = [wins[::5], other]
        return [w for i, w in enumerate(wins) if i % 5]

    @torch.no_grad()
    def measure(self, arm, net):
        results = []
        for group in self.groups:
            scores = []
            for i in range(0, len(group), 16):
                states, slots = [], []
                for row in group[i:i+16]:
                    board, info, edges = row["state"]
                    slot = row["index"]
                    cell = edges[slot, 2]
                    hp = round(board.flatten(1)[21, cell].item()*20)
                    assert 1 <= hp <= 20 and len(edges) > 1
                    for offset in (0, 1):
                        b = board.clone()
                        b.flatten(1)[10, cell] = (hp+offset)/50
                        states.append((b, info, edges))
                        slots.append(slot)
                logits = net(states)[0].logits.double()
                ids = torch.tensor(slots, device=logits.device)[:, None]
                odds = logits.gather(1, ids) - logits.scatter(1, ids, -torch.inf).logsumexp(1, True)
                assert odds.isfinite().all()
                scores.append(odds.reshape(-1, 2).cpu())
            results.append(torch.cat(scores))
        if arm == "control":
            self.ref = results
        for a, b in zip(results, self.ref):
            delta = a-b
            contrast = delta[:, 0]-delta[:, 1]
            print(arm, len(a), "odds_log", a.mean(0).tolist(), "gain", delta.mean(0).tolist(),
                  "interaction mean/median/positive", contrast.mean().item(),
                  contrast.median().item(), (contrast > 0).sum().item())
            if arm == "zero":
                assert torch.equal(a, b)


if __name__ == "__main__":
    run(Threshold(), seed_offset=1501001)
