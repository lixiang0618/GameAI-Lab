"""Isolated CUDA gradient check. No optimizer steps or evaluation data."""
from collections import Counter
from hashlib import sha256
import json
import torch
from . import KINDS, TERRAIN
from .speed_trial import ROOT, load, train


def verified_wins():
    root = train.OUT / "labels110701"
    lines = root.with_suffix(".log").read_text().splitlines()
    assert "LABELS_COMPLETE" in lines
    rows = [json.loads(line) for line in lines if line.startswith("[2")]
    assert [r[0] for r in rows] == list(range(2110001, 2114097))
    files = {int(p.stem) for p in root.glob("*.pt")}
    assert files == {seed for seed, labels, _ in rows if labels}
    seen, wins, counts = set(), [], Counter()
    for seed, labels, reason in rows:
        if not labels:
            continue
        data = torch.load(root/f"{seed}.pt", weights_only=True, map_location="cpu")
        assert sorted(data) == sorted(labels)
        for key, item in data.items():
            board, info, edges = item["state"]
            edge = edges[item["index"]]
            assert edge[0] == KINDS.index("seize")
            cell = board.flatten(1)[:, edge[2]]
            assert cell[TERRAIN.index("h")] == 1 and cell[9] == -1 and cell[20] == 1
            win = round(cell[21].item()*20) >= round(cell[10].item()*50)
            assert win == item["win"] == bool(int(key))
            digest = sha256(board.numpy().tobytes()+info.numpy().tobytes()).digest()
            counts[win, item["player"]] += 1
            if win and digest not in seen:
                wins.append(item)
            seen.add(digest)
    print("AUDIT", counts, "unique", len(seen), "unique wins", len(wins))
    return wins


def terminal_loss(net, wins):
    if not wins or not all(r["win"] for r in wins):
        raise ValueError("Require confirmed immediate wins")
    dist, _ = net([r["state"] for r in wins])
    ids = torch.tensor([r["index"] for r in wins], device=dist.logits.device)
    return -dist.log_prob(ids).mean()


if __name__ == "__main__":
    torch.set_num_threads(1)
    wins = verified_wins()
    assert torch.cuda.is_available()
    net, step = load(ROOT+"step3323904.pt")
    assert step == 3323904
    net.cuda()
    original = {k: v.clone() for k, v in net.state_dict().items()}
    loss = terminal_loss(net, wins)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in net.critic.parameters())
    norms = {k: p.grad.norm().item() for k, p in net.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert norms["actor.0.weight"] > 0 and norms["cnn.0.weight"] > 0
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
    with torch.no_grad():
        for p in net.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-1e-3)
        after = terminal_loss(net, wins)
        assert after < loss
        net.load_state_dict(original)
        assert all(torch.equal(original[k], v) for k, v in net.state_dict().items())
    print("CUDA_CHECK", loss.item(), after.item(), norm.item(), norms)
