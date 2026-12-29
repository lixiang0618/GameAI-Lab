"""Frozen round-ten leave-one-batch-out diagnostics, run on CCNU only."""
from pathlib import Path
import json
import torch
from early_summary import read


def main():
    root = Path("outputs/kestrel")
    states = read(root/"exchange115301.log")
    keys, features, labels = [], [], []
    for stem in ("lead114301", "lead114401", "cross115001"):
        batch = read(root/(stem+".log"))
        assert len(batch) == 64
        for key in sorted(batch):
            s,p = key
            row = states[key]["trace"][-1]
            assert row[:2] == [10,2]
            b,d,h = [v[p-1]-v[2-p] for v in row[2:5]]
            keys.append(key)
            features.append([1,p,b-d,h])
            labels.append({"win":1,"loss":0,"open":-1}[batch[key]["result"]])
    assert len(set(keys)) == len(states) == 192
    x,y = [torch.tensor(v,device="cuda",dtype=torch.float64) for v in (features,labels)]
    for start in range(0,192,64):
        test = list(range(start,start+64))
        train = [i for i in range(192) if i not in test and labels[i]>=0]
        assert not {keys[i][0] for i in train} & {keys[i][0] for i in test}
        z = x.clone()
        z[:,1:] = (x[:,1:]-x[train,1:].mean(0))/x[train,1:].std(0)
        preds = []
        for cols in ([0,1],[0,1,2],[0,1,3],[0,1,2,3]):
            a = z[train][:,cols]
            w = a.new_zeros(len(cols))
            reg = torch.eye(len(cols),device=a.device,dtype=a.dtype)
            reg[0,0] = 0
            for _ in range(12):
                prob = (a@w).sigmoid()
                grad = a.T@(prob-y[train])+reg@w
                w -= torch.linalg.solve(a.T@((prob*(1-prob))[:,None]*a)+reg,grad)
            assert grad.abs().max().item() < 1e-7
            preds.append((z[test][:,cols]@w).sigmoid().tolist())
        for i,pr in zip(test,zip(*preds)):
            print(json.dumps(dict(seed=keys[i][0],seat=keys[i][1],y=labels[i],prob=pr)))
    print("COMPLETE")


if __name__ == "__main__":
    main()
