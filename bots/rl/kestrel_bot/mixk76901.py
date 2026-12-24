"""Offline CUDA linear probes on fixed native scores. Never updates PPO."""
from .mixk76801_review import rows, product, mean, json, root
import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def run():
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(0))
    dst = root/"test76901"
    dst.mkdir(exist_ok=False)
    for n in (5,10,15,20):
        data = [(split,k,w,s) for split,t,k,w,s in rows if t==n]
        assert len(data)==240
        train = torch.tensor([not d[0] for d in data],device="cuda")
        x = torch.tensor([d[3] for d in data],device="cuda",dtype=torch.float64)
        y = torch.tensor([d[2] for d in data],device="cuda",dtype=torch.float64)
        x = (x-x[train].mean(0))/x[train].std(0).clamp_min(1e-6)
        report = {}
        for label,cols in (("critic",[0]),("material",[1,2]),("both",[0,1,2])):
            z = x[:,cols]
            weights = torch.zeros(len(cols)+1,device="cuda",dtype=x.dtype,requires_grad=True)
            optimizer = torch.optim.LBFGS([weights],max_iter=50,line_search_fn="strong_wolfe")

            def closure():
                optimizer.zero_grad()
                logits = z[train]@weights[:-1]+weights[-1]
                loss = binary_cross_entropy_with_logits(logits,y[train])+.01*weights[:-1].square().sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            logits = z@weights.detach()[:-1]+weights.detach()[-1]
            scores = logits.tolist()
            pairs = [(scores[i]>scores[j])+.5*(scores[i]==scores[j])
                     for i,(a,k,w,_) in enumerate(data) if a and w
                     for j,(b,l,v,_) in enumerate(data) if b and not v and k==l]
            assert len(pairs)==321
            report[label] = dict(auc=mean(pairs),weights=weights.tolist(),
                logloss=binary_cross_entropy_with_logits(logits[~train],y[~train]).item())
            print(n,label,report[label])
        with (dst/f"{n}.json").open("x") as f:
            json.dump(report,f,allow_nan=False)
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
