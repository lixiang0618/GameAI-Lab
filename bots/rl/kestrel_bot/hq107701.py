"""Opt-in HQ residual experiment against credit78601/span512."""
import tempfile
import torch
from . import train, encode
from .speed_trial import ROOT
from .stream_trial import run
from .duel import load


def check():
    torch.set_num_threads(1)
    net, step = load(ROOT+"step3323904.pt")
    assert step == 3323904
    net.cuda()
    ck = torch.load(train.OUT/ROOT/"step3323904.pt",map_location="cpu",weights_only=True)
    opt = torch.optim.Adam(net.parameters())
    opt.load_state_dict(ck["optimizer"])
    states = []
    for seat in (1,2):
        g, enemy = train.setup(1400001,seat,"K")
        train.respond(g,seat,enemy)
        states.append(encode(g)[0])
    initial, v = net(states)
    net.enable_hq()
    opt.param_groups[0]["params"].append(net.hq.weight)
    dist, value = net(states)
    assert torch.equal(dist.logits,initial.logits) and torch.equal(value,v)
    for output in (dist.logits[:,0].sum(),value.sum()):
        grad, = torch.autograd.grad(output,net.hq.weight,retain_graph=True)
        assert grad.isfinite().all() and grad.norm()>0
        print("gradient",float(grad.norm()))
    (dist.logits[:,0].sum()+value.sum()).backward()
    opt.step()
    assert net.hq.weight.norm()>0
    with tempfile.TemporaryDirectory(dir=train.OUT) as tmp:
        from pathlib import Path
        file = Path(tmp)/"probe.pt"
        torch.save(dict(model=net.state_dict(),steps=step,rev=train.REV,optimizer=opt.state_dict()),file)
        restored,_ = load(file.resolve())
        restored.cuda()
        resume = torch.optim.Adam(restored.parameters())
        resume.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["optimizer"])
        assert torch.equal(resume.state[restored.hq.weight]["exp_avg"],opt.state[net.hq.weight]["exp_avg"])
        assert torch.equal(restored(states)[0].logits,net(states)[0].logits)
    print("HQ_CHECKED",net.hq.weight.device,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--replicate', action='store_true')
    args = parser.parse_args()
    check()
    run(4,extended=True,tether=True,rotate=True,longer=True,late_k=True,
        credit=512,independent_credit=not args.replicate,hq_context=True)
