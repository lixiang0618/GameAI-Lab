"""Immutable per-update policies and match-level opponent selection."""
from copy import deepcopy
import os
from pathlib import Path
from uuid import uuid4
import torch
from arena import REV


def category(draw):
    return ("recent" if draw<4 else "history" if draw<7 else
            "champion" if draw<9 else "baseline")


class League:
    def __init__(self,root,template,champion):
        self.root=Path(root)
        archive=self.root/"league"
        self.run=archive/uuid4().hex
        self.run.mkdir(parents=True)
        self.template=template
        self.champion=self.load(self.root/champion)
        anchor=os.environ.get("KESTREL_ANCHOR")
        self.anchor=self.load(self.root/anchor) if anchor else None
        self.history=sorted(self.root.glob("step*.pt"))
        self.history.extend(sorted(archive.glob("*/*.pt")))
        self.history=[p for p in self.history if p!=self.root/champion]
        self.history.sort(key=lambda p:int(p.stem[4:]))
        if not self.history:
            raise ValueError("Missing historical policies")
        self.recent=None
        self.stratified=os.environ.get("KESTREL_STRATIFIED")=="1"
        self.starts=0

    def load(self,path):
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck["rev"]!=REV or ck.get("count_power",0):
            raise ValueError("Incompatible opponent")
        model=deepcopy(self.template).eval()
        model.load_state_dict(ck["model"])
        model.version=str(path.relative_to(self.root))
        return model

    def save(self,net,steps,update):
        path=self.run/f"step{steps}.pt"
        if path.exists():
            raise FileExistsError(path)
        tmp=path.with_suffix(".tmp")
        torch.save(dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},
                        steps=steps,update=update,rev=REV),tmp)
        os.replace(tmp,path)
        self.history.append(path)
        return str(path.relative_to(self.root))

    def choose(self,rng):
        if self.stratified:
            # Count fresh games only. Never interrupt a carried duel.
            draw=(10,4,0,11,7,9,12,5,1,8)[self.starts%10]
            self.starts+=1
            if draw>=10:
                return ("RandomBot","SimpleBot","MediumBot")[draw-10],None,"recovery"
        else:
            draw=rng.randrange(10)
        # Stratified cycles never draw 3. Replace only their first history
        # slot, preserving both recent and both champion matches.
        if draw==(4 if self.stratified else 3) and self.anchor is not None:
            return "self",self.anchor,"anchor"
        group=category(draw)
        if group=="baseline":
            return rng.choice(("AdvancedBot","K")),None,group
        if group=="recent":
            other=self.recent
        elif group=="champion":
            other=self.champion
        else:
            # Exclude the most recent generation where older snapshots exist.
            other=self.load(rng.choice(self.history[:-20] or self.history[:-1] or self.history))
        return "self",other,group
