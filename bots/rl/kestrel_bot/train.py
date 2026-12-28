"""Single-process PPO trainer with bounded batches and atomic update checkpoints."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter
import psutil
import torch
from arena import GameState, np, REV
from decision_space.valley import VALLEY
from bots.search.monte_carlo_bot import BOTS
from bots.search.monte_carlo_bot.policy_search import strategy
from . import KestrelBot, encode, KINDS

MIRROR = [row[::-1] for row in VALLEY]
OUT = Path("outputs/kestrel")
POOL = ("RandomBot","SimpleBot","SimpleBot","MediumBot","MediumBot","AdvancedBot","K","K")
PAYOFF = {"win":2., "loss":-2., "draw":-1.}


def potential(game,seat):
    margin=sum(u.health if u.player==seat else -u.health for u in game.units)
    return .2*math.tanh(margin/100.)


def finish_reward(status,age,before,after,*,tempo=False,action_cap=8192):
    # Undiscounted potential differences cancel, including the final reset.
    if status!="open":
        bonus=.5*max(0.,1.-age/8192) if tempo and status=="win" else 0.
        return PAYOFF[status]+bonus-before,True
    if age>=action_cap:
        return -1.-before,True
    return after-before,False


def check():
    if torch.cuda.is_initialized() and torch.cuda.memory_reserved()>2*1024**3:
        raise RuntimeError("CUDA reservation exceeds project budget")
    if (psutil.virtual_memory().available<1200*1024**2 or psutil.Process().memory_info().rss>(3_000_000_000 if torch.cuda.is_initialized() else 850_000_000)
            or psutil.disk_usage(str(OUT)).free<20*1024**3):
        raise RuntimeError("Low resources. Last complete PPO update retained.")


def setup(seed,seat,name,board=VALLEY):
    g=GameState(np.array(board,dtype=object),num_players=2,seed=seed,max_turns=None)
    rng=Random(seed+1)
    if name=="self":
        return g,None
    if name in ("K","B"):
        return g,strategy(g,3-seat,rng,name)
    return g,BOTS[name](g,3-seat,rng=rng)


def respond(g,seat,enemy,frozen=None):
    if not g.game_over and g.current_player!=seat:
        if enemy is None:
            frozen.turn(g)
        else:
            enemy.take_turn()
        if not g.game_over and g.current_player!=seat:
            raise RuntimeError("Opponent failed to yield")


def outcome(g,seat):
    if not g.game_over:
        return "open"
    return "draw" if g.winner is None else "win" if g.winner==seat else "loss"


def gae(rewards,values,ends,bootstrap,gamma=0.999,lam=0.98):
    carry=0.
    advantages=[]
    for reward,value,done in reversed(list(zip(rewards,values,ends))):
        discount=0. if done else gamma
        carry=reward+discount*bootstrap-value+discount*lam*carry
        advantages.append(carry)
        bootstrap=value
    return torch.tensor(advantages[::-1],dtype=torch.float32)


def window_gae(rewards,values,ends,last,lam,span):
    """Bootstrap each window from its actual successor without crossing terminals."""
    stop = len(rewards)
    return torch.cat([gae(rewards[i:i+span],values[i:i+span],ends[i:i+span],
                          values[i+span] if i+span<stop else last,gamma=1.,lam=lam)
                      for i in range(0,stop,span)])


def endgame(seed,seat,name):
    # Only the initial position comes from scripted play. No action labels.
    g,enemy=setup(seed,seat,name)
    teacher=strategy(g,seat,Random(seed+2),"K")
    # Save the state just before a winning attack/seize. Never pass the
    # teacher's action, scores or hidden state to the learning agent.
    finish = []
    def capture(fn):
        def wrapped(*args,**kwargs):
            before=g.clone_for_search()
            for method in ("attack","seize"):
                vars(before).pop(method,None)
            result=fn(*args,**kwargs)
            if g.game_over and g.winner==seat:
                finish.append(before)
            return result
        return wrapped
    for method in ("attack","seize"):
        setattr(g,method,capture(getattr(g,method)))
    for _ in range(120):
        respond(g,seat,enemy)
        if g.game_over:
            break
        teacher.take_turn()
        if g.game_over:
            break
    if not finish:
        return setup(seed,seat,name)
    g=finish[-1]
    g.rng.seed(seed+4)
    enemy.game_state=g
    return g,enemy


def continuation_limit(name,long_duels):
    return 8192 if long_duels and name in ("K","AdvancedBot","self") else 4096


def action_stats(data):
    """One segment of one game. Count opportunities before applying the action."""
    counts=Counter()
    attack=KINDS.index("attack")
    for state,slot,_,_ in data:
        kinds=state[2][:,0].tolist()
        kind=KINDS[kinds[slot]]
        counts[kind]+=1
        if attack in kinds:
            counts["attack_available"]+=1
            if kind=="end_turn":
                counts["end_with_attack"]+=1
    return dict(steps=len(data),**counts)


def position_stats(g,seat):
    # Log at segment boundaries only. Never feed diagnostics into rewards.
    return dict(rounds=g.turn_number,
                units=[sum(u.player==p for u in g.units) for p in (seat,3-seat)],
                hp=[sum(int(u.health) for u in g.units if u.player==p) for p in (seat,3-seat)])


def collect(net,frozen,update,n,carry=None,lam=0.98,long_duels=False,mix_maps=False,league=None,
            finish_reward_v1=False,shaper=None,mirror_transform=None,fixed_seat=None,opening=None,gae_span=None,action_cap=8192):
    if shaper is not None and not finish_reward_v1:
        raise ValueError("Shaping requires the undiscounted finish objective")
    phi=potential if shaper is None else shaper
    data=[]
    segment=0
    rewards=[]
    ends=[]
    results=Counter()
    split=Counter()
    completed=[]
    encounters=Counter()
    boards=Counter()
    rng=Random(120000+update)
    g=None
    age=0
    continued=False
    snapshot=frozen
    # Keep the frozen opponent for the lifetime of the match.
    # Defer a scheduled practice start until a match ends. Coalesce missed slots.
    group="standard"
    due=league is None and ((carry is not None and carry.pop("due",False)) or update%4==2)
    if carry and "game" in carry:
        g,seat,name,enemy,snapshot,age=carry.pop("game")
        group=carry.pop("group","standard")
        board=carry.pop("board","valley")
        warm=False
        continued=True
        encounters["continued:"+name]+=1
    pool=POOL if frozen is None else POOL+("self","self")
    for i in range(n):
        if i%64==0:
            check()
        if g is None or g.game_over or (ends and ends[-1]):
            segment=i
            age=0
            snapshot=frozen
            seat=rng.choice((1,2))
            if fixed_seat is not None:
                if fixed_seat not in (1,2):
                    raise ValueError(fixed_seat)
                seat=fixed_seat
            if league is None:
                name=rng.choice(pool)
            else:
                name,snapshot,group=league.choose(rng)
            budget = getattr(league, "seat_budget", None)
            if budget is not None:
                seat = budget.choose(getattr(snapshot, "version", name), seat)
            seed=rng.randrange(100000,900000)
            warm=due
            due=False
            if warm:
                name="MediumBot"
            # A separate draw keeps opponent and engine seed sampling unchanged.
            mirrored=mix_maps and not warm and Random(seed+900000).getrandbits(1)
            board="mirror" if mirrored else "valley"
            if opening is not None and not warm and name == "self" and group != "hq_start":
                board, layout = opening(seed)
                g, enemy = setup(seed, seat, name, layout)
            elif group=="hq_start":
                g,enemy=league.start_threat(seed,seat)
            else:
                g,enemy=(endgame(seed,seat,name) if warm else
                         setup(seed,seat,name,MIRROR if mirrored else VALLEY))
            warm=warm and g.turn_number>0
            encounters[("finish:" if warm else "")+name]+=1
            respond(g,seat,enemy,snapshot)
        boards[board]+=1
        if finish_reward_v1:
            before=phi(g,seat)
        transform = mirror_transform if board=="mirror" else None
        data.append(net.act(g,transform=transform) if transform else net.act(g))
        age+=1
        respond(g,seat,enemy,snapshot)
        status=outcome(g,seat)
        reward,done=(finish_reward(status,age,before,0. if g.game_over or age>=action_cap else phi(g,seat),
                                   action_cap=action_cap,tempo=getattr(shaper,"mode",None)=="tempo_v1")
                     if finish_reward_v1 else (PAYOFF.get(status,0.),g.game_over))
        ends.append(done)
        rewards.append(reward)
        if done:
            completed.append(dict(reason=g.end_reason if g.game_over else "training_budget",
                segment=action_stats(data[segment:]),position=position_stats(g,seat),group=group,version=getattr(snapshot,"version",name),board=board,opponent=name,seat=seat,age=age,finish=warm,result=status))
            if getattr(league, "seat_budget", None) is not None:
                league.seat_budget.finish(completed[-1])
            results[status]+=1
            split[("finish:" if warm else "full:")+status]+=1
    with torch.no_grad():
        last=0.
        if not ends[-1]:
            bootstrap_state=encode(g)[0]
            last=net([transform(bootstrap_state) if transform else bootstrap_state])[1].item()
    # GAE already bootstraps incomplete segments. Carry only engine state,
    # never stale policy samples. Leave the next curriculum start available.
    limit=8192 if long_duels and group=="recovery" else continuation_limit(name,long_duels)
    if finish_reward_v1:
        limit=action_cap
    retained=carry is not None and "game" not in carry and not ends[-1] and not warm and age<limit
    if due and carry is not None:
        carry["due"]=True
    if retained:
        carry["group"]=group
        carry["board"]=board
        carry["game"]=(g,seat,name,enemy,snapshot,age)
    states,acts,logp,vals=zip(*data)
    if gae_span is None:
        adv=gae(rewards,vals,ends,last,gamma=1. if finish_reward_v1 else .999,lam=lam)
    else:
        if not finish_reward_v1 or n!=1024 or gae_span not in (512,1024):
            raise ValueError("Invalid matched GAE window")
        adv=window_gae(rewards,vals,ends,last,lam,gae_span)
    return (states,torch.tensor(acts),torch.tensor(logp),adv,adv+torch.tensor(vals)),dict(
        reward_mode=shaper.mode if shaper is not None else ("finish_v1" if finish_reward_v1 else "sparse"),
        reward_sum=sum(rewards),reward_nonzero=sum(abs(x)>1e-9 for x in rewards),
        segment=None if ends[-1] else action_stats(data[segment:]),
        position=position_stats(g,seat),seat=seat,group=group,version=getattr(snapshot,"version",name),board_steps=dict(boards),continuation_limit=limit,practice_pending=due,completed=completed,gae_lambda=lam,outcomes=dict(results),split=dict(split),opponents=dict(encounters),cut=int(not ends[-1]),continued=continued,retained=retained,age=age)


def optimize(net,opt,batch,*,anchor=None,kl_log=None,entropy_coef=.01,clip_eps=.2,clip_log=None,adv_cap=None,adv_stats=None,anchor_coef=.1,actor_weights=None,aux_backward=None):
    states,acts,old,adv,returns=batch
    device=next(net.parameters()).device
    acts,old,adv,returns=(x.to(device) for x in (acts,old,adv,returns))
    if actor_weights is not None:
        actor_weights = adv.new_tensor(actor_weights)
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    if adv_stats is not None:
        tail = adv.abs() > 3
        adv_stats.update(positive=int((adv > 3).sum()), negative=int((adv < -3).sum()),
                         tail_mass=float(adv[tail].abs().sum()/adv.abs().sum().clamp_min(1e-8)))
    if adv_cap is not None:
        adv = adv.clamp(-adv_cap, adv_cap)
    for _ in range(3):
        for ids in torch.randperm(len(states)).split(32):
            subset=[states[i] for i in ids.tolist()]
            dist,v=net(subset)
            ids=ids.to(device)
            ratio=(dist.log_prob(acts[ids])-old[ids]).exp()
            if clip_log is not None:
                clip_log.append(((ratio.detach()-1).abs() > clip_eps).float().mean())
            surrogate=torch.minimum(ratio*adv[ids],ratio.clamp(1-clip_eps,1+clip_eps)*adv[ids])
            actor=-(surrogate if actor_weights is None else surrogate*actor_weights[ids]).mean()
            critic=(v-returns[ids]).square().mean()
            loss=actor+.5*critic-entropy_coef*dist.entropy().mean()
            if anchor is not None:
                with torch.no_grad():
                    ref,_=anchor(subset)
                mask=ref.logits.isneginf()
                delta=ref.logits.masked_fill(mask,0.)-dist.logits.masked_fill(mask,0.)
                penalty=(ref.probs*delta).sum(-1).mean()
                loss=loss+anchor_coef*penalty
                kl_log.append(penalty.detach())
            opt.zero_grad()
            loss.backward()
            if aux_backward is not None:
                aux_backward(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
    return loss.item()


def checkpoint_due(completed,total,interval):
    return completed in (1,total) or completed%interval==0


def run(updates,n,lam=0.98,lr=None,long_duels=False,mix_maps=False,device="cuda",save_every=1,champion=None,
        league_factory=None,align_mirror=False):
    mirror_transform=None
    if align_mirror:
        from .reflect_eval import reflect
        mirror_transform=reflect
    if save_every<1:
        raise ValueError("Invalid checkpoint interval")
    if lr is not None and not 0 < lr < 1:
        raise ValueError("Invalid learning rate")
    if not 0 <= lam <= 1:
        raise ValueError('Expected GAE lambda in [0, 1]')
    torch.set_num_threads(1)
    torch.manual_seed(1901)
    OUT.mkdir(parents=True,exist_ok=True)
    check()
    proc=psutil.Process()
    if os.name=="nt":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if device!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA training required")

    net=KestrelBot().to(device)
    sampler=deepcopy(net).cpu().eval()
    opt=torch.optim.Adam(net.parameters(),lr=0.0003)
    path=OUT/"latest.pt"
    first=steps=0
    frozen=None
    if path.exists():
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck.get("align_mirror",False)!=align_mirror:
            raise ValueError("Checkpoint orientation mismatch")
        assert ck["rev"]==REV
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first,steps=ck["update"],ck["steps"]
        if ck["frozen"] is not None:
            frozen=deepcopy(sampler).eval()
            frozen.load_state_dict(ck["frozen"])
        torch.set_rng_state(ck["rng"])
    # Adam restores its own learning rate, so override only after loading.
    if lr is not None:
        for group in opt.param_groups:
            group["lr"]=lr
    league=None
    if champion:
        from .league import League
        league=(league_factory or League)(OUT,sampler,champion)
    carry={}
    version=f"step{steps}.pt"
    shaper=None
    if OUT.name in ("manual_v1","learned_v1","control_v1","hq_v1","tempo_v1"):
        from .potentials import Shaper
        shaper=Shaper(OUT.name,OUT.parent/"potential_v1"/"outcome.pt")
        if not path.is_file() or (ck.get("shaping_id")!=shaper.identity and steps!=2921472):
            raise ValueError("Expected rollback seed or matching reward checkpoint")
    for u in range(first,first+updates):
        t=perf_counter()
        sampler.load_state_dict(net.state_dict())
        if league and (u==first or u%20==0):
            league.recent=deepcopy(sampler).eval()
            league.recent.version=version
        if u and u%20==0:
            frozen=deepcopy(sampler).eval()
        batch,stats=collect(sampler,frozen,u,n,carry,lam,long_duels,mix_maps,league,
                            finish_reward_v1=OUT.name=="finish" or shaper is not None,shaper=shaper,
                            mirror_transform=mirror_transform)
        stats["align_mirror"]=align_mirror
        if league_factory and league:
            league.observe(stats["completed"])
        sampled=perf_counter()
        loss=optimize(net,opt,batch)
        trained=perf_counter()
        del batch
        steps+=n
        check()
        saving=checkpoint_due(u+1-first,updates,save_every)
        save_start=perf_counter()
        if league:
            version=stats["archive"]=league.save(net,steps,u+1)
        if saving:
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),update=u+1,steps=steps,
                            shaping_id=shaper.identity if shaper else None,align_mirror=align_mirror,
                            rng=torch.get_rng_state(),rev=REV,frozen=frozen.state_dict() if frozen else None),
                       OUT/"latest.tmp")
            os.replace(OUT/"latest.tmp",path)
        save_s=perf_counter()-save_start
        row=dict(saved=saving,save_s=round(save_s,4),device=str(next(net.parameters()).device),gpu_peak=torch.cuda.max_memory_allocated(),update=u+1,steps=steps,lr=opt.param_groups[0]["lr"],loss=loss,collect_s=round(sampled-t,3),
                 optimize_s=round(trained-sampled,3),seconds=round(perf_counter()-t,2),
                 rss=proc.memory_info().rss,**stats)
        with (OUT/"metrics.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        print(row,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--updates",type=int,default=20)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--gae-lambda",type=float,default=0.98)
    p.add_argument("--lr",type=float)
    p.add_argument("--branch",choices=["slow","mixed","finish","manual_v1","learned_v1","control_v1"])
    p.add_argument("--long-duels",action="store_true")
    p.add_argument("--device",choices=["cuda"],default="cuda")
    p.add_argument("--save-every",type=int,default=1)
    p.add_argument("--champion",help="Enable league with a pinned branch-relative checkpoint")
    args=p.parse_args()
    if args.branch in ("finish","manual_v1","learned_v1","control_v1") and not (args.long_duels and args.champion):
        p.error("finish experiments require --long-duels and --champion")
    if args.branch:
        OUT=OUT/args.branch
        if not (OUT/"latest.pt").is_file():
            p.error("Seed branch/latest.pt with a frozen checkpoint first")
    run(args.updates,args.steps,args.gae_lambda,args.lr,args.long_duels,args.branch=="mixed",args.device,args.save_every,args.champion)
