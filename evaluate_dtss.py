"""Run the executable specification against the pinned engine. No training."""
from datetime import datetime, timezone
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

from arena import new_game

ROOT = Path(__file__).resolve().parent
PIN = "77e0a549bfaabc0b6c5803cbbadb8c935c454c71"
NAMES = dict(create_unit="BUY", move="MOVE", seize="SEIZE", heal="HEAL", cure="CURE")
BOUNDARIES = {"terrain_duel":[(4,0),(4,1),(7,0),(7,1)],"charge":[2,3,4],"lethal":[6,7,8],"archer":[1,2,3,4,5],"rogue":[1,3,7],"round":[0,1],"regen":[1,24,25,26],"heal_gap":[0,1,2,3],"wait_flags":[0,1,2,3],"haste_cd":[0,1,2],"haste_range":[0,1,2,3],"spell_range":[1,2,3],"cooldown":[0,1,2],"gold": [199,200,201], "points":[4,5,6], "range":[0,1,3,4],
              "missing":[0,1,7,8], "paralysis":[0,1,2]}


BOUNDARIES["initiative"] = [(seed,f,early) for seed in (1,4,7) for f in (0,1) for early in (0,1)]
BUFFS = ("attack_buff","defence_buff")
for skill in BUFFS:
    BOUNDARIES[skill+"_range"] = [0,1,2,3]
    BOUNDARIES[skill+"_cooldown"] = [0,1,2]
    BOUNDARIES[skill+"_turns"] = [0,1,3]


def project(g):
    V = {}
    for a in g.units:
        V[a.unit_id] = dict(p=a.player,t=a.type,pos=(a.x,a.y),origin=(a.original_x,a.original_y),
            attack_buff_turns=a.attack_buff_turns,defence_buff_turns=a.defence_buff_turns,
            attack_buff_cooldown=a.attack_buff_cooldown,defence_buff_cooldown=a.defence_buff_cooldown,
            hp=a.health,paralysis=a.paralyzed_turns,cooldown=a.paralyze_cooldown,haste_cd=a.haste_cooldown,move=a.can_move,act=a.can_attack,
            moved=a.has_moved,distance=a.distance_moved,haste=a.is_hasted,refreshed=a.haste_refreshed)
    B = {(t.x,t.y):[t.player,t.health,t.regenerating] for row in g.grid.tiles
         for t in row if t.is_capturable()}
    return dict(p=g.current_player,g=dict(g.player_gold),n=g._next_unit_id,B=B,V=V,
                z=(g.winner,g.end_reason) if g.game_over else None,
                E=set(g.eliminated_players),enabled=set(g.enabled_units),round=g.turn_number,limit=g.max_turns,rng=g.rng.getstate())


def reference(g,u):
    k,i,*args = u if len(u)>1 else (u[0],None)
    units = {v.unit_id:v for v in g.units}
    event = ()
    if k == "BUY":
        t,q = args
        old = g.player_gold[i]
        a = g.create_unit(t,*q,player=i)
        if a:
            event = (a.unit_id,old-g.player_gold[i],g.player_gold[i])
    elif k == "END_TURN":
        if not g.game_over:
            r = g.end_turn()
            event = (r["total"],r["healing"]["total_healed"],r["healing"]["total_cost"])
    elif k == "WAIT":
        # Controller contract, not a Gym action. False means action spent.
        a = units.get(i)
        if (not g.game_over and a and a.player==g.current_player and a.health>0
                and not a.is_paralyzed() and a.can_attack):
            event = (g.end_unit_turn(a),)
    elif k == "RESIGN":
        if not g.game_over and i not in g.eliminated_players:
            g.resign(i)
            event = (i,g.winner)
    else:
        a = units[i]
        q = (a.x,a.y)
        if k == "ATTACK":
            r = g.attack(a,units[args[0]])
            if r["damage"]:
                event = tuple(r[f] for f in ("damage","counter_damage","attacker_alive","target_alive",
                    "charge_bonus","flank_bonus","evade","attack_buff","defence_buff"))
        elif k == "MOVE" and g.move_unit(a,*args[0]):
            event = (q,(a.x,a.y),a.distance_moved)
        elif k == "CANCEL" and g.cancel_move(a):
            event = (q,(a.x,a.y))
        elif k == "SEIZE":
            r = g.seize(a)
            if "damage" in r:
                event = tuple(r[f] for f in ("damage","remaining_hp","captured","game_over"))
        elif k in ("HEAL","CURE","PARALYZE","HASTE","ATTACK_BUFF","DEFENCE_BUFF"):
            result = getattr(g,k.lower())(a,units[args[0]])
            if result:
                event = (result,)
    x = project(g)
    return x,(int(bool(event)),event,tuple(x[f] for f in ("p","g","B","V","z","E","enabled","round","limit")))


def cases():
    end = ("END_TURN",)
    for seed,forest,early in BOUNDARIES["initiative"]:
        q = (3,1) if forest else (2,2)
        rogue,barbarian = ("ATTACK",0,1),("ATTACK",1,0)
        seq = [end,end,("BUY",1,"R",(1,1)),end,("BUY",2,"B",(5,3)),end,
               ("MOVE",0,q),end,("MOVE",1,(3,2))]
        seq += [barbarian,end,rogue] if early else [end,rogue,end,barbarian]
        if seed==1 or (seed==4 and forest):
            seq += [end,barbarian if early else rogue]
        yield new_game(seed),seq,("initiative",(seed,forest,early))
    for seed,forest in BOUNDARIES["terrain_duel"]:
        q = (3,1) if forest else (2,2)
        attack = ("ATTACK",0,1)
        seq = [end,end,("BUY",1,"R",(1,1)),end,("BUY",2,"B",(5,3)),end,
               ("MOVE",0,q),end,("MOVE",1,(3,2)),end,attack,end,end,attack]
        if (seed,forest)!=(7,0):
            seq += [end,end,attack]
        yield new_game(seed),seq,("terrain_duel",(seed,forest))
    yield new_game(7),[("BUY",1,"W",(1,1)),end,("BUY",2,"W",(5,3)),end,
        ("MOVE",0,(3,2)),end,("MOVE",1,(4,2)),("ATTACK",1,0),end,
        ("ATTACK",0,1),end,("ATTACK",1,0)],("opening",7)
    for hp in (7,8):
        g = new_game(7)
        g.place_unit("W",2,2,1).health = 5
        g.place_unit("W",3,2,2).health = hp
        yield g,[("ATTACK",0,1)],("duel",hp)
    hit = ("ATTACK",0,1)
    for kind in "WMCBAKRS":
        for target in "WMCBAKRS":
            for distance in (1,2):
                g = new_game(7)
                g.place_unit(kind,1,2,1)
                g.place_unit(target,1+distance,2,2)
                yield g,[hit],None
    for n in BOUNDARIES["archer"]:
        for terrain in ("m","p"):
            g = new_game(7)
            g.grid.get_tile(0,2).type = terrain
            g.place_unit("A",0,2,1)
            g.place_unit("A",n,2,2)
            yield g,[hit],("archer",n)
    for n in BOUNDARIES["charge"]:
        g = new_game(7)
        g.place_unit("K",0,2,1)
        g.place_unit("B",n+1,2,2)
        yield g,[("MOVE",0,(n,2)),hit],("charge",n)
    for n in BOUNDARIES["lethal"]:
        for side in (1,2):
            g = new_game(7)
            a = g.place_unit("W",1,2,1)
            b = g.place_unit("W",2,2,2)
            if side==1: a.health = n-2
            else: b.health = n
            yield g,[hit,("END_TURN",)],("lethal",n)
    for seed in BOUNDARIES["rogue"]:
        for terrain in ("p","f"):
            g = new_game(seed)
            g.grid.get_tile(1,2).type = terrain
            g.place_unit("R",1,2,1).is_hasted = True
            g.place_unit("B",2,2,2)
            g.place_unit("W",2,3,1)
            yield g,[hit,hit],("rogue",seed)
    for tag in ("ally","paralyzed","lethal","buff","spent","self","counter"):
        g = new_game(7)
        a = g.place_unit("R",1,2,1)
        b = g.place_unit("W",2,2,1 if tag=="ally" else 2)
        if tag=="spent": a.can_attack = False
        if tag=="paralyzed": b.paralyzed_turns = 1
        if tag=="lethal": b.health = 1
        if tag=="buff": a.attack_buff_turns = b.defence_buff_turns = 1
        if tag=="counter": b.attack_buff_turns = a.defence_buff_turns = 1
        yield g,[hit if tag!="self" else ("ATTACK",0,0)],None
    g = new_game(7)
    g.place_unit("W",5,3,1)
    g.place_unit("W",6,3,2).health = 1
    g.place_unit("W",3,2,2)
    g.grid.get_tile(6,3).health = 5
    yield g,[hit,("END_TURN",),("END_TURN",)],None

    end = ("END_TURN",)
    for n in BOUNDARIES["round"]:
        g = new_game(7,2)
        g.end_turn()
        g.turn_number = n
        yield g,[end]*4,("round",n)
    for n in BOUNDARIES["regen"]:
        g = new_game(7)
        t = g.grid.get_tile(6,3)
        t.health,t.regenerating = n,True
        yield g,[end,end],("regen",n)
    for gap in (0,2):
        g = new_game(7)
        g.player_gold[2] = 0
        g.place_unit("W",6,3,2).health -= gap
        yield g,[end,("BUY",2,"A",(5,3))],None
    for n in BOUNDARIES["heal_gap"]:
        g = new_game(7)
        a = g.place_unit("W",5,3,2)
        a.health -= n
        g.player_gold[2] = 0
        yield g,[end,end,end],("heal_gap",n)
    g = new_game(7)
    g.place_unit("M",1,2,1)
    g.place_unit("W",2,2,2)
    yield g,[("PARALYZE",0,1)]+[end]*5,None
    for skill in BUFFS:
        g = new_game(7)
        g.place_unit("S",1,2,1)
        yield g,[(skill.upper(),0,0)]+[end]*6,None
    g = new_game(7)
    g.place_unit("W",6,3,1)
    yield g,[("SEIZE",0),end,end,("MOVE",0,(6,2)),end],None
    g = new_game(7)
    yield g,[("BUY",1,"W",(1,1)),end,end,("MOVE",0,(2,1)),("BUY",1,"W",(1,1))],None

    for skill,other in (BUFFS,BUFFS[::-1]):
        cmd = skill.upper()
        for suffix in ("_range","_cooldown","_turns"):
            key = skill+suffix
            for n in BOUNDARIES[key]:
                g = new_game(7)
                a = g.place_unit("S",1,2,1)
                d = n if suffix=="_range" else 1
                b = g.place_unit("W",1+d,2,1) if d else a
                if suffix!="_range":
                    setattr(a if suffix=="_cooldown" else b,key,n)
                yield g,[(cmd,0,b.unit_id)],(key,n)
        for tag in ("enemy","stunned","caster_stunned","wrong","spent","ready"):
            g = new_game(7)
            a = g.place_unit("W" if tag=="wrong" else "S",1,2,1)
            b = g.place_unit("W",2,2,2 if tag=="enemy" else 1)
            g.place_unit("S",3,2,1)
            a.is_hasted = True
            if tag=="spent": a.can_attack = False
            if tag=="stunned": b.paralyzed_turns = 2
            if tag=="caster_stunned": a.paralyzed_turns = 1
            yield g,[(cmd,0,1),(cmd,2,1),(other.upper(),0,1)],None
    for flags in BOUNDARIES["wait_flags"]:
        g = new_game(7)
        a = g.place_unit("W",2,2,1)
        a.is_hasted = bool(flags & 1)
        a.haste_refreshed = bool(flags & 2)
        yield g,[("WAIT",0)]*3,("wait_flags",flags)
    for tag in ("enemy","stunned","ended","spent","missing"):
        g = new_game(7)
        a = g.place_unit("W",2,2,2 if tag=="enemy" else 1)
        if tag=="stunned": a.paralyzed_turns = 1
        if tag=="ended": g.resign(2)
        if tag=="spent": a.can_attack = False
        yield g,[("WAIT",int(tag=="missing"))],None
    g = new_game(7)
    a = g.place_unit("W",6,3,1)
    a.is_hasted = True
    yield g,[("SEIZE",0),("WAIT",0),("SEIZE",0)],None
    g = new_game(7)
    g.place_unit("W",2,2,1)
    yield g,[("MOVE",0,(3,2)),("WAIT",0),("CANCEL",0)],None
    for key in ("haste_cd","haste_range"):
        for n in BOUNDARIES[key]:
            g = new_game(7)
            a = g.place_unit("S",1,2,1)
            d = n if key=="haste_range" else 1
            a.haste_cooldown = n if key=="haste_cd" else 0
            if d:
                g.place_unit("W",1+d,2,1)
            yield g,[("HASTE",0,int(bool(d)))],(key,n)
    for tag in ("enemy","paralyzed","hasted","moved","wrong","spent"):
        g = new_game(7)
        a = g.place_unit("W" if tag=="wrong" else "S",1,2,1)
        b = g.place_unit("W",2,2,2 if tag=="enemy" else 1)
        if tag=="paralyzed": b.paralyzed_turns = 1
        if tag=="hasted": b.is_hasted = True
        if tag=="spent": a.can_attack = False
        seq = [("MOVE",1,(3,2))] if tag=="moved" else []
        yield g,seq+[("HASTE",0,1),("MOVE",1,(2,1))],None
    g = new_game(7)
    g.place_unit("S",1,2,1)
    g.player_gold[1] = 400
    yield g,[("BUY",1,"W",(1,1)),("HASTE",0,1),("MOVE",1,(2,1)),("BUY",1,"W",(1,1))],None
    for key in ("spell_range","cooldown"):
        for n in BOUNDARIES[key]:
            g = new_game(7)
            a = g.place_unit("M",1,2,1)
            a.paralyze_cooldown = n if key=="cooldown" else 0
            a.is_hasted = True
            g.place_unit("W",1+(n if key=="spell_range" else 1),2,2)
            g.place_unit("W",1,3,2)
            g.place_unit("M",2,1,1)
            yield g,[("PARALYZE",0,1),("PARALYZE",0,2),("PARALYZE",3,1)],(key,n)
    for tag in ("friend","wrong","spent","stunned"):
        g = new_game(7)
        a = g.place_unit("W" if tag=="wrong" else "M",1,2,1)
        b = g.place_unit("W",2,2,1 if tag=="friend" else 2)
        if tag=="spent": a.can_attack = False
        if tag=="stunned": a.paralyzed_turns = 1
        yield g,[("PARALYZE",0,1)],None
    for n in BOUNDARIES["gold"]:
        g = new_game(7)
        g.player_gold[1] = n
        yield g,[("BUY",1,"W",(1,1))],("gold",n)
    for n in BOUNDARIES["points"]:
        for haste in (False,True):
            g = new_game(7)
            a = g.place_unit("W",6,3,1)
            a.health,a.is_hasted = 5,haste
            g.grid.get_tile(6,3).health = n
            yield g,[("SEIZE",0),("SEIZE",0)],("points",n)
    for key in ("range","missing","paralysis"):
        for n in BOUNDARIES[key]:
            g = new_game(7)
            g.place_unit("C",1,2,1)
            d = n if key=="range" else 1
            if d:
                b = g.place_unit("W",1+d,2,1)
                b.health = 15-n if key=="missing" else 8
                if key=="paralysis":
                    b.paralyzed_turns = n
                    b.can_attack = b.can_move = not n
            yield g,[("CURE" if key=="paralysis" else "HEAL",0,int(bool(d)))],(key,n)
    g = new_game(7)
    g.place_unit("W",2,2,1)
    yield g,[("MOVE",0,(3,2)),("CANCEL",0),("CANCEL",0),("RESIGN",2),("MOVE",0,(3,2))],None
    for q in [(x,y) for x in range(8) for y in range(6)]:
        g = new_game(7)
        g.place_unit("W",2,2,1)
        g.place_unit("C",2,1,1)
        g.place_unit("W",3,2,2)
        yield g,[("MOVE",0,q)],None


def rule_probes(m):
    """BUY, game_state.py 791-813. Change one factor from a valid purchase."""
    results = {}
    for tag in ("running","turn","active","known","enabled","building","owner","empty","funds","exact"):
        g = new_game(7)
        p,t,q = 1,"W",(1,1)
        if tag=="running": g.resign(2)
        if tag=="turn": p,q = 2,(5,3)
        if tag=="active": g.eliminated_players.add(1)
        if tag=="known": t = "?"
        if tag=="enabled": g.set_enabled_units(["M"])
        if tag=="building":
            q = next((a.x,a.y) for row in g.grid.tiles for a in row if a.type=="h" and a.player==1)
        if tag=="owner": q = (5,3)
        if tag=="empty": g.place_unit("W",*q,1)
        if tag=="funds": g.player_gold[1] = 199
        if tag=="exact": g.player_gold[1] = 200
        m["T"] = {(a.x,a.y):a.type for row in g.grid.tiles for a in row}
        u = ("BUY",p,t,q)
        x = project(g)
        answer = m["legal"](m["T"],x,u)
        expected = reference(g,u)
        results[tag] = answer == bool(expected[1][0]) == (tag=="exact") and m["step"](x,u)==expected
    return results


def evaluate(m):
    counts = Counter()
    errors,seen,covered = [],set(),set()
    pairs = {b+k:{} for b in BUFFS for k in ("_turns","_cooldown")}
    rng_pair = {}
    rounds = {}
    wait_pair = {}
    haste_pair = {}
    cooldown_pair = {}
    witnesses,transitions = {},{}
    collisions = []
    first_errors = []
    initiative = {}
    terrain_results = {}
    opening_steps,duel_winners = 0,{}
    for idx,(g,seq,label) in enumerate(cases()):
        T = m["T"] = {(a.x,a.y):a.type for row in g.grid.tiles for a in row}
        x = project(g)
        terrain_case = label and label[0]=="terrain_duel"
        active = label and label[0]=="initiative"
        if active or terrain_case or label==("opening",7):
            seed = label[1][0] if active or terrain_case else 7
            evades = []
            x = m["initial"](T,{q:b[0] for q,b in x["B"].items()},seed=seed)
            x["limit"] = g.max_turns
            assert x==project(g)
        first = None
        for t,u in enumerate(seq,1):
            before = project(g)
            pred = m["legal"](T,deepcopy(before),u)
            one,out = m["step"](deepcopy(before),u)
            x,y = m["step"](x,u)
            ref,event = reference(g,u)
            if active:
                seed,forest,early = label[1]
                assert event[0]
                assert (ref["rng"]!=before["rng"]) == (t==(12 if early else 11))
                if u[0]=="ATTACK" and u[1]==1:
                    assert event[1][0]==8 and not event[1][6]
                if t==len(seq):
                    assert ref["z"]==(1 if not early and len(seq)==15 else 2,"elimination")
                    initiative[str(label[1])] = ref["z"][0]
            if terrain_case:
                assert event[0]
                draw = before["rng"] != ref["rng"]
                assert draw == (t in (11,14))
                if draw:
                    evades.append(event[1][6])
                if t==len(seq):
                    expected = {(4,0):[False,True],(4,1):[True,True],
                                (7,0):[False,False],(7,1):[False,True]}
                    assert evades==expected[label[1]]
                    assert ref["z"]==(1 if any(evades) else 2,"elimination")
                    terrain_results[str(label[1])] = dict(evades=evades,winner=ref["z"][0],steps=t)
            if label==("opening",7):
                opening_steps += 1
                assert event[0] and (not ref["z"] if t<len(seq) else ref["z"]==(2,"elimination"))
            if label and label[0]=="duel":
                duel_winners[label[1]] = ref["z"][0]
                assert ref["z"]==(label[1]-6,"elimination")
            key = (tuple(sorted(T.items())),repr(before),u)
            if transitions.setdefault(key,(ref,event)) != (ref,event):
                collisions.append([idx,t])
            counts["steps"] += 1
            counts[("TN","FP","FN","TP")[2*event[0]+int(pred)]] += 1
            if event[0] and pred:
                covered.add(u[0])
            if t==1 and label and label[0] in BOUNDARIES:
                assert label[1] in BOUNDARIES[label[0]]
                seen.add(label)
            if t==1 and label and label[0] in pairs and label[1] in (0,1):
                field,n = label
                hidden = deepcopy(before)
                assert hidden["V"][int(field.endswith("_turns"))].pop(field)==n
                pairs[field][n] = (hidden,event[0])
            if t==1 and label in (("rogue",1),("rogue",7)) and T[1,2]=="p":
                hidden = deepcopy(before)
                hidden.pop("rng")
                rng_pair[label[1]] = (hidden,event[1])
            if t==1 and label and label[0]=="round":
                hidden = deepcopy(before)
                rounds[hidden.pop("round")] = (hidden,ref["z"])
            if t==1 and label in (("wait_flags",0),("wait_flags",2)):
                hidden = deepcopy(before)
                wait_pair[hidden["V"][0].pop("refreshed")] = (hidden,event[1])
            if t==1 and label in (("haste_cd",0),("haste_cd",1)):
                hidden = deepcopy(before)
                haste_pair[hidden["V"][0].pop("haste_cd")] = (hidden,event[0])
            if t==1 and label in (("cooldown",0),("cooldown",1)):
                hidden = deepcopy(before)
                cooldown_pair[hidden["V"][0].pop("cooldown")] = (hidden,event[0])
            if label==("points",6) and t==1:
                hidden = deepcopy(before)
                bit = hidden["V"][0].pop("haste")
                witnesses[bit] = (hidden,ref["V"][0]["act"])
            checks = dict(legal=pred==bool(event[0]),state=one==ref,output=out==event,
                          trajectory=x==ref and y==event)
            v = list(x["V"].values())
            checks["invariant"] = (len({a["pos"] for a in v})==len(v)
                and all(a["pos"] in T and 0<a["hp"]<=g.unit_data[a["t"]]["health"] for a in v)
                and all(0<=a["haste_cd"]<=2 and 0<=a["cooldown"]<=2 and 0<=a["paralysis"]<=3 for a in v)
                and all(0<=a[b+"_turns"]<=3 and 0<=a[b+"_cooldown"]<=2 for a in v for b in BUFFS)
                and min(x["g"].values())>=0
                and all(0<row[1]<=g.grid.get_tile(*q).max_health for q,row in x["B"].items())
                and (event[0] or one==before))
            if u[0]=="ATTACK" and event[0]:
                damage,counter,alive,survives,*_ = event[1]
                checks["invariant"] &= (damage>=1 and (survives or not counter)
                    and alive==(u[1] in x["V"]) and survives==(u[2] in x["V"]))
            if u[0]=="END_TURN" and event[0]:
                checks["invariant"] &= (x["p"]==3-before["p"] and
                    x["round"]==before["round"]+int(before["p"]==2) and
                    sum(x["g"].values())==sum(before["g"].values())+event[1][0]-event[1][2])
            if u[0]=="WAIT" and event[0]:
                actor = x["V"][u[1]]
                checks["invariant"] &= not actor["refreshed"] and actor["act"]==event[1][0]
            for k,ok in checks.items():
                counts[k] += int(ok)
            if not all(checks.values()):
                errors.append(dict(case=idx,step=t,command=u,failed=[k for k in checks if not checks[k]],
                    fields=[k for k in ref if ref[k]!=one.get(k)],expected=repr(event[:2]),got=repr(out[:2])))
            if not checks["trajectory"] and first is None:
                first = t
        if first is not None:
            first_errors.append([idx,first])
        if len(seq)>1:
            counts["runs"] += 1
            counts["exact"] += int(first is None)
    cd = cooldown_pair[0][0]==cooldown_pair[1][0] and cooldown_pair[0][1]!=cooldown_pair[1][1]
    ablation = witnesses[0][0]==witnesses[1][0] and witnesses[0][1]!=witnesses[1][1]
    inventory = {NAMES.get(k,k.upper()) for k in new_game(7).get_legal_actions()} | {"RESIGN","CANCEL","WAIT"}
    total = counts["steps"]
    union = counts["TP"]+counts["FP"]+counts["FN"]
    # No estimate of global rule coverage until a full rule inventory exists.
    return dict(initiative=initiative,terrain_duels=terrain_results,opening_steps=opening_steps,duel_winners=duel_winners,first_divergence=first_errors,M1=dict(actions=sorted(covered),missing=sorted(inventory-covered),rule_coverage=None),
        M2=dict(rng_required=rng_pair[1][0]==rng_pair[7][0] and rng_pair[1][1]!=rng_pair[7][1],round_required=rounds[0][0]==rounds[1][0] and rounds[0][1]!=rounds[1][1],buff_fields={k:v[0][0]==v[1][0] and v[0][1]!=v[1][1] for k,v in pairs.items()},wait_bit_required=wait_pair[False][0]==wait_pair[True][0] and wait_pair[False][1]!=wait_pair[True][1],haste_cd_required=haste_pair[0][0]==haste_pair[1][0] and haste_pair[0][1]!=haste_pair[1][1],cooldown_counterexample=cd,repeated_pairs=total-len(transitions),collisions=collisions,haste_counterexample=ablation,sufficiency=None),
        M3=dict(**{k:counts[k] for k in ("TP","FP","FN","TN")},micro_jaccard=counts["TP"]/union),
        M4=[counts["state"],total],M5=[counts["output"],total],
        M6=[counts["exact"],counts["runs"]],M7=[len(seen),sum(map(len,BOUNDARIES.values()))],
        M8=[counts["invariant"],total],errors=errors)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    pin = subprocess.check_output(["git","-C",str(ROOT/".upstream"),"rev-parse","HEAD"],text=True).strip()
    if pin!=PIN:
        raise RuntimeError(pin)
    doc = (ROOT/"00_DTSS.md").read_text(encoding="utf8")
    blocks = re.findall(r"```python\n(.*?)```",doc,re.S)
    if len(blocks)<6:
        raise RuntimeError("Missing specification or example blocks")
    m = {}
    for block in blocks[:3]:
        exec(block,m)
    report = evaluate(m)
    g = new_game(7)
    a = g.place_unit("M",1,2,1)
    b = g.place_unit("W",2,2,2)
    assert g.paralyze(a,b)
    ticks = []
    for _ in range(5):
        g.end_turn()
        ticks.append((b.paralyzed_turns,a.paralyze_cooldown,b.can_attack))
    assert ticks==[(2,2,False),(2,1,False),(1,1,False),(1,0,False),(0,0,True)]
    report["engine_only_ticks"] = ticks
    report.update(engine=pin,model_sha256=hashlib.sha256(doc.encode()).hexdigest(),seed=7)
    report["M1"]["buy_probes"] = rule_probes(m)
    # Negative control: the equality boundary must catch an incorrect strict comparison.
    mutant = {}
    exec("\n".join(blocks[:3]).replace('>= stats[t][0]','> stats[t][0]'),mutant)
    report["mutation_caught"] = any(e["command"][0]=="BUY" and "legal" in e["failed"] for e in evaluate(mutant)["errors"])
    out = ROOT/"outputs/dtss"
    out.mkdir(parents=True,exist_ok=True)
    path = out/"latest.json"
    report["run"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    def save(status):
        report["status"] = status
        data = json.dumps(report,indent=2)
        (out/(report["run"]+".json")).write_text(data,encoding="utf8")
        path.write_text(data,encoding="utf8")
        return data
    baseline = out/"last_pass.json"
    previous = json.loads(baseline.read_text()) if baseline.exists() else None
    report["regression"] = []
    if previous:
        report["previous_run"] = previous["run"]
        report["regression"] = [k for k in ("M4","M6","M7") if report[k][1]<previous[k][1]]
        report["regression"] += sorted(set(previous["M1"]["actions"])-set(report["M1"]["actions"]))
    save("INCOMPLETE")
    for block in blocks[3:]:
        exec(block,m)
    for name in ("test_game_rules.py","test_dtfs.py"):
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p",name],cwd=ROOT,check=True)
    failed = (len(report["initiative"])!=12 or len(report["terrain_duels"])!=4 or report["opening_steps"]!=12 or report["duel_winners"]!={7:1,8:2} or not report["M2"]["rng_required"] or not report["M2"]["round_required"] or not all(report["M2"]["buff_fields"].values()) or not report["M2"]["wait_bit_required"] or not report["M2"]["haste_cd_required"] or not report["M2"]["cooldown_counterexample"] or not all(report["M1"]["buy_probes"].values()) or report["errors"] or report["regression"] or report["M2"]["collisions"]
              or not report["mutation_caught"] or not report["M2"]["haste_counterexample"]
              or report["M7"][0]!=report["M7"][1] or report["M4"][1]<79
              or report["M6"][1]<7 or report["M7"][1]<17 or len(report["M1"]["actions"])<7)
    data = save("FAIL" if failed else "PASS_SCOPED")
    if not failed:
        baseline.write_text(data,encoding="utf8")
    print(data)
    return int(bool(failed))


if __name__=="__main__":
    sys.exit(main())
