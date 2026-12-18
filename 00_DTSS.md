# TempoForge DTSS · 逐动作状态转移与输出函数

一次调用 `next_state, output = step(state, command)`。以下定义标准双人无雾下的 **购买、移动、占领**。未定义的战斗、技能、回合结算和投降会显式报错。三个动作均不抽随机数。

| 输入 u | 允许条件（详见下方代码） | δ 写入的状态 | λ 返回的事件 |
|---|---|---|---|
| BUY(p,t,q) | 当前玩家、空置己方兵营、人数和金币合格 | 金币减价格，加入满血新兵，编号加一 | 新兵编号、花费、余额 |
| MOVE(i,q) | 有移动权，空终点在可达集合内 | 坐标、已移动位、移动权、冲锋距离、刷新位 | 起点、终点、冲锋距离 |
| SEIZE(i) | 有行动权，脚下是非己方建筑 | 建筑点数、归属、恢复位、终局、行动权限 | 伤害、结算后点数、是否转属、是否获胜 |

## 逐分量方程

沿用 MH6501 第四讲课堂题 6、7、9 的顺序，先定状态空间，再从给定初态逐步求输出。以下公式与后面的程序使用相同变量。省略时间下标，撇号代表下一步，方括号代表条件成立取 1，否则取 0。以下各式仅在命令合法时执行，未列分量原值复制。

**购买**。用 $c_t$ 表示价格，$h_t$ 表示满血，$q$ 是目标格。对每位玩家 $j$，余额、下一个编号、新兵的血量和权限分别为

$$
g'_j=g_j-[j=p]c_t,\quad n'=n+1,\quad
(H'_n,m'_n,a'_n)=(h_t,0,0).
$$

新兵放在 $q$，归属 $p$。本步事件为 $(n,c_t,g_p-c_t)$，返回旧编号。

**移动**。令 $F$ 为所有可走且没有敌军的格子，$Q$ 为全部单位占用格，$r_t$ 为步数。以当前位置 $q_i$ 为起点，目标为 $d$，原点为 $o_i$。

$$
R_0=\{q_i\},\quad R_{k+1}=R_k\cup\{b\in F:\exists a\in R_k,\ \|a-b\|_1=1\}.
$$

目标须满足 $d\in R_{r_t}\setminus Q$。位置、移动权、行动权、已移动位和冲锋距离更新为

$$
(q'_i,m'_i,a'_i,f'_i,D'_i)=(d,0,a_i,1,\|d-o_i\|_1).
$$

刷新标记归零。本步事件为 $(q_i,d,D'_i)$。

**占领**。用 $O,C,M$ 表示建筑旧归属、点数、上限，$H$ 是占领者血量，$b$ 是旧加速位。定义转属位 $A$ 和胜利位 $W$。

$$
A=[H\ge C],\quad W=A[\mathrm{type}=h][O\ne\mathrm{None}].
$$

$$
C'=\begin{cases}C-H&H<C\\M&H\ge C\end{cases}
\qquad
O'=\begin{cases}O&H<C\\p&H\ge C\end{cases}
$$

$$
(m',a',b',\mathrm{refreshed}')=(b,b,0,b),\quad D'=(1-b)D,\quad f'=(1-b)f.
$$

恢复位清零。若 $b=1$ 则原点改为当前位置。若 $W=1$ 则胜者为 $p$，游戏结束。本步事件为 $(H,C',A,W)$。

**输出轨迹**。输入按顺序执行，令 $e_k$ 为上面对应事件，拒绝时为空。观测投影为 $\pi(x)=(p,g,B,V,z)$。从 $x_0$ 开始，每步同时计算

$$
x_{k+1}=\delta(x_k,u_k),\qquad y_k=(L(x_k,u_k),e_k,\pi(x_{k+1})).
$$

三个输入产生四个状态和三个输出。第 4 节加速示例的接受位轨迹为 111，普通分支为 110。

## 1　输入函数和输出函数

玩家给出候选命令 u。合法性函数 L(x,u) 返回 0 或 1，合法输入集为所有返回 1 的命令。策略选择留给玩家。拒绝时 δ(x,u)=x，λ(x,u)=(0,空元组,obs(x))。接受时 λ(x,u)=(1,事件,obs(δ(x,u)))。决策前读 obs(x)，决策后读 λ 的第三项。事件是本模型统一的接口。

**状态 x** 为 (p,g,n,B,V,z)。p∈{1,2} 是行动方，g 是两方非负整数余额，n 是下一编号，B 按坐标索引建筑，V 按编号索引单位，z 为 None 或 (胜方,原因)。固定地图 T 按 (列,行) 索引。建筑为 [归属,剩余点数,恢复位]，归属 None 表示中立。单位字段按构造函数排列，origin 是本次移动的计距原点，move 和 act 是两个独立权限。状态只投影这三个动作涉及的字段。其他游戏字段保持原值。

下列 Python 代码块按顺序拼接即可运行，无需引擎。

```python
from copy import deepcopy

# 价格、满血、移动步数
stats = dict(W=(200,15,3), M=(300,10,2), C=(200,10,3), B=(400,20,5),
             A=(250,15,3), K=(350,18,4), R=(350,12,4), S=(350,12,2))
cap = dict(h=50, b=40, t=30)

def initial(T, owners):
    B = {q:[owners.get(q), cap[t], False] for q,t in T.items() if t in cap}
    return dict(p=1, g={1:250,2:250}, n=0, B=B, V={}, z=None)

def unit(p,t,q):
    return dict(p=p, t=t, pos=q, origin=q, hp=stats[t][1], paralysis=0,
                move=False, act=False, moved=False, distance=0,
                haste=False, refreshed=False)

def obs(x):
    return deepcopy((x["p"], x["g"], x["B"], x["V"], x["z"]))
```

## 2　移动的可达集合与合法输入

从起点集合 R₀={当前位置} 出发。每次将 R 中每格的四邻并入 R，排除越界、水域、海洋和敌军所在格。迭代次数等于兵种步数。最后一次性剔除所有有单位的格子，所以可穿过友军但不能停在友军格。道路每格仍耗一步。

```python
def destinations(T,x,v):
    R = {v["pos"]}
    enemy = {a["pos"] for a in x["V"].values() if a["p"] != v["p"]}
    for _ in range(stats[v["t"]][2]):
        R |= {q for a,b in R for q in ((a,b-1),(a,b+1),(a-1,b),(a+1,b))
              if q in T and T[q] not in ("w","o") and q not in enemy}
    return R - {a["pos"] for a in x["V"].values()}

def legal(T,x,u):
    if u[0] not in ("BUY","MOVE","SEIZE"):
        raise NotImplementedError(u[0])
    if x["z"] is not None:
        return False
    V = x["V"]
    if u[0] == "BUY":
        _,p,t,q = u
        return (p == x["p"] and t in stats and T.get(q) == "b"
                and x["B"][q][0] == p and all(a["pos"] != q for a in V.values())
                and sum(a["p"] == p for a in V.values()) < 50
                and x["g"][p] >= stats[t][0])
    v = V.get(u[1])
    if not v or v["p"] != x["p"] or v["hp"] <= 0 or v["paralysis"] > 0:
        return False
    if u[0] == "MOVE":
        return v["move"] and u[2] in destinations(T,x,v)
    q = v["pos"]
    return v["act"] and q in x["B"] and x["B"][q][0] != v["p"]
```

## 3　状态转移 δ 与事件 λ 的联合求值

复制旧状态后只改列出的字段。移动用路径判断可达性，冲锋用原点到终点的曼哈顿距离。占领先保存旧归属，再判断胜负。设 C 为剩余点数，H 为单位血量，M 为建筑上限。若 H<C 则 C′=C−H，否则 C′=M。事件伤害始终为 H。旧加速位同时决定下一步的移动权、行动权和刷新位。

```python
def step(x,u):
    if not legal(T,x,u):
        return x, (0, (), obs(x))
    s = deepcopy(x)
    if u[0] == "BUY":
        _,p,t,q = u
        i = x["n"]
        cost = stats[t][0]
        s["g"][p] -= cost
        s["V"][i] = unit(p,t,q)
        s["n"] = i+1
        event = (i,cost,s["g"][p])
    else:
        v = s["V"][u[1]]
        q = v["pos"]
        if u[0] == "MOVE":
            a,b = v["origin"]
            c,d = u[2]
            D = abs(c-a)+abs(d-b)
            v.update(pos=u[2], moved=True, move=False, distance=D, refreshed=False)
            event = (q,u[2],D)
        else:
            O,C,_ = x["B"][q]
            H,P,B = v["hp"],v["p"],v["haste"]
            take = H >= C
            win = take and T[q] == "h" and O is not None
            newC = cap[T[q]] if take else C-H
            s["B"][q] = [P if take else O, newC, False]
            if win:
                s["z"] = (P,"hq_capture")
            v.update(move=B, act=B, refreshed=B, haste=False)
            if B:
                v.update(moved=False, origin=q, distance=0)
            event = (H,newC,take,win)
    return s, (1,event,obs(s))
```

## 4　可手算的输入、状态和输出轨迹

以下固定一张三格局部测试地图。第二个实验直接构造有行动权的单位，独立于购买实验。新兵在购买当步没有移动权。

```python
T = {(0,0):"b", (1,0):"p", (2,0):"h"}
x = initial(T,{(0,0):1,(2,0):2})
s,y = step(x,("BUY",1,"W",(0,0)))
assert y[:2] == (1,(0,200,50))
assert step(s,("MOVE",0,(1,0)))[1][0] == 0

for haste in (False,True):
    s = deepcopy(x)
    s["V"][0] = unit(1,"W",(1,0))
    s["n"] = 1
    s["V"][0].update(hp=5, move=True, act=True, haste=haste)
    s["B"][(2,0)][1] = 10
    s,y = step(s,("MOVE",0,(2,0)))
    assert y[:2] == (1,((1,0),(2,0),1))
    s,y = step(s,("SEIZE",0))
    assert y[:2] == (1,(5,5,False,False))
    s,y = step(s,("SEIZE",0))
    assert y[:2] == ((1,(5,50,True,True)) if haste else (0,()))
```

| 输入后 | 普通分支（点数，移动权，行动权） | 加速分支（点数，移动权，行动权） |
|---|---|---|
| MOVE | 10, 0, 1 | 10, 0, 1 |
| SEIZE | 5, 0, 0 | 5, 1, 1 |
| SEIZE | 5, 0, 0，拒绝 | 50, 0, 0，玩家 1 胜 |

第一次占领的事件相同，完整观测中的行动权不同。第二次输入把这个差异变成胜负差异。若初始总部中立，则最后一步仍回满 50 点并转属，但 z 保持 None。

引擎依据见[规则与源码索引](docs/game_rules.md)，版本 77e0a549。对应 core/game_state.py 的 create_unit、move_unit、seize、_consume_action，core/unit.py 的 move_to 及 core/legal_actions.py 的 move_paths。上述例子验证局部转移，未证明人工初态从标准开局可达。

