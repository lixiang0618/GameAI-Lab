"""Static figures from every reachable action history, with no policy selection."""
import csv
import gzip
import json
from collections import Counter
from functools import lru_cache
from math import cos, sin, tau
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from .tree import start, choices, OUTPUT

DEST = Path("docs/tree")
BG, WHITE, GRAY = "#0c1929", "#f2f6fc", "#a3b8d1"
RED, BLUE, GREEN, GOLD = "#ff9478", "#65b9ff", "#65e6ba", "#ffce74"
UNITS = dict(W="战士", C="牧师", A="弓手", M="法师", K="骑士", R="游侠", S="术士", B="狂战士")


def opening():
    rows = []
    def walk(state, parent, level, incoming):
        index = len(rows)
        rows.append((index,parent,level,incoming,state.current_player,state.turn_number,
                     state.player_gold[1],state.player_gold[2]))
        if state.turn_number or state.game_over:
            return
        for edge in choices(state):
            if edge.kind == "end_turn":
                label = "END"
            else:
                assert edge.kind == "create_unit"
                x,y = edge.dst
                label = f"{chr(65+x)}{y+1} {edge.unit}"
            walk(edge.apply(state),index,level+1,label)
    walk(start(),-1,0,"ROOT")
    return rows


@lru_cache(None)
def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",size)


def sheet(w,h):
    im = Image.new("RGB",(w,h),BG)
    d = ImageDraw.Draw(im)
    def text(x,y,s,size=32,color=WHITE,anchor="mm"):
        d.text((x,y),s,fill=color,font=font(size),anchor=anchor)
    def dot(x,y,r,color):
        d.ellipse((x-r,y-r,x+r,y+r),fill=color)
    return im,d,text,dot


def draw_opening(rows):
    children = [[] for _ in rows]
    for i,p,*_ in rows[1:]:
        children[p].append(i)
    leaves = [i for i,ch in enumerate(children) if not ch]
    assert len(leaves)==651 and len(rows)==1309
    im,d,t,dot = sheet(4900,1920)
    t(120,110,"01    /    VALLEY    +    15 × 15",39,GREEN,"lm")
    t(120,233,"第一整轮   ·   全部合法行动路径",86,WHITE,"lm")
    t(4780,180,"1,309 个节点     /     651 条路径",61,WHITE,"rm")
    xy = {}
    for j,i in enumerate(leaves):
        xy[i]=(140+j*6.6+(j//93)*55,1600)
    # Use the decision phase for vertical position, so all complete rounds align.
    for i,p,level,act,side,r,*_ in reversed(rows):
        if not children[i]:
            continue
        cx = [xy[j][0] for j in children[i]]
        y = 420 if i==0 else 670 if side==1 else 890 if len(children[i])==17 else 1190 if len(children[i])>1 else 1410
        xy[i] = ((min(cx)+max(cx))/2,y)
    for i,p,level,act,side,r,*_ in rows[1:]:
        x,y = xy[i]
        px,py = xy[p]
        color = RED if rows[p][4]==1 else BLUE
        if p==0 and act=="END":
            d.line((px,py,x,670,x,y),color,4)
        else:
            d.line((px,py,x,y),color,4 if py<890 else 2)
    for i,p,level,act,side,r,*_ in rows:
        x,y = xy[i]
        dot(x,y,17 if y<=890 else 6 if y==1190 else 2.6,GREEN if r else RED if side==1 else BLUE)
        if i in children[0]:
            label = "直接结束回合" if act=="END" else act.split()[0]+"  "+UNITS[act.split()[1]]
            d.rounded_rectangle((x-196,693,x+196,782),radius=18,fill="#392c35")
            t(x,735,label,43,RED)
        if y==890:
            t(x,1673,"93 种回应",42,GREEN)
    t(2450,352,"红方  ·  250 金币",44,RED)
    t(120,1814,"红色  红方行动       蓝色  蓝方行动       绿色  第二轮入口",42,WHITE,"lm")
    t(4780,1814,"按行动阶段对齐   /   横向位置仅用于排列分支",40,GRAY,"rm")
    im.save(DEST/"opening.png")


def detail(rows):
    # Full subtree following the first red purchase and forced handover.
    root = next(i for i,p,*_ in rows if p==1)
    options = [r for r in rows if r[1]==root]
    im,d,t,dot = sheet(2250,1620)
    t(80,75,"02    /    VALLEY    +    15 × 15",26,GREEN,"lm")
    t(80,150,"放大一支   ·   红方在 C2 招募战士后交棒",53,WHITE,"lm")
    t(80,230,"蓝方有 600 金币。先选一座兵营和兵种，再看另一座兵营还买得起什么。",32,GRAY,"lm")
    for x,s in [(92,"蓝方起点"),(635,"第一步"),(1520,"下一步可选项")]:
        t(x,320,s,29,GRAY,"lm")
    total = 0
    for j,(i,p,level,label,side,r,red,gold) in enumerate(options):
        y = 402+j*65
        d.line((210,922,420,y,615,y),BLUE,2)
        dot(615,y,7,BLUE)
        if label=="END":
            t(644,y,"直接交棒",32,GREEN,"lm")
            total += 1
            continue
        pos,u = label.split()
        t(644,y,f"{pos}   {UNITS[u]}   ·   余 {gold}",30,WHITE,"lm")
        opts = [row[3] for row in rows if row[1]==i]
        total += len(opts)
        d.line((969,y,1030+132*(len(opts)-1),y),"#355e85",2)
        for k,opt in enumerate(opts):
            x = 1030+132*k
            d.rounded_rectangle((x-57,y-24,x+57,y+24),radius=9,fill="#18344a" if opt!="END" else "#15403e")
            t(x,y-1,"交棒" if opt=="END" else UNITS[opt.split()[1]],25,GREEN if opt=="END" else BLUE)
    assert total==93
    d.rounded_rectangle((65,871,301,973),radius=16,fill="#193652")
    t(183,921,"17 个选择",33,BLUE)
    t(80,1550,"第二次购买后只剩交棒，图中省略这条唯一后继。共 93 种走法，购买顺序不同分别计数。",30,GOLD,"lm")
    im.save(DEST/"detail.png")


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    rows=opening()
    with (DEST/"opening.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["id","parent","depth","action","next_player","completed_rounds","red_gold","blue_gold"])
        w.writerows(rows)
    draw_opening(rows)
    detail(rows)


def radial():
    """Each node owns a sector sized by descendant count at depth six."""
    with gzip.open(OUTPUT/"tree-6.jsonl.gz","rt") as file:
        nodes = [json.loads(line) for line in file]
    counts = Counter(n[2] for n in nodes)
    assert [counts[i] for i in range(7)]==[1,7,23,211,1175,9663,98075]
    sizes = [0]*len(nodes)
    for i,p,level,*rest in reversed(nodes):
        if level==6:
            sizes[i]=1
        if p is not None:
            sizes[p]+=sizes[i]
    im,d,t,dot=sheet(3600,3010)
    root=(1500,1500)
    radii=[0,290,512,765,1010,1220,1415]
    colors=[GREEN,"#ff9279","#ffce83","#9eebbf","#56d8ce","#56afd9","#436a9c"]
    points=[root]
    angles=[0]
    offset=0
    for i,p,level,edge,*_ in nodes[1:]:
        angle=tau*(offset+sizes[i]/2)/sizes[0]-tau/4
        if level==6:
            offset+=1
        x,y=(root[0]+radii[level]*cos(angle),root[1]+radii[level]*sin(angle))
        points.append((x,y))
        angles.append(angle)
    for i,p,level,*_ in reversed(nodes[1:]):
        if level in (2,3,4):
            curve = []
            for step in range(41):
                u = step/40
                theta = angles[p]+(angles[i]-angles[p])*u*u*(3-2*u)
                radius = radii[level-1]+u*(radii[level]-radii[level-1])
                curve.append((root[0]+radius*cos(theta),root[1]+radius*sin(theta)))
            d.line(curve,colors[level],max(1,7-level*2))
        else:
            d.line((*points[p],*points[i]),colors[level],max(1,7-level*2))
    for i,p,level,*_ in reversed(nodes):
        dot(*points[i],[23,17,11,5,2,1,0.5][level],colors[level])
    t(2950,580,"03    /    VALLEY",34,GREEN,"lm")
    t(2950,690,"开局六层",83,WHITE,"lm")
    t(2950,835,"109,155",102,WHITE,"lm")
    t(2950,940,"个历史节点",42,GRAY,"lm")
    for k in range(7):
        y=1190+121*k
        dot(2970,y,11,colors[k])
        t(3020,y,"根节点" if k==0 else f"第 {k} 步",39,GRAY,"lm")
        t(3500,y,f"{counts[k]:,}",48,WHITE,"rm")
    for k,line in enumerate(["由中心向外读。","每一圈增加一个动作，","交棒也算一步。","","最外圈仍可继续展开。","扇区宽度取决于后继","数量，不代表胜率。"]):
        t(2950,2130+68*k,line,38,GRAY,"lm")
    im.save(DEST/"six-levels.png")


if __name__=="__main__" and (OUTPUT/"tree-6.jsonl.gz").exists():
    radial()
