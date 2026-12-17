"""Static overview of verified leaf outcomes and a fork from opening 39."""
import csv
import gzip
from collections import defaultdict
from .figures import sheet, DEST, WHITE, GRAY, RED, BLUE, GREEN, GOLD
from .tree import OUTPUT


def draw():
    cells = defaultdict(set)
    with (OUTPUT/"endings.csv").open() as f:
        for row in csv.DictReader(f):
            cells[row["mode"],int(row["opening"])].add(int(row["winner"]))
    assert len(cells)==1302 and cells["unit",39]=={1,2}
    im,d,t,dot=sheet(2300,1890)
    t(90,78,"VALLEY    /    15 × 15       +       651 OPENINGS",31,GREEN,"lm")
    t(90,174,"从首轮走到终局",72,WHITE,"lm")
    t(2200,180,"1,370 条终局路径     ·     0 条截断",40,WHITE,"rm")
    t(95,278,"每一行固定红方开局，沿横向依次排列蓝方的 93 种首轮回应。每格汇总两条延伸方向及其随机分支。",34,GRAY,"lm")
    for j,label in enumerate(["C2 战士","C2 牧师","C2 弓手","B3 战士","B3 牧师","B3 弓手","空过"]):
        y=372+54*j
        t(95,y,label,30,WHITE,"lm")
        for k in range(93):
            i=j*93+k+1
            both=cells["unit",i]|cells["hq",i]
            x=295+20.5*k
            d.rounded_rectangle((x,y-17,x+15,y+17),radius=4,fill=GOLD if len(both)>1 else RED if 1 in both else BLUE)
            if i==39:
                d.rectangle((x-4,y-24,x+19,y+24),outline=WHITE,width=3)
    for x,color,label in [(305,RED,"仅见红胜"),(710,BLUE,"仅见蓝胜"),(1115,GOLD,"红蓝都能赢"),(1590,WHITE,"白框为下方第 39 条开局")]:
        dot(x,812,11,color)
        t(x+28,812,label,31,GRAY,"lm")
    d.line((90,880,2210,880),"#344760",3)
    t(95,964,"第 39 条开局   /   同一局面，两种胜者",50,WHITE,"lm")
    t(2200,970,"接近单位方向   ·   只画关键动作",30,GRAY,"rm")
    def card(x,y,s,c):
        d.rounded_rectangle((x-452,y-47,x+452,y+47),radius=18,fill="#162c43",outline=c,width=3)
        t(x,y,s,34,c)
    for x,color in [(610,BLUE),(1690,RED)]:
        d.line((1150,1130,1150,1182,x,1182,x,1630),GRAY,3)
    card(1150,1105,"第 4 轮   蓝方游侠在森林 H7 攻击红方战士 G7",WHITE)
    card(610,1270,"30%   游侠闪避反击   ·   战士 9 HP，游侠 12 HP",BLUE)
    card(1690,1270,"70%   反击命中   ·   战士 9 HP，游侠 6 HP",RED)
    card(610,1448,"第 5 轮   战士攻击后   ·   战士 5 HP，游侠 4 HP",GRAY)
    card(1690,1448,"第 5 轮   战士攻击，游侠阵亡",GRAY)
    card(610,1626,"蓝方胜   /   游侠再次攻击，红方全灭",BLUE)
    card(1690,1626,"红方胜   /   蓝方全灭",RED)
    t(1150,1794,"首轮完整枚举，第二轮起限制候选走法。颜色只表示已找到的结果，不能据此推断必胜或胜率。",34,GOLD)
    im.save(DEST/"endings.png")


def whole_tree():
    with gzip.open(OUTPUT/"verified.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    kids=defaultdict(list)
    x={}
    for i,row in enumerate(rows):
        if i:
            kids[int(row["parent"])].append(i)
        if row["winner"]:
            x[i]=330+len(x)*4
    im,d,t,dot=sheet(6090,3360)
    t(110,114,"VALLEY   /   15 × 15      +      651 个首轮开局",46,GREEN,"lm")
    t(110,247,"首轮全展开，沿两种方向搜索到终局",87,WHITE,"lm")
    t(5950,238,"红点  红胜      蓝点  蓝胜      灰线  已走路径",54,GRAY,"rm")
    def y(i):
        depth=int(rows[i]["depth"])
        return 410+min(5,depth)*115+max(0,depth-5)*36
    for depth in [0,5,10,20,30,40,50,60]:
        h=410+min(5,depth)*115+max(0,depth-5)*36
        d.line((265,h,5930,h),"#23354a",2)
        t(220,h,f"{depth} 步",39,GRAY,"rm")
    for i in reversed(range(len(rows))):
        if kids[i]:
            x[i]=(x[kids[i][0]]+x[kids[i][-1]])/2
            for c in kids[i]:
                d.line((x[i],y(i),x[c],y(c)),GREEN if not rows[i]["opening"] else "#536880",3 if y(i)<700 else 2)
        else:
            dot(x[i],y(i),7,RED if rows[i]["winner"]=="1" else BLUE)
    t(3050,3210,"每层增加一个动作，前五步放大间距。终点按真实动作数排列。两种延伸规则可能共享重复前缀。",54,GRAY)
    im.save(DEST/"terminal-tree.png")


if __name__=="__main__":
    draw()
    whole_tree()
