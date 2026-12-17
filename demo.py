"""Local two-seat viewer for the original Reinforce Tactics bots."""
import random
import tkinter as tk
from tkinter import ttk
from collections import deque
from decision_space.valley import VALLEY
from arena import GameState, np, MAP, new_game, SimpleBot, RandomBot
from reinforcetactics.game.bot import MediumBot, AdvancedBot, MasterBot

BOTS = {b.__name__: b for b in (SimpleBot, RandomBot, MediumBot, AdvancedBot, MasterBot)}
NAMES = dict(W="战士", C="牧师", A="弓手", B="狂战士", R="游侠", K="骑士", M="法师", S="术士")
LABEL = dict(move="移动", attack="攻击", seize="占领", heal="治疗", cure="净化", haste="加速",
             paralyze="麻痹", defence_buff="防御强化", attack_buff="攻击强化",
             create_unit="招募", end_turn="结束回合")
COL = ["#edf4e8", "#ff8174", "#76c4ff"]
SIDE = ["", "红方", "蓝方"]
BG, PANEL, MINT = "#111d27", "#203341", "#a4edce"


LARGE = [row.split() for row in (
    "p p p p p p p p p",
    "h_1 b_1 p f p p p p p",
    "b_1 p p p p f p p p",
    "p f p p t p p f p",
    "p p p f p p p p b_2",
    "p p p p p f p b_2 h_2",
    "p p p p p p p p p",
)]


class Match:
    def __init__(self, red: str, blue: str, seed: int, large=False, valley=False):
        self.terrain = VALLEY if valley else LARGE if large else MAP
        self.game = (GameState(np.array(self.terrain, dtype=object), num_players=2,
                               seed=seed, max_turns=120 if valley else 40) if large or valley else new_game(seed))
        self.names = ["", red, blue]
        self.bots = {}
        for i, name in enumerate(self.names[1:], 1):
            if name in ("MonteCarloBot", "MC-Offline"):
                from bots.search.monte_carlo_bot import MonteCarloBot
                from bots.search.monte_carlo_bot.policy_search import shortlist
                self.game.max_turns = None
                plans = shortlist() if name == "MonteCarloBot" else shortlist()[:1]
                self.bots[i] = MonteCarloBot(self.game, i, samples=2, seed=seed+101, portfolio=plans)
            elif name in BOTS:
                offset = 2 if name == "RandomBot" else 1
                self.bots[i] = BOTS[name](self.game, i, rng=random.Random(seed + offset))
        self.frames = deque()
        # Bots play whole turns. Capture post-action frames without changing their choices.
        for kind in LABEL:
            self.observe("move_unit" if kind == "move" else kind)

    def observe(self, kind: str):
        game = self.game
        original = getattr(game, kind)

        def call(*args, **kwargs):
            n = len(game.action_history)
            result = original(*args, **kwargs)
            if len(game.action_history) > n:
                frame = game.to_dict()
                frame["action_history"] = frame["action_history"][-6:]
                self.frames.append(frame)
            return result
        call._viewer_hook = True
        setattr(game, kind, call)

    def advance(self):
        g = self.game
        if not self.frames and not g.game_over and g.current_player in self.bots:
            self.bots[g.current_player].take_turn()
        return self.frames.popleft() if self.frames else g.to_dict()

    def actions(self):
        for k, options in self.game.get_legal_actions().items():
            if k == "end_turn":
                continue
            for a in options:
                if k == "create_unit":
                    u = a["unit_type"]
                    yield k, a, (a["x"], a["y"]), None, f"招募 {NAMES[u]}   {self.game.unit_data[u]['cost']} 金"
                else:
                    actor = next(v for key,v in a.items() if key != "target" and hasattr(v, "unit_id"))
                    src = actor.x, actor.y
                    dst = ((a["to_x"], a["to_y"]) if k == "move" else
                           (a["target"].x, a["target"].y) if "target" in a else src)
                    yield k, a, src, dst, f"{LABEL[k]}   {chr(65+dst[0])}{dst[1]+1}"


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title("GameAI Lab   /   对战演示")
        root.configure(bg=BG)
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=16, pady=12)
        self.selectors = []
        for i, default in enumerate(("SimpleBot", "RandomBot"), 1):
            tk.Label(bar, text=SIDE[i], fg=COL[i], bg=BG).pack(side="left", padx=5)
            pick = ttk.Combobox(bar, values=["人类", *BOTS, "MonteCarloBot", "MC-Offline"], width=15, state="readonly")
            pick.set(default)
            pick.pack(side="left")
            self.selectors.append(pick)
        tk.Label(bar, text="  种子 ", bg=BG, fg="white").pack(side="left")
        self.seed = ttk.Combobox(bar, values=[7,19,31,201,202,203,204,205], width=4, state="readonly")
        self.seed.current(0)
        self.seed.pack(side="left")
        def button(title, fn):
            b = ttk.Button(bar, text=title, command=fn, width=9)
            b.pack(side="left", padx=4)
            return b
        button("新对局", self.reset)
        self.toggle = button("暂停", self.pause)
        button("单步", self.step)
        self.speed = ttk.Combobox(bar, values=["0.5×","1×","2×","4×"], width=5, state="readonly")
        self.speed.current(1)
        self.speed.pack(side="left")
        self.canvas = tk.Canvas(root, width=900, height=540, bg=BG, highlightthickness=0)
        self.board = ttk.Combobox(bar, values=["15×15", "9×7", "7×5"], width=7, state="readonly")
        self.board.current(0)
        self.board.pack(side="left", padx=4)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        root.minsize(940, 560)
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
        root.state("zoomed")
        self.canvas.bind("<Button-1>", self.click)
        self.menu = tk.Menu(root, tearoff=False, font=("Microsoft YaHei",11))
        self.timer = None
        self.reset()

    def reset(self):
        self.match = Match(*(s.get() for s in self.selectors), int(self.seed.get()), self.board.current()==1, self.board.current()==0)
        self.selected = None
        self.paused = False
        self.toggle.configure(text="暂停")
        self.state = self.match.game.to_dict()
        self.draw()

    def pause(self):
        self.paused = not self.paused
        self.toggle.configure(text="继续" if self.paused else "暂停")
        self.draw()

    def step(self):
        self.paused = True
        self.toggle.configure(text="继续")
        self.tick()

    def tick(self):
        self.state = self.match.advance()
        self.selected = None
        self.draw()

    def execute(self, k, a):
        result = self.match.game.apply_action(k, a)
        if result.accepted:
            self.tick()

    def click(self, event):
        if not self.human:
            return
        x = (event.x-self.left)/self.scale
        y = (event.y-self.top)/self.scale
        if x >= 625+self.extra:
            x = 625+self.extra + (x-625-self.extra)/self.panel
            y /= self.panel
        if 625+self.extra <= x <= 877+self.extra and 435 <= y <= 478:
            self.execute("end_turn", {})
            return
        pos = int((x-36)//80), int((y-78)//80)
        choices = [a for a in self.options if a[2] == self.selected and a[3] == pos]
        if not choices:
            self.selected = pos
            choices = [a for a in self.options if a[2] == pos and a[3] is None]
            self.draw()
        if len(choices) == 1 and choices[0][3] is not None:
            self.execute(*choices[0][:2])
        elif choices:
            self.menu.delete(0, "end")
            for k, a, _, _, title in choices:
                self.menu.add_command(label=title, command=lambda k=k,a=a:self.execute(k,a))
            self.menu.tk_popup(event.x_root, event.y_root)

    def draw(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        c, s = self.canvas, self.state
        c.delete("all")
        terrain = self.match.terrain
        self.extra = extra = 80*(len(terrain[0])-7)
        bottom = 80*(len(terrain)-5)
        self.panel = panel = 1.85 if terrain is VALLEY else 1
        width, height = 900+extra+275*(panel-1), 540+bottom
        self.scale = min(max(1,c.winfo_width())/width,max(1,c.winfo_height())/height)
        self.left = (c.winfo_width()-width*self.scale)/2
        self.top = (c.winfo_height()-height*self.scale)/2
        def text(x,y,value,color="white",size=11,anchor="center"):
            if terrain is VALLEY:
                if x >= 625+extra:
                    x,y = 625+extra+(x-625-extra)*panel, y*panel
                    size *= panel
                elif y < 50 or y > 78+80*len(terrain):
                    size *= 1.55
            c.create_text(x,y,text=value,fill=color,font=("Microsoft YaHei",max(1,round(size*self.scale)),"bold"),anchor=anchor)
        def box(x,y,w,h,color):
            if x >= 625+extra:
                x,y,w,h = 625+extra+(x-625-extra)*panel,y*panel,w*panel,h*panel
            c.create_rectangle(x,y,x+w,y+h,fill=color,outline="")
        p = s["current_player"]
        self.human = not s["game_over"] and not self.match.frames and p not in self.match.bots
        self.options = list(self.match.actions()) if self.human else []
        status = SIDE[p] + "行动"
        if s["game_over"]:
            status = SIDE[s["winner"]] + "获胜" if s["winner"] else "达到上限 · 平局"
        text(36,25,"GAME AI   /   LAB",MINT,15,"w")
        limit = self.match.game.max_turns
        clock = f"第 {min(limit,s['turn_number']+1):02} / {limit} 轮" if limit else f"第 {s['turn_number']+1} 轮 · ∞"
        text(314+extra/2,25,clock,"#b8cbd4")
        text(594+extra,25,status,COL[s["winner"] or p],16,"e")
        for i in range(len(terrain[0])):
            text(76+i*80,61,chr(65+i),"#94aab7",10)
        for y,row in enumerate(terrain):
            text(17,118+80*y,y+1,"#94aab7",10)
            for x,t in enumerate(row):
                X,Y = 36+80*x,78+80*y
                box(X,Y,78,78,("#446e60" if (x+y)%2 else "#4b7867") if t!="f" else "#28584e")
                if t in ("w","o"):
                    box(X,Y,78,78,"#2f8fad" if t=="w" else "#21567d")
                    for dy in (24,48):
                        c.create_line(X+10,Y+dy,X+23,Y+dy-6,X+37,Y+dy,X+51,Y+dy-6,X+66,Y+dy,
                                      fill="#9dd5df",width=2,smooth=True)
                elif t=="r":
                    box(X,Y,78,78,"#b99968")
                    box(X+17,Y+17,44,44,"#e2c694")
                    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                        if 0<=x+dx<len(row) and 0<=y+dy<len(terrain) and terrain[y+dy][x+dx][0] in "rhbt":
                            box(X+17+dx*20,Y+17+dy*20,44,44,"#e2c694")
                elif t=="m":
                    box(X,Y,78,78,"#647579")
                    c.create_polygon(X+4,Y+66,X+40,Y+9,X+74,Y+66,fill="#344650")
                    c.create_polygon(X+25,Y+33,X+40,Y+9,X+55,Y+33,X+39,Y+26,fill="#e5eeee")
                elif t=="f":
                    for dx,dy in [(23,42),(52,39),(39,61)]:
                        c.create_polygon(X+dx-14,Y+dy,X+dx,Y+dy-31,X+dx+14,Y+dy,fill="#76ab83")
                if any(a[2]==(x,y) for a in self.options):
                    box(X+3,Y+3,9,9,MINT)
                if self.selected==(x,y) or any(a[2]==self.selected and a[3]==(x,y) for a in self.options):
                    c.create_rectangle(X+2,Y+2,X+76,Y+76,outline="#ffe195",width=3)
        for t in s["tiles"]:
            x,y=75+t["x"]*80,117+t["y"]*80
            color=COL[t["player"] or 0]
            box(x-35,y-34,70,68,"#29404a")
            text(x,y-25,"总部" if t["type"]=="h" else "塔楼" if t["type"]=="t" else "兵营",color,9)
            text(x,y+7,"♜",color,21)
        for u in s["units"]:
            x,y=75+80*u["x"],121+80*u["y"]
            color=COL[u["player"]]
            c.create_oval(x-24,y-23,x+24,y+24,fill=color,outline=BG,width=2)
            text(x,y-5,NAMES[u["type"]],BG,10)
            text(x,y+10,u["health"],BG,9)
            box(x-24,y+26,48,4,BG)
            box(x-24,y+26,48*u["health"]/self.match.game.unit_data[u["type"]]["health"],4,color)
        for i in (1,2):
            y=18+91*(i-1)
            box(625+extra,y,252,80,PANEL)
            box(625+extra,y,4,80,COL[i])
            text(642+extra,y+22,SIDE[i]+"   "+self.match.names[i],COL[i],12,"w")
            units=[u for u in s["units"] if u["player"]==i]
            text(642+extra,y+54,f"{s['player_gold'][i]} 金币     {len(units)} 单位     {sum(u['health'] for u in units)} HP","white",10,"w")
        text(625+extra,222,"最近行动",MINT,11,"w")
        for j,a in enumerate(reversed(s["action_history"][-6:])):
            k=a["type"]
            desc=LABEL.get(k,k)
            if k=="attack":
                desc+=f"  {NAMES[a['target_type']]}  −{a['damage']} HP"
            elif k=="move":
                desc+=f"  {NAMES[a['unit_type']]} → {chr(65+a['to_x'])}{a['to_y']+1}"
            elif k=="create_unit":
                desc+="  "+NAMES[a["unit_type"]]
            text(625+extra,252+j*29,SIDE[a["player"]]+"   "+desc,COL[a["player"]],10,"w")
        box(625+extra,435,252,43,MINT if self.human else PANEL)
        text(751+extra,456,"结束回合" if self.human else status if s["game_over"] else getattr(self,"mode_label","已暂停") if self.paused else "AI 对战中",BG if self.human else MINT)
        hint = ("点击兵营招募 · 选中带绿点的单位，再点金框目标 · 再点自身可占领" if self.human else
                "选择双方控制方式，点击「新对局」生效。人类对战共用鼠标。")
        text(36,508+bottom,getattr(self,"guide",hint),"#c2d7de",10,"w")
        if terrain is VALLEY:
            for i,(name,color) in enumerate([("草地","#4b7867"),("森林","#28584e"),("山地","#647579"),("道路","#e2c694"),("水域","#2f8fad"),("海洋","#21567d")]):
                x,y=632+extra+(i%2)*120,510+36*(i//2)
                box(x,y,18,18,color)
                text(x+26,y+9,name,"white",10,"w")
            text(632+extra,630,"水域和海洋不可通行",MINT,10,"w")
            text(632+extra,656,"其余地形默认每格消耗 1 点","#c2d7de",10,"w")
        text(875+extra,508+bottom if terrain is not VALLEY else 698,"F11 全屏  /  Esc 退出","#94aab7",10,"e")
        c.scale("all",0,0,self.scale,self.scale)
        c.move("all",self.left,self.top)
        if not self.paused and not self.human and not s["game_over"]:
            self.timer=self.root.after([1600,800,400,200][self.speed.current()], self.tick)


if __name__ == "__main__":
    window = tk.Tk()
    Viewer(window)
    window.mainloop()

