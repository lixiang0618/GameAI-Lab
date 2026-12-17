"""Interactive tree with lazy children. Only the current path needs game states."""
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk
from demo import Viewer, VALLEY, LABEL, NAMES, BG, MINT, PANEL, COL
from .tree import start, choices, Edge
from .example import recorded_path


def describe(edge: Edge) -> str:
    def cell(pos):
        return f"{chr(65+pos[0])}{pos[1]+1}" if pos else ""
    text = f"{LABEL[edge.kind]} {NAMES.get(edge.unit,'')} {cell(edge.src)}"
    if edge.dst:
        text += " → " + cell(edge.dst)
    if edge.evade is not None:
        text += (" 闪避" if edge.evade else " 反击命中") + f" {edge.probability:.0%}"
    return text.strip()


class Explorer(Viewer):
    guide = "点击右侧分支推演 · 返回可改走其他分支 · ★ 为原版对局"
    mode_label = "自由推演"

    def __init__(self, root):
        self.root = root
        root.title("AtlasBot   /   15×15 决策树")
        root.configure(bg=BG)
        root.minsize(990,600)
        root.state("zoomed")
        root.bind("<F11>", lambda e: root.attributes("-fullscreen",not root.attributes("-fullscreen")))
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen",False))
        self.timer = self.selected = None
        self.paused = True
        self.match = SimpleNamespace(terrain=VALLEY,names=["","红方","蓝方"],bots={1:True,2:True},frames=[])
        self.example = recorded_path()
        self.stack = [start()]
        self.path = []
        self.visited = set()
        bar = tk.Frame(root,bg=PANEL)
        bar.pack(fill="x",ipady=10)
        tk.Label(bar,text="ATLAS   /   搜索空间",bg=PANEL,fg=MINT,font=("Microsoft YaHei",13,"bold")).pack(side="left",padx=18)
        for title,fn in [("回到开局",lambda:self.jump(0)),("← 返回",self.back),
                         ("实战中盘",lambda:self.jump(len(self.example)//2)),
                         ("终局前一步",lambda:self.jump(len(self.example)-1)),
                         ("★ 原谱下一步",self.next_move)]:
            ttk.Button(bar,text=title,command=fn).pack(side="left",padx=5)
        self.info = tk.Label(bar,bg=PANEL,fg="white")
        self.info.pack(side="right",padx=16)
        side = tk.Frame(root,bg=PANEL,width=345)
        side.pack(side="right",fill="y",padx=8,pady=10)
        side.pack_propagate(False)
        self.heading = tk.Label(side,bg=PANEL,font=("Microsoft YaHei",13,"bold"))
        self.heading.pack(pady=12)
        self.last = tk.Label(side,bg=PANEL,fg="white",justify="left",anchor="w")
        self.last.pack(fill="x",padx=12,pady=6)
        self.counts = tk.Label(side,bg=PANEL,fg=MINT)
        self.counts.pack(pady=8)
        scroll = ttk.Scrollbar(side)
        scroll.pack(side="right",fill="y")
        self.listbox = tk.Listbox(side,fg="white",bg=BG,highlightthickness=0,bd=0,
                                  font=("Microsoft YaHei",11),activestyle="none",
                                  selectbackground="#355b61",yscrollcommand=scroll.set)
        self.listbox.pack(fill="both",expand=True)
        scroll.config(command=self.listbox.yview)
        self.listbox.bind("<ButtonRelease-1>",self.follow)
        self.listbox.bind("<Return>",self.follow)
        self.canvas = tk.Canvas(root,bg=BG,highlightthickness=0)
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda e:self.draw())
        self.refresh()

    def jump(self, depth):
        self.path = []
        self.stack = [start()]
        for edge in self.example[:depth]:
            self.stack.append(edge.apply(self.stack[-1]))
            self.path.append(edge)
        self.refresh()

    def back(self):
        if self.path:
            self.path.pop()
            self.stack.pop()
            self.refresh()

    def next_move(self):
        if self.reference:
            self.go(self.reference)

    def go(self, edge):
        self.visited.add((tuple(self.path),edge))
        self.stack.append(edge.apply(self.stack[-1]))
        self.path.append(edge)
        self.refresh()

    def follow(self,event):
        selected = self.listbox.curselection()
        if selected and self.branches:
            self.go(self.branches[selected[0]])

    def refresh(self):
        g = self.stack[-1]
        self.match.game = g
        d = len(self.path)
        self.state = g.to_dict()
        self.state["action_history"] = [s.action_history[-1] for s in self.stack[max(1,d-5):]]
        on_path = self.path == self.example[:d]
        self.reference = self.example[d] if on_path and d<len(self.example) else None
        self.info.config(text=f"深度 {d}   ·   "+("Advanced vs Master" if on_path else "自主分支"))
        self.heading.config(text="终局 · "+str(g.end_reason) if g.game_over else
                            ("红方" if g.current_player==1 else "蓝方")+"   /   选择下一条边",
                            fg=COL[g.winner or g.current_player])
        self.last.config(text="上一步    "+(describe(self.path[-1]) if d else "初始局面"))
        self.branches = choices(g)
        self.branches.sort(key=lambda e:e!=self.reference)
        n = sum(e.evade is not False for e in self.branches)
        self.counts.config(text=f"{n} 个合法动作   ·   {len(self.branches)} 个结果分支")
        self.listbox.delete(0,"end")
        parent = tuple(self.path)
        for i,e in enumerate(self.branches):
            tag = "★" if e==self.reference else "✓" if (parent,e) in self.visited else "├"
            self.listbox.insert("end",f"  {tag}   {describe(e)}")
            if tag!="├":
                self.listbox.itemconfig(i,fg=MINT)
        self.listbox.yview_moveto(0)
        self.draw()


if __name__ == "__main__":
    window = tk.Tk()
    Explorer(window)
    window.mainloop()
