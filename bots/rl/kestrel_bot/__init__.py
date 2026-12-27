"""Kestrel: current-player canonical board and a categorical policy over legal edges."""
import math
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from arena import np
from bots.search.monte_carlo_bot import actions, play

KINDS = "create_unit move attack paralyze heal cure haste defence_buff attack_buff seize end_turn".split()
TYPES = "WMC AKRSB".replace(" ","")
TERRAIN = "pmfwhrbto"
SIZE = 15
CHANNELS = 42


def encode(game):
    p = game.current_player
    def pos(x,y):
        i = y*SIZE+x
        return i if p==1 else 224-i

    board = np.zeros((CHANNELS,225),dtype=np.float32)
    income = [0,0,0]
    for y in range(SIZE):
        for x in range(SIZE):
            tile = game.grid.get_tile(x,y)
            i = pos(x,y)
            board[TERRAIN.index(tile.type),i] = 1
            board[40:,i] = (i%15/14,i//15/14)
            if tile.type in "hbt":
                board[9:12,i] = (1 if tile.player==p else -1 if tile.player else 0,
                                 tile.health/tile.max_health,tile.regenerating)
                if tile.player:
                    income[tile.player] += dict(h=150,b=100,t=50)[tile.type]
    for u in game.units:
        i = pos(u.x,u.y)
        board[12+TYPES.index(u.type),i] = 1
        board[20:40,i] = (
            1 if u.player==p else -1,u.health/20,u.health/u.max_health,u.can_move,u.can_attack,
            u.has_moved,u.distance_moved/5,u.paralyzed_turns/4,u.paralyze_cooldown/4,
            u.haste_cooldown/4,u.is_hasted,u.haste_refreshed,u.attack_buff_cooldown/4,
            u.defence_buff_cooldown/4,u.attack_buff_turns/4,u.defence_buff_turns/4,
            pos(u.original_x,u.original_y)%15/14,pos(u.original_x,u.original_y)//15/14,
            u.movement_range/5,u.ambushed)
    global_state = [math.log1p(game.player_gold[j])/10 for j in (p,3-p)]
    global_state += [income[p]/500,income[3-p]/500,math.log1p(game.turn_number)/6,float(p==1)]
    options = actions(game)
    indices = [[KINDS.index(e.kind),TYPES.index(e.unit) if e.unit else 8,
                pos(*e.src) if e.src else 225,pos(*e.dst) if e.dst else 225] for e in options]
    return (torch.from_numpy(board.reshape(CHANNELS,15,15)),torch.tensor(global_state),
            torch.tensor(indices,dtype=torch.long)), options


class KestrelBot(nn.Module):
    def __init__(self, count_power=0.0):
        super().__init__()
        self.count_power = count_power
        self.cnn = nn.Sequential(nn.Conv2d(CHANNELS,24,3,padding=1),nn.ReLU(),
                                 nn.Conv2d(24,24,3,padding=1),nn.ReLU())
        self.kind = nn.Embedding(len(KINDS),12)
        self.unit = nn.Embedding(9,6)
        self.context = nn.Sequential(nn.Linear(54,48),nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(114,48),nn.Tanh(),nn.Linear(48,1))
        self.critic = nn.Linear(48,1)

    def enable_hq(self):
        if hasattr(self, "hq"):
            raise ValueError("HQ projection already enabled")
        with torch.random.fork_rng(devices=[]):
            self.hq = nn.Linear(24,48,bias=False,device="cpu").to(self.kind.weight)
        nn.init.zeros_(self.hq.weight)

    def forward(self,states):
        maps,info,edges = zip(*states)
        device = self.kind.weight.device
        boards = torch.stack(maps).to(device)
        x = self.cnn(boards).flatten(2).transpose(1,2)
        ctx = self.context(torch.cat([x.mean(1),x.amax(1),torch.stack(info).to(device)],1))
        if hasattr(self,"hq"):
            mask = boards[:,TERRAIN.index("h")] * (boards[:,9]>0)
            local = (x * mask.reshape(len(x),225,1)).sum(1)
            ctx = ctx + self.hq(local)
        x = torch.cat([x,x.new_zeros(len(x),1,24)],1)
        padded = pad_sequence(edges,batch_first=True,padding_value=-1).to(device)
        mask = padded[:,:,0]<0
        kind,unit,src,dst = padded.clamp_min(0).unbind(2)
        batch = torch.arange(len(x),device=device)[:,None]
        feat = torch.cat([self.kind(kind),self.unit(unit),x[batch,src],x[batch,dst],
                          ctx[:,None,:].expand(-1,kind.shape[1],-1)],2)
        logits = self.actor(feat).squeeze(-1).masked_fill(mask,-torch.inf)
        if self.count_power:
            # Equal logits should not favor kinds merely because they have many destinations.
            counts = logits.new_zeros(len(x),len(KINDS))
            counts.scatter_add_(1,kind,(~mask).to(logits.dtype))
            logits = logits - self.count_power * counts.gather(1,kind).clamp_min(1).log()
        return Categorical(logits=logits),self.critic(ctx).squeeze(-1)

    @torch.no_grad()
    def act(self,g,greedy=False,*,transform=None):
        state,edges = encode(g)
        if transform is not None:
            state = transform(state)
        dist,value = self([state])
        a = dist.logits.argmax(1) if greedy else dist.sample()
        play(g,edges[a.item()])
        return state,a.item(),dist.log_prob(a).item(),value.item()

    def turn(self,g,greedy=False):
        player=g.current_player
        while not g.game_over and player==g.current_player:
            self.act(g,greedy)
