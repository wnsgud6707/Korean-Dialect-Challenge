"""Conformer adaptation: absolute positions and frame LayerNorm, not paper reproduction.

Macaron half-step FFNs, MHSA, GLU/depthwise convolution and final LayerNorm.
Padding is cleared before/after convolution so batch padding cannot leak into speech.
Reference: https://arxiv.org/abs/2005.08100
"""
import math
import torch
from torch import nn
from xlsr_baselines import SpeechDecoder

class Block(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        def ff():
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d,4*d), nn.SiLU(),nn.Dropout(.1),nn.Linear(4*d,d),nn.Dropout(.1))
        self.ff1=ff();self.ff2=ff()
        self.norm=nn.LayerNorm(d);self.attn=nn.MultiheadAttention(d,4,dropout=.1,batch_first=True)
        self.conv_norm=nn.LayerNorm(d);self.point_in=nn.Linear(d,2*d)
        self.depth=nn.Conv1d(d,d,15,padding=7,groups=d)
        self.frame_norm=nn.LayerNorm(d);self.point_out=nn.Linear(d,d)
        self.drop=nn.Dropout(.1);self.final=nn.LayerNorm(d)
    def forward(self,x,mask):
        clear=lambda t:t.masked_fill(mask.unsqueeze(-1),0)
        x=clear(x+.5*self.ff1(x));q=self.norm(x)
        x=clear(x+self.drop(self.attn(q,q,q,key_padding_mask=mask,need_weights=False)[0]))
        c=clear(nn.functional.glu(self.point_in(self.conv_norm(x)),dim=-1))
        c=self.depth(c.transpose(1,2)).transpose(1,2)
        c=self.point_out(nn.functional.silu(self.frame_norm(c)))
        x=clear(x+self.drop(c));x=clear(x+.5*self.ff2(x))
        return clear(self.final(x))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.ModuleList([Block(),Block()])
    def forward(self,x,mask):
        for layer in self.layers:x=layer(x,mask)
        return x

class ConformerCTC(nn.Module):
    def __init__(self,n):
        super().__init__();self.proj=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192))
        self.encoder=Encoder();self.out=nn.Linear(192,n)
        pos=torch.arange(4096)[:,None];freq=torch.exp(torch.arange(0,192,2)*(-math.log(10000)/192))
        pe=torch.zeros(4096,192);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
        self.register_buffer('position',pe)
    def forward(self,x,lengths):
        mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
        return self.out(self.encoder(self.proj(x)+self.position[:x.shape[1]],mask))

class ConformerDecoder(SpeechDecoder):
    def __init__(self,n):
        super().__init__(n);self.text.encoder=Encoder()
    def memory(self,x,lengths):
        mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
        x=self.project(x)+self.text.position[:x.shape[1]]
        return self.text.encoder(x,mask),mask

def build(kind,n):
    return (ConformerCTC if kind=='ctc' else ConformerDecoder)(n)
