"""D34 self-written HQ specification and fixed MIT DECAF adapter.

No author training/config entrypoints are imported. HQ author reference remains
server-only; engineering compares same weights. Payload use is 2203-only.
"""
import importlib
import math
from pathlib import Path
import sys
import types

import torch
from torch import nn
from torch.nn import functional as F

SOURCES=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_interfaces_20261202')
HQ_PIN='cad9ddc55953a6e5d33609fa63136e65e9f9b853'
PARAMS=dict(in_channel=64,d_model=128,d_inner=1024,n_head=2,n_layers=8,
            fft_conv1d_kernel=[9,1],fft_conv1d_padding=[4,0])


class Attention(nn.Module):
    def __init__(self):
        super().__init__();self.dropout=nn.Dropout(.1);self.softmax=nn.Softmax(dim=2)

    def forward(self,q,k,v):
        weights=self.dropout(self.softmax(torch.bmm(q,k.transpose(1,2))/math.sqrt(64)))
        return torch.bmm(weights,v)


class MultiHead(nn.Module):
    def __init__(self,dropout):
        super().__init__()
        self.w_qs=nn.Linear(128,128);self.w_ks=nn.Linear(128,128);self.w_vs=nn.Linear(128,128)
        for layer in [self.w_qs,self.w_ks,self.w_vs]:nn.init.normal_(layer.weight,0,math.sqrt(2/(128+64)))
        self.attention=Attention();self.layer_norm=nn.LayerNorm(128)
        self.fc=nn.Linear(128,128);nn.init.xavier_normal_(self.fc.weight);self.dropout=nn.Dropout(dropout)

    def forward(self,x):
        b,t,_=x.shape
        # Three separate normalization calls preserve the official calculation.
        streams=[]
        for layer in [self.w_qs,self.w_ks,self.w_vs]:
            z=layer(self.layer_norm(x)).view(b,t,2,64)
            streams.append(z.permute(2,0,1,3).contiguous().view(-1,t,64))
        z=self.attention(*streams).view(2,b,t,64).permute(1,2,0,3).contiguous().view(b,t,128)
        return x+self.dropout(self.fc(z))


class FeedForward(nn.Module):
    def __init__(self,dropout):
        super().__init__();self.w_1=nn.Conv1d(128,1024,9,padding=4);self.w_2=nn.Conv1d(1024,128,1)
        self.layer_norm=nn.LayerNorm(128);self.dropout=nn.Dropout(dropout)

    def forward(self,x):
        z=self.layer_norm(x).transpose(1,2)
        return x+self.dropout(self.w_2(F.relu(self.w_1(z))).transpose(1,2))


class FFTBlock(nn.Module):
    def __init__(self,dropout):
        super().__init__();self.slf_attn=MultiHead(dropout);self.pos_ffn=FeedForward(dropout)

    def forward(self,x):return self.pos_ffn(self.slf_attn(x))


class HQ(nn.Module):
    """Integer original subject ID minus1; one-hot71 is formed inside forward."""
    def __init__(self):
        super().__init__()
        # Official initialization order matters for a fresh seed.
        self.fc=nn.Linear(128,1);self.conv=nn.Conv1d(64,128,7,padding=3)
        self.layer_stack=nn.ModuleList([FFTBlock(.3) for _ in range(8)])
        self.sub_proj=nn.Linear(71,128)

    def forward(self,x,subject):
        if x.ndim!=3 or x.shape[2]!=64 or subject.shape!=(len(x),):raise ValueError('HQ contract')
        x=self.conv(x.transpose(1,2)).transpose(1,2)+self.sub_proj(F.one_hot(subject,71).float()).unsqueeze(1)
        for layer in self.layer_stack:x=layer(x)
        return self.fc(x)


def decaf_module():
    name='d34_fixed_decaf'
    if name not in sys.modules:
        package=types.ModuleType(name);package.__path__=[str(SOURCES/'fixed_decaf_canonical/src/models')]
        sys.modules[name]=package
    return importlib.import_module(name+'.two_branch_model_recursive')


def full_decaf():
    return decaf_module().TwoBranchModelRecursive(**PARAMS,dropout=.6,fusion_strategy='dynamic',
        rnn_type='gru',context_seconds=3.,prediction_seconds=3.5)


def build(role,seed):
    torch.manual_seed(seed)
    if role=='HQ':return HQ()
    full=full_decaf()
    if role=='DECAF_FULL':return full
    if role=='DECAF_EEG':return full.eeg_branch
    raise ValueError(role)


def current_scale(p):
    low=p.min(dim=1,keepdim=True).values;high=p.max(dim=1,keepdim=True).values
    return (p-low)/(high-low+1e-6)


def forecast(model,current,history,reverse=False):
    if history.shape[1:]!=(192,1) or current.shape[1:]!=(224,1):raise ValueError('DECAF forecast contract')
    if reverse:history=history.flip(1)
    prior=torch.sigmoid(model.envelope_branch(envelope_context=history)['envelope_pred'])
    fused,weight=model.fuse_predictions(prior,current)
    return fused,prior,weight


def train_forward(model,role,x,subject=None,teacher=None):
    if not model.training:raise RuntimeError('TRAIN forward needs train mode')
    if role=='HQ':
        if teacher is not None:raise ValueError('HQ has no teacher')
        return model(x,subject)
    if x.shape[1:]!=(224,64):raise ValueError('DECAF224 current')
    if role=='DECAF_EEG':
        if teacher is not None:raise ValueError('EEG control has no teacher')
        return current_scale(model(x)['envelope'])
    if teacher is None or teacher.shape[1:]!=(192,1):raise ValueError('TRAIN-only teacher192 required')
    # Use the actual fixed TRAIN forward, including its ratio1 random draw.
    return model(x,eeg_context=None,envelope_context_gt=teacher,teacher_forcing_ratio=1.)['envelope']


def raw_eeg(model,role,x,subject=None):
    if model.training:raise RuntimeError('Deployment requires eval/dropout off')
    if role=='HQ':return model(x,subject)
    return (model.eeg_branch if role=='DECAF_FULL' else model)(x)['envelope']


def loss(pred,target,role):
    p=pred.reshape(len(pred),-1);y=target.reshape(len(target),-1)
    pc=p-p.mean(1,keepdim=True);yc=y-y.mean(1,keepdim=True)
    if role=='HQ':
        product=pc.square().sum(1)*yc.square().sum(1)
        zero=product==0
        root=torch.where(zero,torch.zeros_like(product),torch.where(zero,torch.ones_like(product),product).sqrt())
        den=root+1e-6
    else:den=(pc.square().sum(1)+1e-8).sqrt()*(yc.square().sum(1)+1e-8).sqrt()
    r=(pc*yc).sum(1)/den
    # TRAIN keeps the original smooth DECAF gradient at constant predictions.
    # HQ zero norm uses the finite limiting numerator derivative, without sqrt(0) NaN.
    # Scoring's zero-variance r=0 rule is separate from this differentiable loss.
    return ((-r if role=='HQ' else 1-r)+.2*(p-y).abs().mean(1)).mean()


def optimizer(model,role):
    if role=='HQ':return torch.optim.Adam(model.parameters(),lr=.0005,betas=(.9,.98),eps=1e-9)
    return torch.optim.Adam(model.parameters(),lr=.0003,betas=(.9,.999),eps=1e-8)


def update_noam(opt,step,steps_per_epoch=4235):
    value=128**(-.5)*min(step**(-.5),step*(3*steps_per_epoch)**(-1.5))
    for group in opt.param_groups:group['lr']=value
    return value
