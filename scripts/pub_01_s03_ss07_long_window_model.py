# D44 explicit self-written SHINE-inspired adaptation, not official source.
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

class ChannelNorm(nn.Module):
    def __init__(self):super().__init__();self.norm=nn.LayerNorm(96,eps=1e-5,elementwise_affine=True)
    def forward(self,x):return self.norm(x.transpose(1,2)).transpose(1,2)

class Temporal(nn.Module):
    def __init__(self,d):
        super().__init__();self.depth=nn.Conv1d(96,192,9,padding=4*d,dilation=d,groups=96,bias=True)
        self.mix=nn.Sequential(nn.Conv1d(96,192,1,bias=True),nn.GELU(),nn.Conv1d(192,96,1,bias=True));self.norm=ChannelNorm()
    def forward(self,x):
        z=self.depth(x);v,g=z.reshape(z.shape[0],96,2,z.shape[-1]).unbind(dim=2);return self.norm(x+.5*self.mix(torch.tanh(v)*torch.sigmoid(g)))

class Context(nn.Module):
    def __init__(self):
        super().__init__();self.pos=nn.Conv1d(96,96,31,padding=15,groups=96,bias=True)
        self.attnorm=nn.LayerNorm(96,eps=1e-5);self.att=nn.MultiheadAttention(96,4,dropout=.1,bias=True,batch_first=True)
        self.outdrop=nn.Dropout(.1);self.ffnorm=nn.LayerNorm(96,eps=1e-5)
        self.ff=nn.Sequential(nn.Linear(96,384,bias=True),nn.GELU(),nn.Dropout(.1),nn.Linear(384,96,bias=True),nn.Dropout(.1))
    def forward(self,x):
        x=(x+.2*self.pos(x)).transpose(1,2);q=self.attnorm(x)
        kv=F.avg_pool1d(q.transpose(1,2),8,stride=8,ceil_mode=True,count_include_pad=False).transpose(1,2)
        a=self.att(q,kv,kv,need_weights=False)[0];x=x+self.outdrop(a)
        return (x+self.ff(self.ffnorm(x))).transpose(1,2)

class Backbone(nn.Module):
    def __init__(self):
        super().__init__();self.short=nn.Conv1d(64,96,1,bias=True)
        self.main=nn.Sequential(nn.Conv1d(64,192,1,bias=True),nn.GELU(),nn.Conv1d(192,96,1,bias=True))
        self.norm=ChannelNorm();self.temporal=nn.ModuleList([Temporal(2**i) for i in range(8)])
        self.join=nn.Sequential(nn.Conv1d(480,96,1,bias=True),ChannelNorm(),nn.GELU())
        self.context=nn.Sequential(Context(),Context())
    def forward(self,x):
        x=self.norm((self.short(x)+self.main(x))/math.sqrt(2));states=[x]
        for i,block in enumerate(self.temporal):
            x=block(x)
            if (i+1)%2==0:states.append(x)
        local=self.join(torch.cat(states,dim=1));return local,self.context(local)

class LongWindow(nn.Module):
    def __init__(self,backbone,local,context,gate):
        super().__init__();self.backbone=backbone;self.local=local;self.context=context;self.gate=gate
    def forward(self,x):
        h,c=self.backbone(x);yl=self.local(h);yc=self.context(c);g=torch.sigmoid(self.gate(torch.cat([h,c],dim=1)))
        return dict(fused=yl+g*(yc-yl),local=yl,context=yc,gate=g)

def make(role,seed):
    assert role in ['L_E','L_EM']
    # All initialization is CPU and isolated from the formal dropout streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed);backbone=Backbone()
        env=[nn.Conv1d(n,1,1,bias=True) for n in [96,96,192]]
        if role=='L_E':heads=env
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+440000);heads=[nn.Conv1d(n,11,1,bias=True) for n in [96,96,192]]
            with torch.no_grad():
                for dst,src in zip(heads,env):dst.weight[:1].copy_(src.weight);dst.bias[:1].copy_(src.bias)
    net=LongWindow(backbone,*heads)
    expected=628131 if role=='L_E' else 632001
    assert sum(p.numel() for p in net.parameters())==expected
    return net

def common_hash(net):
    h=hashlib.sha256()
    for name,value in net.state_dict().items():
        if not name.startswith('backbone.'):value=value[:1]
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def channel_loss(pred,target):
    a=pred-pred.mean(-1,keepdim=True);b=target-target.mean(-1,keepdim=True)
    covariance=(a*b).mean(-1);va=a.square().mean(-1);vb=b.square().mean(-1)
    r=covariance/torch.sqrt((va+1e-8)*(vb+1e-8))
    parts=(1-r).mean(0)
    return parts[0] if pred.shape[1]==1 else parts[0]+parts[1:].mean()

def objective(outputs,target):
    return channel_loss(outputs['fused'],target)+.1*channel_loss(outputs['local'],target)+.1*channel_loss(outputs['context'],target)
