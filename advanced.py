"""Composants StyleGAN pédagogique et génération de volumes."""
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm
import torch.nn.functional as F

class StyledBlock(nn.Module):
    def __init__(self,a,b,w,up=False):
        super().__init__()
        self.up=up
        self.conv=nn.Conv2d(a,b,3,padding=1)
        self.style=nn.Linear(w,2*b)
        self.noise=nn.Parameter(torch.zeros(1,b,1,1))
    def forward(self,x,w,noise=True):
        if self.up:
            x=F.interpolate(x,scale_factor=2,mode="nearest")
        x=self.conv(x)
        if noise:
            x=x+self.noise*torch.randn(len(x),1,*x.shape[-2:],device=x.device)
        x=F.leaky_relu(x,.2)
        g,b=self.style(w).chunk(2,1)
        return F.instance_norm(x)*(1+g[:,:,None,None])+b[:,:,None,None]

class MiniStyle(nn.Module):
    def __init__(self,z=100,w=64):
        super().__init__()
        self.mapping=nn.Sequential(nn.Linear(z,w),nn.LeakyReLU(.2),nn.Linear(w,w),nn.LeakyReLU(.2))
        self.constant=nn.Parameter(torch.randn(1,64,7,7))
        self.blocks=nn.ModuleList([StyledBlock(64,64,w),StyledBlock(64,32,w,True),StyledBlock(32,16,w,True)])
        self.out=nn.Conv2d(16,1,1)
    def map(self,z):
        return self.mapping(F.normalize(z,dim=1))
    def synth(self,w,w2=None,split=1,noise=True):
        x=self.constant.expand(len(w),-1,-1,-1)
        for i,block in enumerate(self.blocks):
            x=block(x,w2 if w2 is not None and i>=split else w,noise)
        return self.out(x).tanh()
    def forward(self,z):
        return self.synth(self.map(z))

class Disc2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(64*49,1))
    def forward(self,x):
        return self.net(x)

class Gen3(nn.Module):
    def __init__(self,R=16,z=128):
        super().__init__()
        self.fc=nn.Linear(z,64*4**3)
        layers=[]
        c=64
        r=4
        while r<R:
            o=max(c//2,8)
            layers.extend([nn.ConvTranspose3d(c,o,4,2,1),nn.BatchNorm3d(o),nn.ReLU()])
            c=o
            r*=2
        self.net=nn.Sequential(*layers,nn.Conv3d(c,1,3,padding=1),nn.Tanh())
    def forward(self,z):
        return self.net(self.fc(z).reshape(-1,64,4,4,4))

class Disc3(nn.Module):
    def __init__(self,R=16):
        super().__init__()
        layers=[]
        c=1
        r=R
        out=16
        while r>4:
            layers.extend([spectral_norm(nn.Conv3d(c,out,4,2,1)),nn.LeakyReLU(.2)])
            c=out
            out=min(out*2,128)
            r//=2
        self.net=nn.Sequential(*layers,nn.Flatten(),spectral_norm(nn.Linear(c*4**3,1)))
    def forward(self,x):
        return self.net(x)

class Block3(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv3d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
        self.t=nn.Linear(32,b)
    def forward(self,x,t):
        return self.conv(x)+self.t(t)[:,:,None,None,None]

class UNet3(nn.Module):
    def __init__(self,b=16):
        super().__init__()
        self.time=nn.Sequential(nn.Linear(1,32),nn.SiLU(),nn.Linear(32,32))
        self.a=Block3(1,b)
        self.b=Block3(b,2*b)
        self.c=Block3(2*b,4*b)
        self.u=Block3(6*b,2*b)
        self.v=Block3(3*b,b)
        self.out=nn.Conv3d(b,1,1)
    def forward(self,x,t,c=None):
        t=self.time(t.float().reshape(-1,1)/1000)
        a=self.a(x,t)
        b=self.b(F.avg_pool3d(a,2),t)
        c=self.c(F.avg_pool3d(b,2),t)
        u=self.u(torch.cat([F.interpolate(c,scale_factor=2),b],1),t)
        return self.out(self.v(torch.cat([F.interpolate(u,scale_factor=2),a],1),t))

def voxelize(points,R=32):
    lo,hi=points.min(0).values,points.max(0).values
    p=(points-(lo+hi)/2)/(hi-lo).max().clamp_min(1e-8)
    idx=((p*.95+.5)*R).long().clamp(0,R-1)
    v=-torch.ones(1,R,R,R)
    v[0,idx[:,0],idx[:,1],idx[:,2]]=1
    return v

def chamfer(p,q):
    d=torch.cdist(p,q).square()
    return d.min(1).values.mean()+d.min(0).values.mean()

def metrics(real,gen):
    def points(v):
        p=(v[0]>0).nonzero().float()/v.shape[-1]
        if len(p)==0:
            return torch.full((1,3),10.)
        g=torch.Generator().manual_seed(0)
        return p[torch.randperm(len(p),generator=g)[:512]]
    r=[points(v.cpu()) for v in real]
    g=[points(v.cpu()) for v in gen]
    d=torch.stack([torch.stack([chamfer(a,b) for b in r]) for a in g])
    both=g+r
    dist=torch.stack([torch.stack([chamfer(a,b) if i!=j else torch.tensor(float("inf")) for j,b in enumerate(both)]) for i,a in enumerate(both)])
    pred=dist.argmin(1)<len(g)
    truth=torch.arange(len(both))<len(g)
    return {"MMD":d.min(0).values.mean().item(),"COV":d.argmin(1).unique().numel()/len(r),"1-NNA":(pred==truth).float().mean().item()},d

class SpatialVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),nn.Conv2d(64,8,3,padding=1))
        self.dec=nn.Sequential(nn.Conv2d(4,64,3,padding=1),nn.SiLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.SiLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Tanh())
    def encode(self,x):
        mu,lv=self.enc(x).chunk(2,1)
        return mu,lv.clamp(-12,8)
    def forward(self,x):
        mu,lv=self.encode(x)
        z=mu+torch.exp(lv/2)*torch.randn_like(mu)
        return self.dec(z),mu,lv
