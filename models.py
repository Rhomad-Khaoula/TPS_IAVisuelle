"""Modèles pédagogiques pour les TP de génération visuelle."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

class AE(nn.Module):
    def __init__(self, latent=128, conv=False):
        super().__init__()
        self.conv = conv
        if conv:
            self.enc = nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(64*7*7,latent))
            self.dec = nn.Sequential(nn.Linear(latent,64*7*7),nn.Unflatten(1,(64,7,7)),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Sigmoid())
        else:
            self.enc = nn.Sequential(nn.Flatten(),nn.Linear(784,1024),nn.ReLU(),nn.Linear(1024,256),nn.ReLU(),nn.Linear(256,latent))
            self.dec = nn.Sequential(nn.Linear(latent,256),nn.ReLU(),nn.Linear(256,1024),nn.ReLU(),nn.Linear(1024,784),nn.Sigmoid(),nn.Unflatten(1,(1,28,28)))
    def forward(self,x):
        return self.dec(self.enc(x))

class VAE(nn.Module):
    def __init__(self,latent=16, conditional=False):
        super().__init__()
        self.conditional=conditional
        self.enc=nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),nn.Flatten())
        self.stats=nn.Linear(64*49+(10 if conditional else 0),2*latent)
        self.fc=nn.Linear(latent+(10 if conditional else 0),64*49)
        self.dec=nn.Sequential(nn.Unflatten(1,(64,7,7)),nn.ConvTranspose2d(64,32,4,2,1),nn.SiLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Sigmoid())
    def condition(self,h,y):
        return torch.cat([h,F.one_hot(y,10).to(h.dtype)],1) if self.conditional else h
    def decode(self,z,y=None):
        return self.dec(self.fc(self.condition(z,y)))
    def forward(self,x,y=None):
        mu,lv=self.stats(self.condition(self.enc(x),y)).chunk(2,1)
        lv=lv.clamp(-12,12)
        z=mu+torch.randn_like(mu)*torch.exp(lv/2)
        return self.decode(z,y),mu,lv

class MaskedConv2d(nn.Conv2d):
    def __init__(self,kind,*args,**kwargs):
        super().__init__(*args,**kwargs)
        mask=torch.ones_like(self.weight)
        h,w=self.kernel_size
        mask[:,:,h//2+1:,:]=0
        mask[:,:,h//2,w//2+(kind=="B"):]=0
        self.register_buffer("mask",mask)
    def forward(self,x):
        return F.conv2d(x,self.weight*self.mask,self.bias,self.stride,self.padding,self.dilation,self.groups)

class PixelCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(MaskedConv2d("A",1,64,7,padding=3),nn.ReLU(),*[m for _ in range(4) for m in (MaskedConv2d("B",64,64,3,padding=1),nn.ReLU())],nn.Conv2d(64,256,1))
    def forward(self,x):
        return self.net(x)
    @torch.no_grad()
    def sample(self,n,dev):
        x=torch.zeros(n,1,28,28,device=dev)
        for i in range(28):
            for j in range(28):
                p=self(x)[:,:,i,j].softmax(1)
                x[:,0,i,j]=torch.multinomial(p,1).squeeze(1)/255
        return x

class ToyGAN(nn.Module):
    def __init__(self,dim=2,zdim=10,classes=0):
        super().__init__()
        self.zdim=zdim
        self.classes=classes
        self.G=nn.Sequential(nn.Linear(zdim+classes,128),nn.LeakyReLU(.2),nn.Linear(128,128),nn.LeakyReLU(.2),nn.Linear(128,dim))
        self.D=nn.Sequential(nn.Linear(dim+classes,128),nn.LeakyReLU(.2),nn.Linear(128,128),nn.LeakyReLU(.2),nn.Linear(128,1))
    def cond(self,x,y):
        return torch.cat([x,F.one_hot(y,self.classes).float()],1) if self.classes else x
    def generate(self,z,y=None):
        return self.G(self.cond(z,y))
    def discriminate(self,x,y=None):
        return self.D(self.cond(x,y))

def gan_step(m,x,og,od,y=None):
    z=torch.randn(len(x),m.zdim,device=x.device)
    od.zero_grad()
    fake=m.generate(z,y)
    ld=F.softplus(-m.discriminate(x,y)).mean()+F.softplus(m.discriminate(fake.detach(),y)).mean()
    ld.backward()
    od.step()
    og.zero_grad()
    lg=F.softplus(-m.discriminate(m.generate(torch.randn_like(z),y),y)).mean()
    lg.backward()
    og.step()
    return ld.item(),lg.item()

class TimeBlock(nn.Module):
    def __init__(self,a,b,td):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
        self.time=nn.Linear(td,b)
    def forward(self,x,t):
        return self.conv(x)+self.time(t)[:,:,None,None]

class UNet(nn.Module):
    def __init__(self,channels=1,base=32,context=0):
        super().__init__()
        self.tm=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,64))
        self.a=TimeBlock(channels,base,64)
        self.b=TimeBlock(base,base*2,64)
        self.mid=TimeBlock(base*2,base*2,64)
        self.up=TimeBlock(base*3,base,64)
        self.out=nn.Conv2d(base,channels,1)
        self.attn=nn.MultiheadAttention(base*2,4,kdim=context,vdim=context,batch_first=True) if context else None
        self.attn_hi=nn.MultiheadAttention(base,4,kdim=context,vdim=context,batch_first=True) if context else None
    def forward(self,x,t,c=None):
        f=torch.exp(-math.log(10000)*torch.arange(16,device=x.device)/15)
        v=t.float()[:,None]*f[None,:]
        e=self.tm(torch.cat([v.sin(),v.cos()],1))
        a=self.a(x,e)
        if self.attn_hi is not None and c is not None:
            q=a.flatten(2).transpose(1,2)
            q=q+self.attn_hi(q,c,c,need_weights=False)[0]
            a=q.transpose(1,2).reshape_as(a)
        b=self.b(F.avg_pool2d(a,2),e)
        b=self.mid(b,e)
        if self.attn is not None and c is not None:
            q=b.flatten(2).transpose(1,2)
            q=q+self.attn(q,c,c,need_weights=False)[0]
            b=q.transpose(1,2).reshape_as(b)
        h=F.interpolate(b,size=a.shape[-2:],mode="nearest")
        return self.out(self.up(torch.cat([h,a],1),e))

class Diffusion:
    def __init__(self,T=300,dev="cpu"):
        self.beta=torch.linspace(1e-4,.02,T,device=dev)
        self.alpha=1-self.beta
        self.abar=self.alpha.cumprod(0)
        self.T=T
    def q(self,x,t,noise):
        a=self.abar[t].reshape(-1,*([1]*(x.ndim-1)))
        return a.sqrt()*x+(1-a).sqrt()*noise
    def loss(self,m,x,c=None):
        t=torch.randint(self.T,(len(x),),device=x.device)
        n=torch.randn_like(x)
        return F.mse_loss(m(self.q(x,t,n),t,c),n)
    @torch.no_grad()
    def ddim(self,m,x,steps=50,eta=0.,c=None):
        times=torch.linspace(self.T-1,0,min(steps,self.T)).long().tolist()
        for t,s in zip(times,times[1:]+[-1]):
            at=self.abar[t]
            ass=self.abar[s] if s>=0 else torch.ones_like(at)
            tt=torch.full((len(x),),t,device=x.device,dtype=torch.long)
            eps=m(x,tt,c)
            x0=((x-(1-at).sqrt()*eps)/at.sqrt()).clamp(-1,1)
            sig=eta*((1-ass)/(1-at)*(1-at/ass)).clamp_min(0).sqrt()
            x=ass.sqrt()*x0+(1-ass-sig**2).clamp_min(0).sqrt()*eps
            if eta and s>=0:
                x=x+sig*torch.randn_like(x)
        return x.clamp(-1,1)

def sigma(t,lo=.01,hi=50.):
    return lo*(hi/lo)**t

def dsm_loss(m,x):
    t=torch.rand(len(x),device=x.device)*.999+.001
    s=sigma(t).reshape(-1,*([1]*(x.ndim-1)))
    n=torch.randn_like(x)
    score=m(x+s*n,t*999)/s
    return ((s*score+n)**2).mean()

@torch.no_grad()
def ve_sample(m,x,steps=50,method="sde"):
    ts=torch.linspace(1,0,steps+1,device=x.device)
    for t,s in zip(ts[:-1],ts[1:]):
        st,ss=sigma(t),sigma(s)
        delta=st**2-ss**2
        tt=torch.full((len(x),),float(t),device=x.device)
        score=m(x,tt*999)/st
        x=x+delta*score*(.5 if method=="ode" else 1.)
        if method!="ode":
            x=x+delta.sqrt()*torch.randn_like(x)
        if method=="pc":
            score=m(x,torch.full_like(tt,float(s))*999)/ss
            z=torch.randn_like(x)
            dims=tuple(range(1,x.ndim))
            eps=2*(.16*z.square().sum(dims).sqrt()/score.square().sum(dims).sqrt().clamp_min(1e-8))**2
            eps=eps.reshape(-1,*([1]*(x.ndim-1))).clamp(max=float(ss**2))
            x=x+eps*score+(2*eps).sqrt()*z
    return x

def slerp(a,b,t):
    u=F.normalize(a.flatten(),dim=0)
    v=F.normalize(b.flatten(),dim=0)
    angle=torch.acos((u@v).clamp(-.999999,.999999))
    return (torch.sin((1-t)*angle)*a+torch.sin(t*angle)*b)/torch.sin(angle)

class DCGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.ConvTranspose2d(100,128,7,1,0,bias=False),nn.BatchNorm2d(128),nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),
            nn.ConvTranspose2d(64,1,4,2,1),nn.Tanh())
    def forward(self,z):
        return self.net(z.reshape(-1,100,1,1))

class DCDisc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,64,4,2,1),nn.LeakyReLU(.2),
            nn.Conv2d(64,128,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(128*49,1))
    def forward(self,x): return self.net(x)

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,6,5,padding=2),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(6,16,5),nn.ReLU(),nn.AvgPool2d(2),nn.Flatten(),
            nn.Linear(16*5*5,120),nn.ReLU(),nn.Linear(120,84),nn.ReLU(),nn.Linear(84,10))
    def forward(self,x): return self.net(x)
