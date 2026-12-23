import torch
import os
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def loader(kind="fashion",train=True,n=12000,batch=128,size=28,signed=False):
    if os.environ.get("TP_BUDGET")=="small" and n is not None:
        n=min(n,2000)
    cls=datasets.FashionMNIST if kind=="fashion" else datasets.MNIST
    tr=[transforms.Resize((size,size)),transforms.ToTensor()]
    if signed: tr.append(transforms.Normalize((.5,),(.5,)))
    ds=cls("data",train=train,download=True,transform=transforms.Compose(tr))
    if n is not None: ds=Subset(ds,range(min(n,len(ds))))
    return DataLoader(ds,batch_size=batch,shuffle=train,num_workers=0)

def grid(x,title="",signed=False):
    x=x.detach().cpu()
    if signed: x=(x+1)/2
    fig,axs=plt.subplots(2,6,figsize=(10,4))
    for ax in axs.flat: ax.axis("off")
    for ax,v in zip(axs.flat,x): ax.imshow(v.squeeze(),cmap="gray",vmin=0,vmax=1)
    fig.suptitle(title); plt.tight_layout(); plt.show()

def fit(m,dl,loss,dev,epochs=3,lr=.001):
    if os.environ.get("TP_BUDGET")=="small":
        epochs=min(epochs,2)
    m.to(dev).train()
    opt=torch.optim.Adam(m.parameters(),lr=lr)
    history=[]
    for ep in range(epochs):
        total=0
        for x,y in dl:
            x,y=x.to(dev),y.to(dev)
            opt.zero_grad()
            l=loss(m,x,y)
            l.backward(); opt.step()
            total+=l.item()*len(x)
        history.append(total/len(dl.dataset))
        print(ep+1,history[-1])
    m.eval()
    return history

def curve(h):
    plt.plot(h); plt.xlabel("Époque"); plt.ylabel("Perte"); plt.show()
