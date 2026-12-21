"""Higher resolution detector with extra sampling for multi-label textures."""
from scripts.train_six import CLASSES,block
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import cv2
import sys
from pathlib import Path
import numpy as np
import time
import torch
from torch import nn
import torch.nn.functional as F


def dataset(z):
    labels={Path(n).stem:n for n in z.namelist() if n.endswith(".xml")}
    yy,xx=np.mgrid[:20,:20]+.5
    images,targets=[],[]
    for n in sorted(z.namelist()):
        if '/train/images/' not in n or not n.endswith('.jpg'):
            continue
        a=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),0)
        images.append(cv2.resize(a,(160,160),interpolation=cv2.INTER_AREA))
        target=np.zeros((6,5,20,20),np.float32)
        for obj in ET.fromstring(z.read(labels[Path(n).stem])).findall('object'):
            c=CLASSES.index(obj.findtext('name').strip())
            l,t,r,b=[int(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
            w,h=(r-l+1)*.10,(b-t+1)*.10
            dx,dy=(l-1+r)*.05-xx,(t-1+b)*.05-yy
            d=(dx/np.clip(w*.30,1,2.5))**2+(dy/np.clip(h*.30,1,2.5))**2
            center=np.maximum(0,1-d*.65)*(d<=1)
            mask=center>target[c,0]
            for i,val in enumerate((center,dx/2,dy/2,np.log(w/5),np.log(h/5))):
                target[c,i]=np.where(mask,val,target[c,i])
        targets.append(target)
    return torch.tensor(np.stack(images),dtype=torch.float32)[:,None],torch.tensor(np.stack(targets))


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(1,12,2),block(12,24,2),block(24,24),block(24,40,2))
        self.deep=nn.Sequential(block(40,48),block(48,48),block(48,48),block(48,48))
        self.head=nn.Sequential(block(88,48),nn.Conv2d(48,30,1))
        self.head[-1].bias.data[::5]=-4

    def forward(self,x):
        x=x-x.mean((2,3),keepdim=True)
        x=x/(x.square().mean((2,3),keepdim=True)+4).sqrt()
        f=self.stem(x)
        return self.head(torch.cat((f,self.deep(f)),dim=1)).reshape(-1,6,5,20,20)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(517)
    with ZipFile(sys.argv[1]) as z:
        x,y=dataset(z)
    positives=y[:,:,0].amax((2,3))>0
    weights=torch.where(positives[:,1:3].any(1),1.8,0.65)
    weights[positives.sum(1)>1]=3.0
    net=Detector()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    epochs=42
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for epoch in range(40):  # 40 epochs on a 42-step cosine schedule
        start=time.time()
        for idx in torch.multinomial(weights,1152,replacement=True).split(48):
            a,b=x[idx],y[idx]
            for axis in (-1,-2):
                if torch.rand(())<.5:
                    a,b=a.flip(axis),b.flip(axis)
                    b[:,:,abs(axis)]*=-1
            if torch.rand(())<.5:
                a,b=a.transpose(-1,-2),b[:,:,[0,2,1,4,3]].transpose(-1,-2)
            # vary contrast, invert occasionally, preserve box coordinates
            if torch.rand(())<.15:
                a=255-a
            out=net(a)
            c=b[:,:,0]
            p=out[:,:,0]
            cls=(F.binary_cross_entropy_with_logits(p,c,reduction='none')*(p.sigmoid()-c).square()).sum()/c.sum()
            reg=(F.smooth_l1_loss(out[:,:,1:],b[:,:,1:],reduction='none',beta=.3)*c.unsqueeze(2)).sum()/c.sum()
            loss=cls+1.4*reg
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if epoch%4==3 or epoch==0:
            print(epoch+1,time.time()-start,loss.item(),flush=True)
            if epoch>=15:
                net.eval()
                torch.onnx.export(net,torch.zeros(1,1,160,160),'src/service/fine6.onnx',input_names=['gray'],opset_version=17,dynamo=False)
                net.train()
