"""Train multi-label NEU-DET texture and coarse location heads on CPU."""
import sys
import time
from zipfile import ZipFile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch
from torch import nn
import torch.nn.functional as F

CLASSES = ('crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches')


def examples(z, split):
    labels = {Path(n).stem:n for n in z.namelist() if n.endswith('.xml')}
    for n in sorted(z.namelist()):
        if not n.startswith('NEU-DET/'+split+'/images/') or not n.endswith('.jpg'):
            continue
        a = cv2.imdecode(np.frombuffer(z.read(n),np.uint8),0)
        boxes = np.zeros((6,12,12),np.float32)
        for obj in ET.fromstring(z.read(labels[Path(n).stem])).findall('object'):
            i = CLASSES.index(obj.findtext('name').strip())
            l,t,r,b = [int(obj.findtext('bndbox/'+key)) for key in ('xmin','ymin','xmax','ymax')]
            boxes[i,max(0,(t-1)*12//200):(b*12+199)//200,max(0,(l-1)*12//200):(r*12+199)//200] = 1
        yield cv2.resize(a,(96,96),interpolation=cv2.INTER_AREA), boxes


def block(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(block(1,16,2),block(16,24,2),block(24,24),block(24,48,2),
                                     block(48,48),block(48,64),block(64,64))
        self.map = nn.Conv2d(64,6,1)
        self.cls = nn.Linear(64,6)

    def forward(self,x):
        x = (x-x.mean((2,3),keepdim=True))
        x = x/(x.square().mean((2,3),keepdim=True)+4).sqrt()
        f = self.encoder(x)
        heat = self.map(f)
        return self.cls(f.mean((2,3))),heat


def dataset(z,split):
    x,b = zip(*examples(z,split))
    return torch.tensor(np.stack(x),dtype=torch.float32)[:,None],torch.tensor(np.stack(b))


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(123)
    with ZipFile(sys.argv[1]) as z:
        x,b = dataset(z,'train')
        test,truth = dataset(z,'validation')
    model=Net()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    epochs=36
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for epoch in range(epochs):
        start=time.time()
        model.train()
        for ids in torch.randperm(len(x)).split(48):
            a,m=x[ids],b[ids]
            for axis in (2,3):
                if torch.rand(())<.5:
                    a,m=a.flip(axis),m.flip(axis)
            if torch.rand(())<.5:
                a,m=a.transpose(2,3),m.transpose(2,3)
            y,h=model(a)
            loss=F.binary_cross_entropy_with_logits(y,m.amax((2,3)),pos_weight=torch.tensor(2.0))
            loss+=F.binary_cross_entropy_with_logits(h,m,pos_weight=torch.tensor(3.0))
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch%4==3 or epoch==0:
            model.eval()
            with torch.no_grad():
                p=torch.cat([model(t)[0] for t in test.split(48)]).sigmoid()>.5
                actual=truth.amax((2,3)).bool()
                print(epoch+1,round(time.time()-start,2),'TP', (p&actual).sum(0).tolist(),'FP',(p&~actual).sum(0).tolist(),'actual',actual.sum(0).tolist(),flush=True)
            torch.save(model.state_dict(),'six.pt')
    torch.onnx.export(model,torch.zeros(1,1,96,96),'src/service/steel6.onnx',input_names=['gray'],output_names=['scores','regions'],opset_version=17,dynamo=False)
