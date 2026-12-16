import torch
from torch import nn
class CRNN(nn.Module):
    def __init__(self):
        super().__init__();layers=[];c=1
        for o in (16,32,64,128):layers += [nn.Conv2d(c,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d((2,1))];c=o
        self.cnn=nn.Sequential(*layers);self.gru=nn.GRU(128*4,128,batch_first=True,bidirectional=True);self.head=nn.Linear(256,7)
    def forward(self,x):
        x=self.cnn(x).permute(0,3,1,2).contiguous();x=x.view(x.shape[0],x.shape[1],-1);x,_=self.gru(x);return self.head(x)
