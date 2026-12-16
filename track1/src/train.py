#!/usr/bin/env python3
import argparse,json,random,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from constants import CLASSES,FPS
from dataset import VaaniSED
from decode import decode
from metrics import sed_score,dice_score
from model import CRNN

def seedall(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def evaluate(model,loader,device):
    model.eval();ps=[];ys=[];ms=[];refs=[];preds=[]
    with torch.no_grad():
      for x,y,m,ids in loader:
        prob=torch.sigmoid(model(x.to(device))).cpu();ps.append(prob.numpy());ys.append(y.numpy()>0.5);ms.append(m.numpy())
        for q,t,mask in zip(prob.numpy(),y.numpy(),m.numpy()):
          valid=int(mask.sum());preds.append(decode(q[:valid])); rr=[]
          for k,c in enumerate(CLASSES):
            z=t[:valid,k]>0.5;d=np.diff(np.pad(z.astype(np.int8),(1,1)));rr += [{"event_label":c,"event_onset":a/FPS,"event_offset":b/FPS} for a,b in zip(np.where(d==1)[0],np.where(d==-1)[0])]
          refs.append(rr)
    f1,per=sed_score(refs,preds);dice=dice_score(np.concatenate(ps),np.concatenate(ys),np.concatenate(ms));return {"event_f1":f1,"dice":dice,"score":(f1+dice)/2,"per_class_f1":per}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--base",required=True);ap.add_argument("--run",required=True);ap.add_argument("--overfit",action="store_true");ap.add_argument("--epochs",type=int,default=50);ap.add_argument("--batch-size",type=int,default=16);ap.add_argument("--seed",type=int,default=42);a=ap.parse_args();seedall(a.seed)
 out=Path(a.base)/"runs"/a.run;out.mkdir(parents=True,exist_ok=True);(out/"checkpoints").mkdir(exist_ok=True);device="cuda:0" if torch.cuda.is_available() else "cpu"
 tr=VaaniSED(a.base,"train",10 if a.overfit else None);va=tr if a.overfit else VaaniSED(a.base,"val");tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=2,pin_memory=True);vl=DataLoader(va,batch_size=a.batch_size,num_workers=2,pin_memory=True)
 model=CRNN().to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",patience=2,factor=.5)
 pos_weight=None
 if a.overfit:
  pos=torch.zeros(7);valid_frames=0
  for _,y,m,_ in tr: pos += (y*m.unsqueeze(-1)).sum(0); valid_frames += int(m.sum())
  pos_weight=torch.where(pos>0,(valid_frames-pos)/pos,torch.ones_like(pos)).clamp(1,50).to(device)
  print(json.dumps({"overfit_pos_weight":pos_weight.cpu().tolist()}),flush=True)
 lossfn=torch.nn.BCEWithLogitsLoss(reduction="none",pos_weight=pos_weight);writer=SummaryWriter(str(out/"tensorboard"));history=[];best=-1;stale=0
 for epoch in range(1,a.epochs+1):
  model.train();total=0
  for x,y,m,_ in tl:
   x,y,m=x.to(device),y.to(device),m.to(device);opt.zero_grad();logits=model(x);loss=(lossfn(logits,y)*m.unsqueeze(-1)).sum()/(m.sum()*7);loss.backward();opt.step();total+=loss.item()
  met=evaluate(model,vl,device);met.update(epoch=epoch,train_loss=total/len(tl),lr=opt.param_groups[0]["lr"]);history.append(met);print(json.dumps(met),flush=True);writer.add_scalar("loss/train",met["train_loss"],epoch);writer.add_scalar("score/val",met["score"],epoch)
  if met["event_f1"]>best:best=met["event_f1"];stale=0;torch.save({"model":model.state_dict(),"metrics":met,"classes":CLASSES},out/"checkpoints"/"best.pt")
  else:stale+=1
  if not a.overfit: sched.step(met["event_f1"])
  if not a.overfit and stale>=7:break
 (out/"history.json").write_text(json.dumps(history,indent=2));writer.close()
if __name__=="__main__":main()
