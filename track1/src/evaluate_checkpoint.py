#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np,torch
from torch.utils.data import DataLoader
from constants import CLASSES,FPS
from dataset import VaaniSED
from decode import decode
from metrics import sed_score,dice_score
from model import CRNN

def refs_from(y,m):
 out=[]
 for t,mask in zip(y,m):
  n=int(mask.sum());rr=[]
  for k,c in enumerate(CLASSES):
   z=t[:n,k]>.5;d=np.diff(np.pad(z.astype(np.int8),(1,1)))
   rr += [{"event_label":c,"event_onset":a/FPS,"event_offset":b/FPS} for a,b in zip(np.where(d==1)[0],np.where(d==-1)[0])]
  out.append(rr)
 return out
def collect(model,base,split,device):
 ds=VaaniSED(base,split);dl=DataLoader(ds,batch_size=32,num_workers=2,pin_memory=True);ps=[];ys=[];ms=[];ids=[];model.eval()
 with torch.no_grad():
  for x,y,m,c in dl:ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy());ys.append(y.numpy());ms.append(m.numpy());ids.extend(c)
 return np.concatenate(ps),np.concatenate(ys),np.concatenate(ms),ids
def score(probs,y,m,thr):
 refs=refs_from(y,m);pred=[decode(p[:int(mm.sum())],threshold=thr) for p,mm in zip(probs,m)];f,per=sed_score(refs,pred);d=dice_score(probs,y>.5,m,thr);return {"threshold":thr,"event_f1":f,"dice":d,"score":(f+d)/2,"per_class_f1":per},pred
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--base",required=True);ap.add_argument("--run",default="crnn_v1");a=ap.parse_args();base=Path(a.base);out=base/"reports"/a.run;out.mkdir(parents=True,exist_ok=True);device="cuda:0"
 ck=torch.load(base/"runs"/a.run/"checkpoints"/"best.pt",map_location=device);model=CRNN().to(device);model.load_state_dict(ck["model"])
 vp,vy,vm,vi=collect(model,base,"val",device);grid=[]
 for th in np.arange(.1,.91,.1):met,_=score(vp,vy,vm,float(round(th,2)));grid.append(met);print(json.dumps(met),flush=True)
 best=max(grid,key=lambda z:z["score"]);tp,ty,tm,ti=collect(model,base,"test",device);test,preds=score(tp,ty,tm,best["threshold"])
 result={"checkpoint_validation_metrics_at_0.5":ck["metrics"],"threshold_grid":grid,"selected_threshold":best["threshold"],"best_validation":best,"local_test":test,"metric_note":"sed_eval proxy per supplied baseline plan; verify against official Codabench scorer."}
 (out/"evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=True))
 with (out/"local_test_predictions.jsonl").open("w") as f:
  for cid,ev in zip(ti,preds):f.write(json.dumps({"clip_id":cid,"events":ev})+"\n")
 hist=json.loads((base/"runs"/a.run/"history.json").read_text());epochs=[z["epoch"] for z in hist]
 fig,ax=plt.subplots(1,2,figsize=(12,4));ax[0].plot(epochs,[z["train_loss"] for z in hist]);ax[0].set(xlabel="Epoch",ylabel="Masked BCE",title="Training loss");ax[1].plot(epochs,[z["event_f1"] for z in hist],label="F1");ax[1].plot(epochs,[z["dice"] for z in hist],label="Dice");ax[1].legend();ax[1].set(xlabel="Epoch",title="Validation metrics");plt.tight_layout();plt.savefig(out/"training_curves.png",dpi=180);plt.close()
 plt.figure(figsize=(9,4));plt.plot([z["threshold"] for z in grid],[z["score"] for z in grid],marker="o");plt.axvline(best["threshold"],color="red",ls="--");plt.xlabel("Threshold");plt.ylabel("Validation mean(F1, Dice)");plt.title("Global threshold search");plt.tight_layout();plt.savefig(out/"threshold_search.png",dpi=180);plt.close()
 plt.figure(figsize=(10,4));vals=[test["per_class_f1"][c] for c in CLASSES];plt.bar(CLASSES,vals);plt.xticks(rotation=35,ha="right");plt.ylabel("Event F1");plt.title("Local test per-class F1");plt.tight_layout();plt.savefig(out/"test_per_class_f1.png",dpi=180);plt.close()
 print(json.dumps(result,indent=2,allow_nan=True))
if __name__=="__main__":main()
