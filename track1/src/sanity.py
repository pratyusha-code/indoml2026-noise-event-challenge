#!/usr/bin/env python3
import argparse,json,numpy as np
from dataset import VaaniSED
from constants import CLASSES,FPS
from metrics import sed_score
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--base",required=True);a=ap.parse_args();ds=VaaniSED(a.base,"val");refs=[];zero=[];always=[]
 for _,y,m,_ in ds:
  n=int(m.sum());rr=[]
  for k,c in enumerate(CLASSES):
   z=y[:n,k].numpy()>0;d=np.diff(np.pad(z.astype(np.int8),(1,1)));rr += [{"event_label":c,"event_onset":x/FPS,"event_offset":z/FPS} for x,z in zip(np.where(d==1)[0],np.where(d==-1)[0])]
  refs.append(rr);zero.append([]);always.append([{"event_label":c,"event_onset":0.,"event_offset":n/FPS} for c in CLASSES])
 print(json.dumps({"all_zero":sed_score(refs,zero),"always_on":sed_score(refs,always)},indent=2))
if __name__=="__main__":main()
