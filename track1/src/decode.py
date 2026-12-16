import numpy as np
from scipy.ndimage import median_filter
from constants import CLASSES,FPS
def decode(probs,threshold=.5,median=9,merge_gap=.1):
    ans=[]
    for k,label in enumerate(CLASSES):
        z=median_filter((probs[:,k]>=threshold).astype(np.int8),size=median);d=np.diff(np.pad(z,(1,1)))
        seg=list(zip(np.where(d==1)[0],np.where(d==-1)[0]));merged=[];gap=round(merge_gap*FPS)
        for a,b in seg:
            if merged and a-merged[-1][1]<=gap:merged[-1]=(merged[-1][0],b)
            else:merged.append((a,b))
        ans += [{"event_label":label,"event_onset":a/FPS,"event_offset":b/FPS} for a,b in merged]
    return ans
