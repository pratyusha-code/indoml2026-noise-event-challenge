import numpy as np
from constants import CLASSES
def sed_score(refs,preds):
    # Compatibility for librosa 0.8 imported transitively by sed_eval.
    if not hasattr(np, "complex"): np.complex = complex
    if not hasattr(np, "float"): np.float = float
    if not hasattr(np, "int"): np.int = int
    import sed_eval
    m=sed_eval.sound_event.EventBasedMetrics(CLASSES,t_collar=.2,percentage_of_length=.2,empty_system_output_handling="zero_score")
    for r,p in zip(refs,preds):m.evaluate(r,p)
    res=m.results();overall=res["class_wise_average"]["f_measure"]["f_measure"]
    per={c:res["class_wise"][c]["f_measure"]["f_measure"] for c in CLASSES}
    return float(overall),{k:float(v) for k,v in per.items()}
def dice_score(probs,targets,masks,threshold=.5):
    p=probs>=threshold;y=targets>0.5;m=masks[...,None];inter=(p&y&m).sum();den=((p&m).sum()+(y&m).sum());return float(2*inter/max(1,den))
