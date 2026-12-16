from collections import OrderedDict
from pathlib import Path
import pandas as pd
import torch

class VaaniSED(torch.utils.data.Dataset):
    def __init__(self,base,split,limit=None):
        self.base=Path(base); ids=pd.read_csv(self.base/"splits"/(split+".csv")); idx=pd.read_parquet(self.base/"features"/"_index.parquet")
        self.rows=ids.merge(idx,on="clip_id",how="left").to_dict("records");self.rows=self.rows[:limit] if limit else self.rows;self.cache=OrderedDict()
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];sh=r["feature_shard"]
        if sh not in self.cache:
            self.cache[sh]=torch.load(self.base/"features"/(sh+".pt"));self.cache.move_to_end(sh)
            # The complete Gold feature cache is ~724 MB; retaining all 62
            # shards prevents random-split access from repeatedly reloading.
            if len(self.cache)>64:self.cache.popitem(last=False)
        z=self.cache[sh][int(r["feature_row"])]
        mask=torch.arange(500)<z["valid"]
        return z["x"].float().unsqueeze(0),z["y"].float(),mask,z["clip_id"]
