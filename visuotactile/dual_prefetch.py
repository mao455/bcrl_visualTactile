"""CPU prefetch without changing sample order, noise, masks or sensor values."""
import torch
from torch.utils.data import Dataset,DataLoader,Sampler
from .dual_data import Pool
from .implicitrdp_fp.data import sample


class FPWindows(Dataset):
    def __init__(self,manifest,base):self.manifest=manifest;self.base=base;self.pool=None;self.cache={}
    def __len__(self):return len(self.base)
    def __getitem__(self,k):
        if self.pool is None:self.pool=Pool(self.manifest)
        i,t=self.base[k]
        if i not in self.cache:self.cache[i]=self.pool.trajectory(i)
        return sample(self.cache[i],t)


class DeckBatches(Sampler):
    def __init__(self,batch):self.batch=batch;self.indices=[]
    def __iter__(self):
        for i in range(0,len(self.indices),self.batch):yield self.indices[i:i+self.batch]
    def __len__(self):return (len(self.indices)+self.batch-1)//self.batch


def loader(manifest,base,batch,workers=2):
    sampler=DeckBatches(batch)
    value=DataLoader(FPWindows(manifest,base),batch_sampler=sampler,num_workers=workers,
        pin_memory=True,persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=2,
        generator=torch.Generator().manual_seed(2701))
    return value,sampler
