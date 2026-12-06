"""One read-only mmap metadata + bounded24frame sample, no full compression."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import io,json,time,hashlib
from pathlib import Path
import numpy as np,torch,zstandard as z
ROOT=Path('/home/CNS2025331827/docs/bc+rl_RSS');A=ROOT/'outputs/diagnostics/tight_paired_dagger_20261122_01/lossless_cache_prototype';torch.set_num_threads(2)
index=ROOT/'outputs/visuotactile/run/tight_paired_dagger_20261122_01/shared_demo_preparation/A/cache_index.json';info=json.loads(index.read_text());entry=info['entries']['full_s28910000_attempt00'];path=Path(entry['path']);saved=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
metadata={k:dict(shape=list(v.shape),dtype=str(v.dtype),bytes=v.numel()*v.element_size()) for k,v in saved.items() if torch.is_tensor(v)}
count=len(saved['patches']);ticks=sorted(set(list(range(8))+list(range(count//2,count//2+8))+list(range(count-8,count))))
sample={k:v[ticks].clone() if torch.is_tensor(v) and v.ndim and len(v)==count else v for k,v in saved.items()}
b=io.BytesIO();torch.save(sample,b);raw=b.getvalue();(A/'sample.pt').write_bytes(raw)
results=[]
for level in [1,3,6]:
 start=time.perf_counter();compressed=z.ZstdCompressor(level=level,threads=0).compress(raw);cs=time.perf_counter()-start;start=time.perf_counter();back=z.ZstdDecompressor().decompress(compressed);ds=time.perf_counter()-start
 assert back==raw
 results.append(dict(transform='original_pt_bytes',level=level,original_bytes=len(raw),compressed_bytes=len(compressed),ratio=len(compressed)/len(raw),saved_fraction=1-len(compressed)/len(raw),compress_seconds=cs,decompress_seconds=ds))
# Diagnostic invertible layout transforms only on sample patch payload, not a deploy format.
p=sample['patches'].numpy().view(np.uint16);r=p.tobytes();transforms={'original_tensor_bytes':r,'byte_shuffle':np.frombuffer(r,np.uint8).reshape(-1,2).T.copy().tobytes()}
delta=p.copy();delta[1:]^=p[:-1];dr=delta.tobytes();transforms['temporal_xor_byte_shuffle']=np.frombuffer(dr,np.uint8).reshape(-1,2).T.copy().tobytes()
for name,data in transforms.items():
 start=time.perf_counter();c=z.ZstdCompressor(level=3,threads=0).compress(data);cs=time.perf_counter()-start
 results.append(dict(transform=name,level=3,original_bytes=len(data),compressed_bytes=len(c),ratio=len(c)/len(data),saved_fraction=1-len(c)/len(data),compress_seconds=cs))
report=dict(path=str(path),source_stat=dict(bytes=path.stat().st_size,links=path.stat().st_nlink),source_cache_sha256=entry['sha256'],metadata=metadata,ticks=ticks,sample_sha256=hashlib.sha256(raw).hexdigest(),samples=results,scope='24selectedframes of ONE440tick shared full expert episode, NOT own correction population; no full cache compressed; sample selection fixed before ratios. GPU/Kit0.')
(A/'sample_compression.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
