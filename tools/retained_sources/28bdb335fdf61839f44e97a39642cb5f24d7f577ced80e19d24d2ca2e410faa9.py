"""Bounded CPU-only, lossless recorder replay; never admits benchmark data."""
import argparse, hashlib, json, os, time
from pathlib import Path
import h5py
import numpy as np
from visuotactile.compact import EpisodeFile, VirtualArray
from visuotactile.recording import CompactEpisodeStream, append_numeric, verify_stream_fields
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--codec',required=True);p.add_argument('--steps',type=int,default=64)
a=p.parse_args();src=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=src/'demonstration/data.h5';numeric=src/'numeric.h5'
protected_before={str(x):sha(x) for x in (source,numeric)}
t=time.perf_counter()
with EpisodeFile(source) as f:
 metadata=json.loads(f.attrs['metadata_json']);name=next(iter(f['episodes']));g=f['episodes'][name];n=min(a.steps,int(g.attrs['length']));arrays={}
 def read(name,obj):
  if isinstance(obj,(h5py.Dataset,VirtualArray)):arrays[name]=obj[:n]
 g.visititems(read)
with h5py.File(numeric,'r') as f:
 numeric_arrays={}
 def read_numeric(name,obj):
  if isinstance(obj,h5py.Dataset):numeric_arrays[name]=obj[:n]
 f['episode'].visititems(read_numeric)
load=time.perf_counter()-t
# All timing excludes source decode and GPU-to-host transfers; it isolates the real writer.
cpu0=time.process_time();t=time.perf_counter()
with h5py.File(out/'numeric.h5','x') as f:
 g=f.create_group('episode')
 for i in range(n):append_numeric(g,{k:v[i:i+1] for k,v in numeric_arrays.items()},i)
numeric_s=time.perf_counter()-t;numeric_cpu=time.process_time()-cpu0
cpu0=time.process_time();t=time.perf_counter()
w=CompactEpisodeStream(out/'demonstration',metadata,name,compression=a.codec)
for i in range(n):w.append({k:v[i] for k,v in arrays.items()})
append_s=time.perf_counter()-t;append_cpu=time.process_time()-cpu0
cpu0=time.process_time();t=time.perf_counter()
w.finish({'benchmark_only':True,'source_prefix_steps':n,'admission':'never'})
finish_s=time.perf_counter()-t;finish_cpu=time.process_time()-cpu0
cpu0=time.process_time();t=time.perf_counter()
fields=verify_stream_fields(out/'demonstration/data.h5')
verify_s=time.perf_counter()-t;verify_cpu=time.process_time()-cpu0
# Independent equal-to-source comparison; verify_stream_fields alone only checks its source digests.
with EpisodeFile(out/'demonstration/data.h5') as f:
 g=f['episodes'][name]
 for k,v in arrays.items():
  if not np.array_equal(g[k][:],v):raise AssertionError('compact mismatch: '+k)
with h5py.File(out/'numeric.h5') as f:
 for k,v in numeric_arrays.items():
  if not np.array_equal(f['episode'][k][:],v):raise AssertionError('numeric mismatch: '+k)
protected_after={str(x):sha(x) for x in (source,numeric)}
if protected_before!=protected_after:raise AssertionError('source changed')
r=dict(verification_implementation='shared_decode_all_source_digests',source=str(src),source_sha256=protected_before,source_preserved=True,steps=n,codec=a.codec,cpu_affinity=sorted(os.sched_getaffinity(0)),threads={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},load_s=load,numeric_s=numeric_s,numeric_cpu_s=numeric_cpu,compact_append_s=append_s,compact_append_cpu_s=append_cpu,finish_s=finish_s,finish_cpu_s=finish_cpu,verify_s=verify_s,verify_cpu_s=verify_cpu,compact_size_bytes=(out/'demonstration/data.h5').stat().st_size,numeric_size_bytes=(out/'numeric.h5').stat().st_size,verified_source_fields=fields,numeric_fields=len(numeric_arrays),all_decoded_fields_equal=True,scope='CPU-only real writer replay of first64 observed transitions, no GPU/Kit or source mutation; excludes preload, GPU-to-host transfer and source comparison; shared machine contention not controlled; no pipeline throughput claim')
(out/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
