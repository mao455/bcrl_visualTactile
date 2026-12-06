import hashlib,json,time,resource
from pathlib import Path
import h5py,numpy as np
from visuotactile.compact import EpisodeFile,VirtualArray
from visuotactile.recording import verify_stream_fields

def original(path):
 with EpisodeFile(path) as f:
  specs=json.loads(f.attrs['source_field_digests_json']);g=f['episodes'][next(iter(f['episodes']))];n=int(g.attrs['length']);actual=[]
  def verify(key,obj):
   if not isinstance(obj,(h5py.Dataset,VirtualArray)):return
   actual.append(key);spec=specs[key]
   if obj.dtype.str!=spec['dtype'] or obj.shape!=(n,*spec['row_shape']):raise ValueError(key)
   digest=hashlib.sha256()
   for start in range(0,n,8):digest.update(np.ascontiguousarray(obj[start:start+8]).tobytes())
   if digest.hexdigest()!=spec['sha256']:raise ValueError(key)
  g.visititems(verify)
  if set(actual)!=set(specs):raise ValueError('fields')
  return len(actual)
p=Path('outputs/visuotactile/run/tight_dagger_matched_20261112_01/round_01/QG01/episodes/dagger_r01_QG01_000/demonstration/data.h5')
def sha():
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
before=sha();results=[]
for name,fn in [('original',original),('shared_decode',verify_stream_fields),('original_repeat',original),('shared_decode_repeat',verify_stream_fields)]:
 t=time.perf_counter();c=time.process_time();fields=fn(p);results.append(dict(implementation=name,wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c,source_fields=fields))
after=sha();assert before==after
out=Path('outputs/visuotactile/run/tight_performance_20261112_01/disposable_io/verify_full.json');out.write_text(json.dumps(dict(source=str(p),source_sha256=before,source_preserved=True,steps=412,compression='gzip4_lossless_v1',cpu_affinity=[8,9],measurements=results,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Complete412step prior successful expert-takeover trajectory, real old verifier versus current production verifier, all184source digests checked, CPU-only and no source mutation'),indent=2)+'\n');print(out)
