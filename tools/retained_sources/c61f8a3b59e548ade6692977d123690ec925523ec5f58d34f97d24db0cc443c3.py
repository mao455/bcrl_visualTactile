import hashlib,json,time,sys
import h5py,numpy as np
from visuotactile.compact import EpisodeFile,VirtualArray,IMAGE_FIELDS
from visuotactile.recording import verify_stream_fields

def verify_fast(path):
 with EpisodeFile(path) as f:
  specs=json.loads(f.attrs['source_field_digests_json']);g=f['episodes'][next(iter(f['episodes']))];n=int(g.attrs['length']);actual=[]
  def verify(key,obj):
   if not isinstance(obj,(h5py.Dataset,VirtualArray)):return
   actual.append(key);spec=specs[key]
   if obj.dtype.str!=spec['dtype'] or obj.shape!=(n,*spec['row_shape']):raise ValueError('shape '+key)
   if isinstance(obj,VirtualArray):return
   digest=hashlib.sha256()
   for start in range(0,n,8):digest.update(np.ascontiguousarray(obj[start:start+8]).tobytes())
   if digest.hexdigest()!=spec['sha256']:raise ValueError('content '+key)
  g.visititems(verify)
  if set(actual)!=set(specs):raise ValueError('fields')
  digests={k:hashlib.sha256() for k in IMAGE_FIELDS};fg=g.g['frames'];post=fg['post_index'][:]
  for start in range(0,n,8):
   pre_ids=np.arange(start,min(n,start+8));post_ids=post[pre_ids];unique=np.unique(np.concatenate((pre_ids,post_ids[post_ids>=0])))
   sel=slice(int(unique[0]),int(unique[-1])+1) if len(unique)==1 or np.all(np.diff(unique)==1) else unique
   rgb=fg['rgb_u8'][sel];depth=fg['depth_m'][sel];valid=fg['depth_valid'][sel]
   images=np.empty((len(rgb),*VirtualArray(g.g,'obs/image').shape[1:]),np.float32);np.divide(rgb,np.float32(255),out=images[:,:,:3],dtype=np.float32);images[:,:,3:]=depth
   pre=np.searchsorted(unique,pre_ids);ok=post_ids>=0;pi=np.searchsorted(unique,post_ids[ok]);post_images=np.zeros((len(pre),*images.shape[1:]),images.dtype);post_images[ok]=images[pi];post_valid=np.zeros((len(pre),*valid.shape[1:]),valid.dtype);post_valid[ok]=valid[pi]
   values={'obs/image':images[pre],'obs/depth_m':depth[pre],'obs/depth_valid':valid[pre],'transition/observation_after/image':post_images,'transition/observation_after/depth_valid':post_valid}
   for key,value in values.items():digests[key].update(np.ascontiguousarray(value).tobytes())
  for k,v in digests.items():
   if v.hexdigest()!=specs[k]['sha256']:raise ValueError('content '+k)
  return len(actual)
if __name__=='__main__':
 results=[]
 for path in sys.argv[1:]:
  row={'path':path}
  for name,fn in [('original',verify_stream_fields),('candidate',verify_fast),('original_repeat',verify_stream_fields),('candidate_repeat',verify_fast)]:
   t=time.perf_counter();c=time.process_time();fields=fn(path);row[name]={'wall_s':time.perf_counter()-t,'cpu_s':time.process_time()-c,'verified_fields':fields}
  results.append(row)
 print(json.dumps(results,indent=2))
