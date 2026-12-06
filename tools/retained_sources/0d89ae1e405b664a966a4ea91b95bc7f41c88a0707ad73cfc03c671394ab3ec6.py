"""AUDIT prototype: lossless chunk zstd + byte shuffle, bounded regular-file leases.
No production imports, model forwards, cache deletion, monkeypatches or integration.
Only caller-owned archive/scratch paths; source is always left in place.
"""
import contextlib,hashlib,json,os,struct,time
from pathlib import Path
import numpy as np
import zstandard as z
MAGIC=b'PTZSHUF1';CHUNK=1024*1024

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
 return h.hexdigest()
def shuffle(b):
 n=len(b)//2*2
 return np.frombuffer(b[:n],np.uint8).reshape(-1,2).T.copy().tobytes()+b[n:]
def unshuffle(b):
 n=len(b)//2*2
 return np.frombuffer(b[:n],np.uint8).reshape(2,-1).T.copy().tobytes()+b[n:]
def pack(source,archive,*,level=3):
 source=Path(source);archive=Path(archive)
 if source.resolve()==archive.resolve():raise ValueError('Source must remain immutable')
 before=source.stat();meta=dict(version='byteexact_pt_zstd_shuffle_v1',size=before.st_size,sha256=sha(source),chunk_bytes=CHUNK,level=level,transform='u16_byte_shuffle_per_chunk',threads=0)
 header=json.dumps(meta,sort_keys=True).encode();tmp=archive.with_name(archive.name+'.pending')
 if archive.exists():raise FileExistsError(archive)
 try:
  with source.open('rb') as src,tmp.open('xb') as dst:
   dst.write(MAGIC);dst.write(struct.pack('<I',len(header)));dst.write(header)
   for b in iter(lambda:src.read(CHUNK),b''):
    compressed=z.ZstdCompressor(level=level,threads=0).compress(shuffle(b));dst.write(struct.pack('<II',len(b),len(compressed)));dst.write(compressed)
   dst.flush();os.fsync(dst.fileno())
  after=source.stat()
  if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):raise ValueError('Source changed during archival')
  # Caller should separately verify full decompress before any later retention decision.
  if archive.exists():raise FileExistsError(archive)
  os.link(tmp,archive);tmp.unlink();return meta
 except BaseException:
  if tmp.exists():tmp.unlink()
  raise

def metadata(archive):
 with Path(archive).open('rb') as f:
  if f.read(8)!=MAGIC:raise ValueError('Wrong archive magic')
  n=struct.unpack('<I',f.read(4))[0]
  if n>16384:raise ValueError('Unbounded metadata')
  m=json.loads(f.read(n))
  if m['chunk_bytes']!=CHUNK or m['version']!='byteexact_pt_zstd_shuffle_v1' or m['size']<0:raise ValueError('Wrong archive contract')
  return m

def unpack(archive,destination,*,maximum_bytes):
 archive=Path(archive);destination=Path(destination);m=metadata(archive)
 if m['size']>maximum_bytes:raise ValueError('Episode exceeds explicit scratch cap')
 if destination.exists():raise FileExistsError(destination)
 h=hashlib.sha256();written=0
 try:
  with archive.open('rb') as src,destination.open('xb') as dst:
   src.read(8);n=struct.unpack('<I',src.read(4))[0];src.read(n)
   while True:
    sizes=src.read(8)
    if not sizes:break
    if len(sizes)!=8:raise ValueError('Truncated chunk header')
    raw_size,compressed_size=struct.unpack('<II',sizes)
    if not 0<raw_size<=CHUNK or compressed_size>2*CHUNK:raise ValueError('Chunk size exceeds bound')
    c=src.read(compressed_size)
    if len(c)!=compressed_size:raise ValueError('Truncated compressed data')
    b=unshuffle(z.ZstdDecompressor().decompress(c,max_output_size=raw_size))
    if len(b)!=raw_size or written+len(b)>m['size']:raise ValueError('Decompressed size differs')
    written+=len(b);h.update(b);dst.write(b)
   if written!=m['size'] or h.hexdigest()!=m['sha256']:raise ValueError('Original serialized bytes SHA mismatch')
   dst.flush();os.fsync(dst.fileno())
  return m
 except BaseException:
  if destination.exists():destination.unlink()
  raise

class EpisodeScratch:
 """At most cap_bytes of live leased regular files; no eviction of live mmap.

 Caller releases CPU tensors/mappings before lease exit. Would require an
 independently reviewed loader wrapper; this class never patches production.
 """
 def __init__(self,directory,*,cap_bytes=4*1024**3):
  if not 0<cap_bytes<=4*1024**3:raise ValueError('Explicit scratch cap up to4GiB')
  self.directory=Path(directory);self.directory.mkdir(exist_ok=False);self.cap_bytes=cap_bytes;self.live={};self.bytes=0;self.peak_bytes=0
 @contextlib.contextmanager
 def lease(self,archive):
  archive=Path(archive).resolve();key=str(archive);m=metadata(archive)
  if key in self.live:
   row=self.live[key];row['references']+=1
  else:
   if self.bytes+m['size']>self.cap_bytes:raise ValueError('Current B2 live episodes exceed scratch cap; do not alter sampling')
   path=self.directory/(hashlib.sha256(key.encode()).hexdigest()+'.pt')
   unpack(archive,path,maximum_bytes=self.cap_bytes-self.bytes)
   row=dict(path=path,bytes=m['size'],references=1);self.live[key]=row;self.bytes+=m['size'];self.peak_bytes=max(self.peak_bytes,self.bytes)
  try:yield row['path']
  finally:
   row['references']-=1
   if not row['references']:
    # Caller must have released mmap first; POSIX may retain blocks otherwise.
    row['path'].unlink();self.bytes-=row['bytes'];del self.live[key]
