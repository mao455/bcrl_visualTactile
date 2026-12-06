import gc,io,random,tempfile,unittest
from pathlib import Path
import numpy as np,torch,zstandard
from archive import pack,unpack,sha,EpisodeScratch,shuffle,unshuffle
class Exact(unittest.TestCase):
 def test_byteexact_original_file_and_tensors_rng(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);source=p/'sample.pt';values=torch.tensor([0x7e01,0x8000,0x0000,0x7c00,0xfc00],dtype=torch.uint16).view(torch.float16)
   original=dict(patches=values.repeat(512).reshape(512,5),depth=torch.arange(77).float(),camera_time=torch.arange(9,dtype=torch.float64),camera_valid=torch.ones(9,dtype=torch.bool));torch.save(original,source)
   rng=torch.get_rng_state().clone();nrng=np.random.get_state();prng=random.getstate();before=source.read_bytes();pack(source,p/'archive.zst');unpack(p/'archive.zst',p/'restored.pt',maximum_bytes=100000)
   self.assertEqual(before,(p/'restored.pt').read_bytes());restored=torch.load(p/'restored.pt',mmap=True,map_location='cpu',weights_only=False)
   for k in original:self.assertTrue(torch.equal(original[k].contiguous().view(torch.uint8),restored[k].contiguous().view(torch.uint8)))
   self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(prng,random.getstate());self.assertTrue(np.array_equal(nrng[1],np.random.get_state()[1]));self.assertEqual(before,source.read_bytes())
 def test_bounded_live_leases_referencecount_and_corruption(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'a.pt').write_bytes(bytes(range(256))*5000);(p/'b.pt').write_bytes(b'x'*900000);pack(p/'a.pt',p/'a.zst');pack(p/'b.pt',p/'b.zst');cache=EpisodeScratch(p/'scratch',cap_bytes=1400000)
   with cache.lease(p/'a.zst') as a:
    with cache.lease(p/'a.zst') as same:self.assertEqual(a,same);self.assertEqual(cache.bytes,1280000)
    with self.assertRaises(ValueError):
     with cache.lease(p/'b.zst'):pass
   self.assertEqual(cache.bytes,0);self.assertFalse(a.exists());self.assertLessEqual(cache.peak_bytes,cache.cap_bytes)
   data=(p/'a.zst').read_bytes();(p/'bad.zst').write_bytes(data[:-5])
   with self.assertRaises((ValueError,zstandard.ZstdError)):unpack(p/'bad.zst',p/'bad.pt',maximum_bytes=1400000)
   self.assertFalse((p/'bad.pt').exists())
 def test_shuffle_odd_bytes_and_exclusive_destinations(self):
  for n in [0,1,3,99,1024]:
   b=bytes(range(100))* (n//100)+bytes(range(n%100));self.assertEqual(unshuffle(shuffle(b)),b)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'a').write_bytes(b'x'*33);pack(p/'a',p/'z')
   with self.assertRaises(FileExistsError):pack(p/'a',p/'z')
   with self.assertRaises(ValueError):unpack(p/'z',p/'x',maximum_bytes=32)
if __name__=='__main__':unittest.main()
