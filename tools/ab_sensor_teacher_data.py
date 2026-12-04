"""Execute the registered actual sensor-teacher data extension."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('mode',choices=['aggregate','geometry']);a=p.parse_args();r=read(a.registration);script=Path(r['script']);assert sha256(script)==r['script_sha256'];sys.argv=[str(script),a.mode];runpy.run_path(str(script),run_name='__main__')
