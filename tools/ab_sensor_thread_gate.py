"""Execute the registered isolated scheduling gate through the unified owner."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();reg=read(a.output/'registration.json');script=Path(reg['gate_script']);assert sha256(script)==reg['gate_script_sha256'];sys.argv=[str(script),'--output',str(a.output)];runpy.run_path(str(script),run_name='__main__')
