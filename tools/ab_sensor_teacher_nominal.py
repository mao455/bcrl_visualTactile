"""Extend the matched nominal cache using a registered verified worker."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();reg=read(a.root/'registration.json');script=Path(reg['nominal_script']);assert sha256(script)==reg['nominal_script_sha256'];sys.argv=[str(script),'--root',str(a.root),'--role',a.role];runpy.run_path(str(script),run_name='__main__')
