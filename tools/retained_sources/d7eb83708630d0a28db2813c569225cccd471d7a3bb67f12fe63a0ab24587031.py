"""Uninstalled wrapper for explicit bounded A/B online-local jobs."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','run']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.output.resolve();plan=read(root/'plan.json')
 script=Path(plan['gate_script' if a.mode=='gate' else 'worker_script']);assert sha256(script)==plan['script_sha256'][str(script)]
 for path,digest in plan['script_sha256'].items():assert sha256(path)==digest,path
 sys.argv=([str(script),'--checkpoint',plan['pair']['backend'],'--output',str(root/'actual_gpu_gate.json'),'--device','cuda:0'] if a.mode=='gate' else [str(script),'--output',str(root)])
 runpy.run_path(str(script),run_name='__main__')
