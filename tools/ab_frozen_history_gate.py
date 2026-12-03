"""Registered real GPU check of frozen local-history reuse, no physical rollouts."""
import argparse,importlib.util
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();registration=read(a.output/'registration.json')
 for path,digest in registration['source_sha256'].items():assert sha256(path)==digest,path
 for path,digest in registration['staged_history_sources_sha256'].items():assert sha256(path)==digest,path
 script=ROOT/'staging/frozen_history/check_window.py';assert sha256(script)==registration['gate_script_sha256']
 spec=importlib.util.spec_from_file_location('frozen_history_real_gpu_gate',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.run('cuda:0',a.output)
if __name__=='__main__':main()
