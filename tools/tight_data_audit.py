"""Read the raw sources, verify masks and print supervision evidence."""
import argparse,json
from visuotactile.dual_data import Pool,import_current,supervision_audit,CURRENT

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--manifest',default=CURRENT)
    p.add_argument('--import-current',action='store_true');p.add_argument('--hash',action='store_true');a=p.parse_args()
    if a.import_current:import_current(destination=a.manifest)
    print(json.dumps(supervision_audit(Pool(a.manifest),hash_sources=a.hash),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
