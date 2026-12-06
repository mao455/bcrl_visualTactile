"""Exact new project-owner identity; never-started backends only."""
import argparse
from pathlib import Path
import sys
from outputs.diagnostics.tight_paired_dagger_20261122_01 import run_backend_recovery07 as driver


def main():
    if len(sys.argv)>1 and sys.argv[1]=='project':
        return driver.project()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['rear-pair'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--registration',type=Path,default=driver.REGISTRATION)
    args=parser.parse_args()
    driver.rear_pair(args.root,args.registration)


if __name__=='__main__':main()
