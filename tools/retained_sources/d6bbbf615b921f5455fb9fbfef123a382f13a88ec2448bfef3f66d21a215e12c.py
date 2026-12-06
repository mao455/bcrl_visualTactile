"""Verify published hashes and recompute metrics/pairs without raw HDF5 or weights."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from visuotactile.vitac_report import metrics_from_inputs, paired_interval, initial_pair_error
root=Path(__file__).resolve().parent
checks=0
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,relative=line.split('  ',1)
    assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==expected,relative
    checks+=1

def truth(value):return value is True or value=='True'
def local_result(source,stage):
    p=Path(source)
    return root/stage/p.parent.parent.name/p.parent.name

for stage,roles in [('aggregation_development',['first_author10','first_real10','first_latest10','first_latest60','last_author10','last_real10']),('final32',['author10','latest60','B'])]:
    rows=list(csv.DictReader((root/stage/'per_family.csv').open()))
    summary=json.loads((root/stage/'summary.json').read_text())
    for row in rows:
        if not truth(row['software_complete']) or not truth(row['legal']):continue
        p=local_result(row['result_path'],stage)/'metric_inputs.npz'
        with np.load(p) as raw:
            observed=metrics_from_inputs(**{k:raw[k] for k in raw.files})
        for key,value in observed.items():
            expected=row.get(key)
            if isinstance(value,bool):assert truth(expected)==value,(stage,row['family'],key)
            elif value is None:assert expected=='',(stage,row['family'],key)
            else:assert abs(float(expected)-value)<1e-12,(stage,row['family'],key)
    for pair in summary['initial_pairs']:
        if pair['initial_pairing'] is None:continue
        left=local_result(pair['left_result'],stage);right=local_result(pair['right_result'],stage)
        assert initial_pair_error(left,right)==pair['initial_pairing']
    indexed={(x['family'],x['role']):x for x in rows}
    families=list(dict.fromkeys(x['family'] for x in rows))
    for i,left in enumerate(roles):
        for right in roles[i+1:]:
            aligned=[f for f in families if all(truth(indexed[f,r]['software_complete']) and truth(indexed[f,r]['legal']) for r in [left,right])]
            actual=paired_interval([truth(indexed[f,left]['strict_success']) for f in aligned],[truth(indexed[f,right]['strict_success']) for f in aligned])
            assert actual==summary['paired'][left+'-'+right],(stage,left,right)
    print(stage,'numeric metrics, observable pairing and paired intervals verified')
print(checks,'published file SHA256 values verified; no simulation or training invoked')

rows=list(csv.DictReader((root/'final32/per_family.csv').open()))
i={(x['family'],x['role']):x for x in rows};f=list(dict.fromkeys(x['family'] for x in rows))
f=[x for x in f if all(truth(i[x,r]['software_complete']) and truth(i[x,r]['legal']) for r in ['latest60','author10'])]
p=paired_interval([truth(i[x,'latest60']['strict_success']) for x in f],[truth(i[x,'author10']['strict_success']) for x in f])
assert all(json.loads((root/'main_comparison.json').read_text())[k]==v for k,v in p.items())
print('latest60-author10 primary comparison verified')
