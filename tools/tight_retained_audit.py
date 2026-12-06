"""Resolve every retained dataset manifest; report unavailable historical sources."""
import json
from collections import Counter
from pathlib import Path
from visuotactile.dual_data import ROOT,path,sha256


def audit():
    catalog=json.loads((ROOT/'data/retained_catalog.json').read_text())
    manifests=0;references=0;available=set();missing={};splits=Counter();retired=0
    for relative,row in catalog['files'].items():
        file=ROOT/relative
        if not file.is_file() or file.stat().st_size!=row['size']:raise ValueError('Retained file missing/changed: '+relative)
        if file.suffix!='.json':continue
        try:data=json.loads(file.read_text())
        except (ValueError,UnicodeError):continue
        if not isinstance(data,dict) or not isinstance(data.get('entries'),dict):continue
        manifests+=1
        for split,ids in data.get('splits',{}).items():
            if isinstance(ids,list):splits[split]+=len(ids)
        for identity,entry in data['entries'].items():
            if not isinstance(entry,dict) or not isinstance(entry.get('path'),str):continue
            references+=1;source=path(entry['path'])
            if source.is_file():available.add(str(source))
            else:
                old=Path(entry['path']);origin=Path(catalog.get('origin_root',str(ROOT)))
                key=str(old.relative_to(origin)) if old.is_absolute() and old.is_relative_to(origin) else str(old)
                generated=catalog.get('retired_generated_references',{}).get(key)
                if generated:
                    if not path(generated['raw_source']).is_file():raise ValueError('Missing source for retired cache')
                    retired+=1
                else:missing.setdefault(entry['path'],[]).append(dict(manifest=relative,identity=identity))
    return dict(retained_files=len(catalog['files']),manifests=manifests,source_references=references,
                distinct_available_sources=len(available),retired_generated_references=retired,historical_split_references=dict(splits),
                missing_historical_sources=missing,
                note='Historical cohorts remain separate; repeated references are not independent trajectories.')

if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
