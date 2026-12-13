import argparse
import csv
import io
import hashlib
import json
from pathlib import Path
import zipfile
import math
from collections import defaultdict
import pandas as pd
from .common import config, digest, jsonl, write_json
from .features import make_features


def prepare(cfg, pool_name="top10"):
    top_k = 3 if pool_name == "top3" else 10
    with zipfile.ZipFile(cfg['archive']) as archive:
        manifest=json.loads(archive.read('manifest.json'))
        for name, expected in manifest.items():
            raw=archive.read(name)
            if len(raw)!=expected['bytes'] or hashlib.sha256(raw).hexdigest()!=expected['sha256']:
                raise ValueError(f'Archive integrity check failed: {name}')
        raw=Path(cfg['validation']).read_bytes()
        if archive.read('val.csv')!=raw: raise ValueError('Archive validation differs from supplied validation')
        rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        sources={name:list(csv.DictReader(io.StringIO(archive.read(path).decode('utf-8-sig')))) for name,path in cfg['qwen_files'].items()}
        spans=[json.loads(line) for line in archive.read(cfg['span_file']).decode().splitlines() if line.strip()]
    ids=[r['chat_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate validation chat_id')
    if any(len(source)!=len(rows) for source in [*sources.values(),spans]): raise ValueError('Source length mismatch')
    cev=defaultdict(dict)
    for r in jsonl(cfg['cev_scores']):
        if r['chat_id'] not in ids or not math.isfinite(r['logit']): raise ValueError('Unexpected CEV ID/logit')
        if r['candidate'] in cev[r['chat_id']]: raise ValueError('Duplicate CEV pair')
        cev[r['chat_id']][r['candidate']]=float(r['logit'])
    if set(cev)!=set(ids): raise ValueError('Missing CEV dialogues')
    pairs=[]; documents=[]; schema=None
    for index,row in enumerate(rows):
        vertical=row['vertical']; payload=json.loads(row['payload']); chat_id=row['chat_id']
        if vertical not in cfg['verticals']: raise ValueError('Unknown vertical')
        qwen={name:records[index] for name,records in sources.items()}; span=spans[index]
        for source in [*qwen.values(),span]:
            if str(source['row_index'])!=str(index) or source['chat_id']!=chat_id or source['vertical']!=vertical:
                raise ValueError('Source identity/row alignment mismatch')
        # Labels cannot affect pool construction or feature calculation.
        candidates=list(dict.fromkeys([*(r['prediction'] for r in qwen.values()),*(c['text'] for c in span['candidates'][:top_k]),cfg['none_candidate']]))
        if any(not isinstance(c,str) or not c for c in candidates): raise ValueError('Invalid candidate string')
        document=dict(chat_id=chat_id,vertical=vertical,target=row['target'],
                      payload_hash=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                      candidates=candidates,qwen={k:v['prediction'] for k,v in qwen.items()},span_prediction=span['prediction'])
        documents.append(document)
        for candidate in candidates:
            f=make_features(vertical,payload,candidate,candidates,qwen,span,cev[chat_id])
            current=dict(dependencies=f.dependencies,categorical=f.categorical)
            if schema is None: schema=current
            if current!=schema: raise ValueError('Inconsistent feature schema')
            pairs.append(dict(chat_id=chat_id,vertical_label=vertical,candidate=candidate,label=int(candidate==row['target']),**f.values))
    directory=Path(cfg['prepared_dir'])/pool_name; directory.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(pairs); frame.to_pickle(directory/'pairs.pkl')
    with (directory/'documents.jsonl').open('w',encoding='utf-8') as f:
        for r in documents: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_json(directory/'feature_schema.json',schema)
    stats=dict(pool=pool_name,dialogues=len(rows),pairs=len(pairs),features=len(schema['dependencies']),
               cev_pairs=int(frame['cev_available'].sum()),cev_coverage=float(frame['cev_available'].mean()),
               oracle_recall=sum(d['target'] in d['candidates'] for d in documents)/len(documents),
               positive_oracle_recall=sum(d['target']!='NONE' and d['target'] in d['candidates'] for d in documents)/sum(d['target']!='NONE' for d in documents),
               unextractable_targets=[d['chat_id'] for d in documents if d['target'] not in d['candidates']],
               sources={k:dict(path=cfg[k],sha256=digest(cfg[k])) for k in ['archive','validation','cev_scores']})
    write_json(directory/'stats.json',stats)
    return stats


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='ensemble/meta/config.yaml'); a=p.parse_args()
    cfg=config(a.config)
    print(json.dumps({pool:prepare(cfg,pool) for pool in ['top3','top10']},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
