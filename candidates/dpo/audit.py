"""Read-only train audit. Conversation groups ignore chat_id and JSON serialization."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
VERTICALS=('Goods','Realty','Services','Transport')


def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read_train(path):
    with Path(path).open(encoding='utf-8',newline='') as f:
        result=[]
        for i,row in enumerate(csv.DictReader(f)):
            if row['vertical'] not in VERTICALS or not isinstance(row.get('target'),str) or not row['target']:raise ValueError(f'Invalid train row {i}')
            payload=json.loads(row['payload'])
            if not isinstance(payload,list) or not all(type(m.get('side')) is bool and isinstance(m.get('text'),str) for m in payload):raise ValueError(f'Invalid payload at {i}')
            row=dict(row,payload=payload,row_index=i)
            row['dialogue_id']=digest([(m['side'],m['text']) for m in payload])
            row['prompt_id']=digest([row['vertical'],[(m['side'],m['text']) for m in payload]])
            result.append(row)
    if not result:raise ValueError('Empty training data')
    return result


def audit_rows(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['dialogue_id']].append(r)
    duplicates=[];conflicts=[];defects=[];excluded={};seen=set();eligible=[]
    conflicting={key for key,rs in groups.items() if len({r['target'] for r in rs})>1}
    defective={r['dialogue_id'] for r in rows if r['target']!='NONE' and not any(r['target'] in m['text'] for m in r['payload'])}
    for key,rs in groups.items():
        if len(rs)>1:
            entry=dict(dialogue_id=key,rows=[r['row_index'] for r in rs],chat_ids=[r['chat_id'] for r in rs],
                       targets=dict(Counter(r['target'] for r in rs)),verticals=dict(Counter(r['vertical'] for r in rs)),
                       conflicting=key in conflicting)
            duplicates.append(entry)
            if key in conflicting:conflicts.append(entry)
    for r in rows:
        if r['target']!='NONE' and not any(r['target'] in m['text'] for m in r['payload']):
            defects.append(dict(row_index=r['row_index'],chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],dialogue_id=r['dialogue_id']))
        reason=('contradictory_dialogue_group' if r['dialogue_id'] in conflicting else
                'defective_dialogue_group' if r['dialogue_id'] in defective else
                'duplicate_prompt' if r['prompt_id'] in seen else None)
        if reason:excluded[r['row_index']]=reason
        else:eligible.append(r);seen.add(r['prompt_id'])
    summary=dict(total_rows=len(rows),unique_dialogues=len(groups),unique_sft_inputs=len({r['prompt_id'] for r in rows}),
                 duplicate_dialogue_groups=len(duplicates),rows_in_duplicate_groups=sum(len(g['rows']) for g in duplicates),
                 extra_duplicate_rows=sum(len(g['rows'])-1 for g in duplicates),contradictory_groups=len(conflicts),
                 rows_in_contradictory_groups=sum(len(g['rows']) for g in conflicts),defective_positive_rows=len(defects),
                 defective_dialogue_groups=len(defective),eligible_unique_prompts=len(eligible),exclusion_reasons=dict(Counter(excluded.values())),
                 original_verticals=dict(Counter(r['vertical'] for r in rows)),eligible_verticals=dict(Counter(r['vertical'] for r in eligible)),
                 targets_by_vertical={v:dict(total=sum(r['vertical']==v for r in rows),positive=sum(r['vertical']==v and r['target']!='NONE' for r in rows),
                                                none=sum(r['vertical']==v and r['target']=='NONE' for r in rows)) for v in VERTICALS},
                 target_edge_whitespace=sum(r['target']!=r['target'].strip() for r in rows),
                 definition='Exact ordered (side,text) messages; chat_id and vertical ignored for dialogue conflicts. Full SFT prompt dedup also includes vertical. No text normalization; only train.csv read.')
    return summary,duplicates,conflicts,defects,excluded,eligible


def dump_jsonl(path,records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT/'data/train.csv');p.add_argument('--output-dir',type=Path,default=ROOT/'candidates/dpo/artifacts/audit')
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(a.input.read_bytes()).hexdigest();rows=read_train(a.input)
    summary,duplicates,conflicts,defects,excluded,eligible=audit_rows(rows)
    summary['source_sha256']=sha
    (a.output_dir/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    for name,data in [('duplicate_groups',duplicates),('contradictory_groups',conflicts),('defective_targets',defects),
                      ('exclusions',[dict(row_index=i,reason=reason) for i,reason in excluded.items()]),('eligible_train',eligible)]:dump_jsonl(a.output_dir/(name+'.jsonl'),data)
    assert hashlib.sha256(a.input.read_bytes()).hexdigest()==sha
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
