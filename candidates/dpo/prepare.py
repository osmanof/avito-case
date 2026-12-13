"""Prepare clean train inputs and candidate proposals; no model training, no val/test reads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from audit import ROOT,audit_rows,read_train,dump_jsonl
from negative_candidates import proposals,negative_type


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT/'data/train.csv')
    p.add_argument('--output-dir',type=Path,default=ROOT/'candidates/dpo/artifacts/mining')
    p.add_argument('--predictions',type=Path,help='CSV produced by generate_train.py (stable prompt_id as chat_id)')
    p.add_argument('--max-negatives',type=int,default=16)
    p.add_argument('--selection',type=Path,help='JSON list of audited prompt IDs; train only')
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    if a.max_negatives<1:p.error('--max-negatives must be positive')
    rows=read_train(a.input);summary,*_,eligible=audit_rows(rows)
    selection_sha=None
    if a.selection:
        ids=json.loads(a.selection.read_text());selected=set(ids)
        if len(selected)!=len(ids) or not selected<=set(r['prompt_id'] for r in eligible):raise ValueError('Invalid train selection')
        eligible=[r for r in eligible if r['prompt_id'] in selected]
        selection_sha=hashlib.sha256(a.selection.read_bytes()).hexdigest()
    generated={};all_predictions={};unterminated=0
    if a.predictions:
        with a.predictions.open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
        if len(records)!=len(eligible):raise ValueError('Natural prediction count mismatch')
        for row,record in zip(eligible,records):
            if record['chat_id']!=row['prompt_id'] or record['vertical']!=row['vertical']:raise ValueError('Natural predictions not aligned to audited train')
            all_predictions[row['prompt_id']]=record['prediction']
            if record.get('terminated','').lower()!='true':unterminated+=1;continue
            generated[row['prompt_id']]=record['prediction']
    def write_clean(path,subset):
      with path.open('w',encoding='utf-8',newline='') as f:
        fields=['chat_id','vertical','payload','target','source_row_index','source_chat_id','dialogue_id']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in subset:
            w.writerow(dict(chat_id=row['prompt_id'],vertical=row['vertical'],payload=json.dumps(row['payload'],ensure_ascii=False),
                            target=row['target'],source_row_index=row['row_index'],source_chat_id=row['chat_id'],dialogue_id=row['dialogue_id']))
    clean=a.output_dir/'eligible_train.csv';write_clean(clean,eligible)
    details=[];scoring=[];score_rows=[]
    for index,row in enumerate(eligible):
        candidate=proposals(row,generated.get(row['prompt_id']),a.max_negatives)
        for n in candidate['negatives']:n['negative_type']=negative_type(row['target'],n)
        details.append(dict(row_index=index,prompt_id=row['prompt_id'],source_row_index=row['row_index'],source_chat_id=row['chat_id'],
                            vertical=row['vertical'],dialogue_id=row['dialogue_id'],**candidate))
        if candidate['negatives']:
            texts=[row['target']]+[n['text'] for n in candidate['negatives']]
            if 'NONE' not in texts:texts.append('NONE')
            scoring.append(dict(chat_id=row['prompt_id'],candidates=texts));score_rows.append(row)
    dump_jsonl(a.output_dir/'candidate_metadata.jsonl',details)
    dump_jsonl(a.output_dir/'train_candidates.jsonl',scoring)
    write_clean(a.output_dir/'scoring_train.csv',score_rows)
    meta=dict(source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),source='train.csv ONLY',
              clean_train_sha256=hashlib.sha256(clean.read_bytes()).hexdigest(),eligible_rows=len(eligible),
              candidates=sum(len(r['candidates']) for r in scoring),natural_predictions_provided=bool(a.predictions),
              terminated_natural_predictions=len(generated),natural_wrong_predictions=sum(generated.get(r['prompt_id'],r['target'])!=r['target'] for r in eligible),
              prompts_with_heuristic_negatives=sum(bool(r['negatives']) for r in details),training_started=False)
    meta['scoring_prompts']=len(score_rows)
    meta['selection_sha256']=selection_sha
    meta['all_natural_wrong_predictions']=sum(all_predictions.get(r['prompt_id'],r['target'])!=r['target'] for r in eligible)
    meta['unterminated_natural_predictions']=unterminated
    if not a.predictions:
        for field in ('terminated_natural_predictions','natural_wrong_predictions','all_natural_wrong_predictions','unterminated_natural_predictions'):meta[field]=None
    (a.output_dir/'preparation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
