"""Build label-blind candidate pool and CEV cache requests after Span inference."""
import argparse,json
from pathlib import Path
from .prepare import read_csv
from .inference_data import old_pool
from ensemble.meta.common import jsonl,write_json

def sources(root,config_path='ensemble/neural_router/inference.yaml'):
 settings=__import__('yaml').safe_load(Path(config_path).read_text())
 rows=read_csv(settings['input'])
 experts={name:{x['chat_id']:x for x in read_csv(path)} for name,path in settings['experts'].items()}
 ids={r['chat_id'] for r in rows}
 for name,values in experts.items():
  assert set(values)==ids and len(values)==len(rows)
  assert all(values[r['chat_id']]['vertical']==r['vertical'] for r in rows)
 return rows,experts

CEV='ensemble/neural_router/deployment/cev_cache.jsonl'

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='ensemble/neural_router/deployment');p.add_argument('--sources-config',default='ensemble/neural_router/inference.yaml');p.add_argument('--span',default='ensemble/neural_router/deployment/span_test/predictions.jsonl');a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True);rows,experts=sources(root,a.sources_config);spans={r['chat_id']:r for r in jsonl(a.span)};assert set(spans)=={r['chat_id'] for r in rows};pool=old_pool(rows,experts,spans);cev={(r['chat_id'],r['candidate']):r for r in (jsonl(root/'cev_cache.jsonl') if (root/'cev_cache.jsonl').exists() else [])};missing=[];known=[]
 with open(root/'teacher_candidates.jsonl','w') as f:
  for r in rows:
   id=r['chat_id'];f.write(json.dumps(dict(chat_id=id,candidates=pool[id]),ensure_ascii=False)+'\n');unknown=[]
   for c in pool[id]:
    if (id,c) in cev:known.append(cev[(id,c)])
    else:unknown.append(c)
   if unknown:missing.append(dict(chat_id=id,vertical=r['vertical'],payload=json.loads(r['payload']),candidates=unknown))
 for name,data in [('cev_existing.jsonl',known),('cev_missing_rows.jsonl',missing)]:
  with open(root/name,'w') as f:
   for r in data:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 write_json(root/'input_summary.json',dict(dialogues=len(rows),old_pairs=sum(map(len,pool.values())),cev_reused=len(known),cev_missing=sum(len(r['candidates']) for r in missing),new_dpo_pairs=sum(len(set([experts[n][r['chat_id']]['prediction'] for n in experts])-set(pool[r['chat_id']])) for r in rows)))
 print(json.load(open(root/'input_summary.json')))
if __name__=='__main__':main()
