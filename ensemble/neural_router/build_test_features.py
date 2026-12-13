"""Build final features from frozen test artifacts without reading target labels."""
import argparse,json
from pathlib import Path
import numpy as np
from ensemble.meta.common import config,jsonl,write_json
from .deployment_inputs import sources
from .inference_data import build,teacher_frame_from_scores,old_pool

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='ensemble/neural_router/deployment');p.add_argument('--sources-config',default='ensemble/neural_router/inference.yaml');p.add_argument('--config',default='ensemble/neural_router/config.yaml');a=p.parse_args();settings=config(a.config)
 root=Path(a.root);rows,experts=sources(root,a.sources_config);assert all('target' not in r for r in rows);spans={r['chat_id']:r for r in jsonl(root/'span_test/predictions.jsonl')};records=jsonl(root/'teacher_test/qwen_teacher_forced_val_scores.jsonl');pool=old_pool(rows,experts,spans)
 assert {r['chat_id'] for r in records}=={r['chat_id'] for r in rows} and len(records)==len(rows)
 for r in records:assert [c['text'] for c in r['candidates']]==pool[r['chat_id']]
 teacher,schema=teacher_frame_from_scores(rows,experts,spans,records);cev={}
 for path in [root/'cev_existing.jsonl',root/'cev_filled.jsonl']:
  for r in jsonl(path):
   key=(r['chat_id'],r['candidate']);assert key not in cev and np.isfinite(r['logit']);cev[key]=r['logit']
 assert set(cev)=={(id,c) for id,cs in pool.items() for c in cs}
 frame,documents=build(rows,experts,spans,cev,teacher,schema);expected=json.load(open(Path(settings['output_dir'])/'schema.json'))
 assert set(frame)==set(expected['dependencies'])|{'chat_id','vertical_label','candidate','label'}
 assert frame['label'].isna().all() and all(d['target'] is None for d in documents)
 frame.to_pickle(root/'test_pairs.pkl')
 with open(root/'test_documents.jsonl','w') as f:
  for d in documents:f.write(json.dumps(d,ensure_ascii=False)+'\n')
 write_json(root/'features_summary.json',dict(dialogues=len(rows),pairs=len(frame),cev_missing=int(frame.cev_missing.sum()),tf_missing=int(frame.tf_missing.sum()),target_read=False,features=128))
 print(json.load(open(root/'features_summary.json')))
if __name__=='__main__':main()
