"""Structural checks only: no test ground truth or leaderboard use."""
import argparse,csv,json,math,hashlib
from pathlib import Path
from collections import Counter
from ensemble.meta.common import jsonl,write_json
from .prepare import read_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='ensemble/neural_router/deployment');p.add_argument('--input',default='data/test.csv');a=p.parse_args()
 root=Path(a.root);rows=read_csv(a.input);docs=jsonl(root/'test_documents.jsonl');pred=read_csv(root/'final/answer.csv');scores=jsonl(root/'final/candidate_scores.jsonl');ids=[r['chat_id'] for r in rows];assert len(ids)>0 and len(set(ids))==len(ids);assert [p['chat_id'] for p in pred]==ids;assert list(pred[0])==['chat_id','target_price'];assert all('target' not in r for r in rows)
 pool={d['chat_id']:d['candidates'] for d in docs};assert len({(r['chat_id'],r['candidate']) for r in scores})==len(scores)
 assert {(r['chat_id'],r['candidate']) for r in scores}=={(id,c) for id,cs in pool.items() for c in cs}
 assert all(math.isfinite(r['score']) and len(r['fold_scores'])==5 and all(map(math.isfinite,r['fold_scores'])) for r in scores)
 assert all(p['target_price'] in pool[p['chat_id']] and p['target_price'] for p in pred)
 byid={}
 for r in scores:byid.setdefault(r['chat_id'],[]).append(r)
 for p in pred:
  g=byid[p['chat_id']];best=max(g,key=lambda r:(r['score'],r['candidate']=='NONE'));assert p['target_price']==best['candidate']
 manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'final/answer.csv',root/'final/candidate_scores.jsonl',root/'test_pairs.pkl',root/'test_documents.jsonl']}
 write_json(root/'verification.json',dict(passed=True,dialogues=len(ids),pairs=len(scores),sha256=manifest,none_count=sum(p['target_price']=='NONE' for p in pred),vertical_counts=dict(Counter(r['vertical'] for r in rows)),labels_used=False))
 print('Submission verified',len(ids),len(scores))
if __name__=='__main__':main()
