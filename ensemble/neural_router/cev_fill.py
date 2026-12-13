"""Score only missing old-pool candidates with frozen best CEV."""
import argparse,json,time,math
from pathlib import Path
import torch
from scoring.cross_encoder.evaluate import load_checkpoint,score
from scoring.cross_encoder.dataset import PairDataset

def main():
 p=argparse.ArgumentParser();p.add_argument('--rows',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args();rows=[json.loads(l) for l in open(a.rows) if l.strip()];rows=rows[:a.limit] if a.limit else rows;device=torch.device('cuda');m,t,cfg=load_checkpoint(a.checkpoint,device);cfg.update(cache_dir='scoring/cross_encoder/cache',microbatch_size=16);start=time.monotonic();dataset=PairDataset(rows,t,cfg);values=score(m,dataset,t,cfg,device)
 with open(a.output,'w') as f:
  for r,vs in zip(rows,values):
   assert len(r['candidates'])==len(vs)
   for c,z in zip(r['candidates'],vs):f.write(json.dumps(dict(chat_id=r['chat_id'],vertical=r['vertical'],candidate=c,logit=z,score=1/(1+math.exp(-z))),ensure_ascii=False)+'\n')
 print(json.dumps(dict(dialogues=len(rows),pairs=len(dataset),seconds=time.monotonic()-start)))
if __name__=='__main__':main()
