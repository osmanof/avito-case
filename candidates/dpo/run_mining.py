"""Real-weight smoke -> measured train mining <= budget -> review. Never invokes DPO."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from collections import Counter

from audit import ROOT,audit_rows,read_train
from negative_candidates import proposals
from sft_bridge import default_adapter,require_sft_final
from prediction_store import hash_file,atomic_json


def stratified(rows,count,seed=42,hard=False):
    rng=random.Random(seed);groups={}
    for v in ('Services','Realty','Goods','Transport'):
        group=[r for r in rows if r['vertical']==v];rng.shuffle(group)
        if hard:
            def difficulty(r):
                ns=proposals(r)['negatives']
                offers=sum(any(s in n['sources'] for s in ('buyer_offer','seller_offer')) for n in ns)
                return (offers>1,min(offers,8),min(len(r['payload']),12),rng.random())
            # Keep 20% exploration; avoid selecting only heuristic-detectable errors.
            explore=group[:max(1,len(group)//5)]
            group=sorted(group[len(explore):],key=difficulty,reverse=True)
            group=[x for i in range(max(len(group),len(explore))) for x in (group[i:i+1]+(explore[i//4:i//4+1] if i%4==0 else []))]
        else:
            # Even coverage of conversation lengths in every vertical.
            group.sort(key=lambda r:sum(len(m['text']) for m in r['payload']))
            slots=min(len(group),max(1,(count+3)//4))
            group=[group[min(len(group)-1,int((i+.5)*len(group)/slots))] for i in range(slots)] if group else []
        groups[v]=group
    selected=[];cursor=0
    while len(selected)<count:
        added=False
        for v,group in groups.items():
            if cursor<len(group) and len(selected)<count:selected.append(group[cursor]);added=True
        if not added:break
        cursor+=1
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,default=ROOT/'data/train.csv')
    p.add_argument('--output-dir',type=Path,default=ROOT/'persistent_volume/dpo_preparation')
    p.add_argument('--adapter',type=Path,default=default_adapter());p.add_argument('--device',default='cuda')
    p.add_argument('--generation-batch-size',type=int,default=16);p.add_argument('--scoring-batch-size',type=int,default=4)
    p.add_argument('--max-negatives',type=int,default=8)
    p.add_argument('--smoke-size',type=int,default=64);p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--mining-budget-minutes',type=float,default=60)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    if a.max_negatives<6 or a.smoke_size<16 or a.mining_budget_minutes<=0:p.error('smoke-size >=16 and positive time budget required')
    import fcntl
    with (a.output_dir/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started_all=time.monotonic();budget=a.mining_budget_minutes*60
        sha=hash_file(a.train);adapter_sha=require_sft_final(a.adapter);source=a.output_dir/'source.json'
        if source.exists() and json.loads(source.read_text())['sha256']!=sha:raise ValueError('Changed train.csv: choose a new output directory')
        atomic_json(source,dict(sha256=sha,source='train.csv ONLY',training_allowed=False))
        here=Path(__file__).parent
        def run(script,*args):
            if hash_file(a.train)!=sha:raise ValueError('Input changed')
            remaining=budget-(time.monotonic()-started_all)
            if remaining<=0:raise RuntimeError('Mining budget exhausted; journals are safe. DPO was not run.')
            started=time.monotonic();command=[sys.executable,'-u',str(here/script),*map(str,args)]
            atomic_json(a.output_dir/'status.json',dict(stage=script,training=False,remaining_seconds=remaining))
            print('Running',script,flush=True)
            with (a.output_dir/(script+'.log')).open('a',buffering=1) as log:
                try:result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
                except subprocess.TimeoutExpired:raise RuntimeError('Mining time budget reached; durable journals preserved. No DPO.') from None
            with (a.output_dir/'timings.jsonl').open('a') as f:f.write(json.dumps(dict(stage=script,seconds=time.monotonic()-started,exit_code=result.returncode))+'\n')
            if result.returncode:raise RuntimeError(f'{script} failed; see {a.output_dir/(script+".log")}')
        run('audit.py','--input',a.train,'--output-dir',a.output_dir/'audit')
        *_,eligible=audit_rows(read_train(a.train))
        def prepare(directory,selection,predictions=None):
            directory.mkdir(parents=True,exist_ok=True);path=directory/'selection.json'
            if path.exists() and json.loads(path.read_text())!=selection:raise ValueError('Selection changed; use a new output directory')
            atomic_json(path,selection)
            extra=['--predictions',predictions] if predictions else []
            run('prepare.py','--input',a.train,'--output-dir',directory,'--selection',path,'--max-negatives',a.max_negatives,*extra)
        def mine(directory,selection):
            prepare(directory,selection);generation=directory/'generation'
            extra=['--resume'] if (generation/'inference_manifest.json').exists() else []
            run('generate_train.py','--input',directory/'eligible_train.csv','--output-dir',generation,'--adapter',a.adapter,
                '--device',a.device,'--batch-size',a.generation_batch_size,*extra)
            prepare(directory,selection,generation/'train_final_predictions.csv')
            run('score_train.py','--mining-dir',directory,'--adapter',a.adapter,'--device',a.device,'--batch-size',a.scoring_batch_size)
        smoke=a.output_dir/'smoke';smoke_manifest=smoke/'smoke_result.json'
        if not smoke_manifest.exists():
            smoke_rows=stratified(eligible,min(a.smoke_size,len(eligible)))
            mine(smoke,[r['prompt_id'] for r in smoke_rows])
            gen=json.loads((smoke/'generation/inference_stats.json').read_text())
            score=json.loads((smoke/'scoring/progress.json').read_text())
            prep=json.loads((smoke/'preparation.json').read_text())
            if gen['completed']!=len(smoke_rows) or score['completed']!=prep['scoring_prompts']:raise ValueError('Smoke incomplete')
            import math
            with (smoke/'scoring/train_candidate_scores.jsonl').open() as f:
                checked=[json.loads(line) for line in f]
            if not checked or any(not math.isfinite(c[k]) for row in checked for c in row['candidates'] for k in ('sum_logprob','eos_logprob','sequence_logprob')):
                raise ValueError('Smoke scores are empty or nonfinite')
            # Scoring verification itself raises on incorrect paths; only a verified path finishes.
            result=dict(passed=True,adapter_sha256=adapter_sha,source_sha256=sha,dialogs=len(smoke_rows),
                generation_dialogs_per_second=gen['dialogs_per_second'],scoring_dialogs_per_second=score['session_dialogs_per_second'],
                generation_vram=gen['vram'],scoring_peak_gib=score.get('peak_gib'),scoring_mode=score['mode'],
                scoring_fraction=prep['scoring_prompts']/len(smoke_rows),elapsed_seconds=time.monotonic()-started_all)
            atomic_json(smoke_manifest,result)
        measured=json.loads(smoke_manifest.read_text())
        if not measured['passed'] or measured['adapter_sha256']!=adapter_sha or measured['source_sha256']!=sha:raise ValueError('Invalid smoke provenance')
        print('Real-weight smoke:',json.dumps(measured),flush=True)
        if a.smoke_only:return
        mining=a.output_dir/'mining';selection_path=mining/'selection.json'
        if selection_path.exists():selection=json.loads(selection_path.read_text())
        else:
            # Factor 1.5 covers longer hard contexts, candidate variation and verification.
            per_dialog=1.5*(1/max(measured['generation_dialogs_per_second'],.001)+1/max(measured['scoring_dialogs_per_second'],.001))
            full_estimate=len(eligible)*per_dialog
            remaining=budget-(time.monotonic()-started_all)
            # Reserve at least 3 min for process/model startup and CPU selection/build.
            affordable=max(0,int((remaining*.85-180)/per_dialog))
            if affordable<64:raise RuntimeError('Too little mining time remains; preserve the smoke and review budget')
            count=min(len(eligible),affordable)
            rows=eligible if count==len(eligible) else stratified(eligible,count,hard=True)
            selection=[r['prompt_id'] for r in rows]
            atomic_json(a.output_dir/'mining_plan.json',dict(full_estimate_seconds=full_estimate,selected_dialogs=len(rows),
                all_eligible=len(eligible),subset=len(rows)<len(eligible),verticals=dict(Counter(r['vertical'] for r in rows)),
                budget_minutes=a.mining_budget_minutes,target_pairs=[3000,6000],artificial_easy_filling=False,
                time_reserved_for_evaluation_test_submission_minutes=60,per_dialog_seconds_conservative=per_dialog))
        mine(mining,selection)
        run('build.py','--train',a.train,'--mining-dir',mining,'--output-dir',a.output_dir/'dataset','--adapter',a.adapter,'--max-pairs',6000)
        run('report.py','--run-dir',a.output_dir)
        manifest=json.loads((a.output_dir/'dataset/dataset_manifest.json').read_text())
        atomic_json(a.output_dir/'status.json',dict(stage=manifest['status'],training=False,training_allowed=False))
        print('Dataset ready for review:',a.output_dir,'DPO has NOT been started.',flush=True)


if __name__=='__main__':main()
