"""DPO continuation. Hard guard requires an explicitly approved dataset SHA before loading weights."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil

import torch
import yaml

from sft_bridge import ROOT,default_adapter,require_sft_final
from common import load_tokenizer
from prediction_store import adapter_fingerprint,hash_file,atomic_json
from dpo_loss import activate,dpo_loss,pair_batch,sequence_logps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('training_config.yaml'))
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--approved-dataset-sha256',required=True,help='Pass only AFTER user approves this exact dataset')
    p.add_argument('--adapter',type=Path,default=default_adapter())
    p.add_argument('--output-dir',type=Path,default=ROOT/'persistent_volume/dpo_training')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'persistent_volume/hf_cache')
    p.add_argument('--resume',type=Path)
    p.add_argument('--set',action='append',default=[],metavar='KEY=VALUE')
    a=p.parse_args();cfg=yaml.safe_load(a.config.read_text())
    for item in a.set:
        k,v=item.split('=',1)
        if k not in cfg:raise ValueError(f'Unknown config key {k}')
        cfg[k]=yaml.safe_load(v)
    if hash_file(a.dataset)!=a.approved_dataset_sha256:raise ValueError('Dataset SHA does not match explicit approval')
    manifest_path=a.dataset.parent/'dataset_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    adapter_sha=require_sft_final(a.adapter)
    if manifest['status']!='ready_for_human_review' or manifest['dataset_sha256']!=a.approved_dataset_sha256:raise ValueError('Dataset is not complete and ready for review')
    if manifest['adapter_sha256']!=adapter_sha:raise ValueError('Policy/reference must be the same SFT Final used in mining')
    if cfg['policy_adapter']!=cfg['reference_adapter']:raise ValueError('Policy/reference must start from the same SFT Final')
    if not (cfg['reference_is_sft_final'] and cfg['reference_frozen'] and cfg['continue_existing_lora']) or cfg['reference_free']:
        raise ValueError('A frozen SFT Final reference and continued policy adapter are mandatory')
    if cfg['load_in_4bit'] or cfg['load_in_8bit'] or cfg['precision']!='bf16':raise ValueError('This initial run requires ordinary BF16 LoRA')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA GPU required')
    if min(cfg['save_steps'],cfg['save_total_limit'],cfg['epochs'])<1 or cfg['beta']<=0:raise ValueError('Invalid training schedule')
    if cfg['microbatch_size']<1 or cfg['effective_batch_size']<cfg['microbatch_size']:raise ValueError('Invalid batch sizes')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    import fcntl
    run_lock=(a.output_dir/'.dpo.lock').open('a');fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not a.resume and (a.output_dir/'history.jsonl').exists():raise ValueError('Existing run: use --resume')
    random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    with a.dataset.open(encoding='utf-8') as f:records=[json.loads(line) for line in f]
    if not records:raise ValueError('Empty DPO dataset')
    tokenizer=load_tokenizer(str(a.adapter),local_files_only=True)
    for r in records:
        if r['chosen']==r['rejected']:raise ValueError('Identical preference completions')
        if tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,return_dict=False)!=r['prompt_input_ids']:
            raise ValueError('Native SFT prompt boundary mismatch')
        for field in ('chosen_input_ids','rejected_input_ids'):
            text=r['chosen'] if field=='chosen_input_ids' else r['rejected']
            if tokenizer.decode(r[field][:-1],clean_up_tokenization_spaces=False)!=text:raise ValueError('Completion roundtrip mismatch')
            if r[field][-1]!=tokenizer.eos_token_id or tokenizer.eos_token_id in r[field][:-1]:raise ValueError('Incorrect assistant EOS')
            if len(r['prompt_input_ids'])+len(r[field])>cfg['max_sequence_length']:raise ValueError('Context too long; truncation forbidden')
    # Nothing above this line downloads weights or starts an optimizer.
    from transformers import AutoModelForCausalLM,get_linear_schedule_with_warmup
    from peft import PeftModel
    base=AutoModelForCausalLM.from_pretrained(cfg['base_model'],dtype=torch.bfloat16,device_map={'':'cuda'},
                                            cache_dir=a.cache_dir,attn_implementation='sdpa')
    if getattr(base,'is_loaded_in_4bit',False) or getattr(base,'is_loaded_in_8bit',False):raise ValueError('Quantized base forbidden')
    policy_source=a.adapter
    state=None
    if a.resume:
        state=torch.load(a.resume/'training_state.pt',map_location='cpu',weights_only=False)
        if state['dataset_sha256']!=a.approved_dataset_sha256 or state['reference_sha256']!=adapter_sha:raise ValueError('Resume data/reference mismatch')
        immutable={k:v for k,v in cfg.items() if k not in ('microbatch_size','save_steps','save_total_limit')}
        if immutable!={k:v for k,v in state['config'].items() if k in immutable}:raise ValueError('Resume training configuration mismatch')
        policy_source=a.resume/'adapter/policy'
    model=PeftModel.from_pretrained(base,str(policy_source),adapter_name='policy',is_trainable=True,autocast_adapter_dtype=True)
    # Explicit reference adapter. Never disable_adapter(): that would reference PRETRAINED Qwen.
    model.load_adapter(str(a.adapter),adapter_name='reference',is_trainable=False,autocast_adapter_dtype=True)
    if cfg['disable_dropout']:
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
    if cfg['gradient_checkpointing']:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;activate(model,'policy',True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable:raise ValueError('Policy adapter is not trainable')
    if not a.resume:
        from preflight import verify_initial_dpo
        probe=pair_batch(records[:1],tokenizer.pad_token_id,torch.device('cuda'))
        checks=verify_initial_dpo(model,probe,cfg['beta'])
        atomic_json(a.output_dir/'initial_dpo_checks.json',checks)
        print('Initial DPO checks:',checks,flush=True)
    optimizer=torch.optim.AdamW(trainable,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    per_epoch=math.ceil(len(records)/cfg['effective_batch_size']);total=per_epoch*cfg['epochs']
    scheduler=get_linear_schedule_with_warmup(optimizer,0,total)
    progress=dict(step=0,epoch=0,next_group=0)
    if state:
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);progress=state['progress']
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    a.output_dir.mkdir(parents=True,exist_ok=True)
    def save(name):
        destination=a.output_dir/name;tmp=a.output_dir/('.'+name+'.tmp')
        if tmp.exists():shutil.rmtree(tmp)
        tmp.mkdir();activate(model,'policy',True)
        model.save_pretrained(tmp/'adapter',selected_adapters=['policy'])
        tokenizer.save_pretrained(tmp/'adapter/policy')
        torch.save(dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),progress=dict(progress),config=cfg,
                        dataset_sha256=a.approved_dataset_sha256,reference_sha256=adapter_sha,
                        python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp/'training_state.pt')
        atomic_json(tmp/'progress.json',progress)
        if destination.exists():raise ValueError('Refusing to overwrite an existing checkpoint')
        tmp.rename(destination)
        old=sorted(a.output_dir.glob('checkpoint-*'))
        # Retain ALL quarter-epoch milestones, even when rotating frequent step checkpoints.
        rotating=[path for path in old if json.loads((path/'progress.json').read_text())['next_group'] not in epoch_milestones]
        for path in rotating[:-cfg['save_total_limit']]:shutil.rmtree(path)
    from tqdm import tqdm
    fraction=cfg.get('save_epoch_fraction',.25)
    if not 0<fraction<=1:raise ValueError('save_epoch_fraction must be in (0,1]')
    epoch_milestones={math.ceil(per_epoch*min(1.,i*fraction)) for i in range(1,math.ceil(1/fraction)+1)}
    for epoch in range(progress['epoch'],cfg['epochs']):
        indices=list(range(len(records)));random.Random(cfg['seed']+epoch).shuffle(indices)
        groups=[indices[i:i+cfg['effective_batch_size']] for i in range(0,len(indices),cfg['effective_batch_size'])]
        first=progress['next_group'] if epoch==progress['epoch'] else 0
        for gi in tqdm(range(first,len(groups)),desc=f'DPO epoch {epoch+1}'):
            group=groups[gi];optimizer.zero_grad(set_to_none=True);total_loss=0.
            for i in range(0,len(group),cfg['microbatch_size']):
                chosen=[records[j] for j in group[i:i+cfg['microbatch_size']]]
                batch=pair_batch(chosen,tokenizer.pad_token_id,torch.device('cuda'))
                activate(model,'reference',False)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):reference=sequence_logps(model,batch)
                activate(model,'policy',True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    policy=sequence_logps(model,batch);loss=dpo_loss(policy,reference,cfg['beta'])
                (loss*len(chosen)/len(group)).backward();total_loss+=loss.detach().item()*len(chosen)/len(group)
            if any(p.grad is not None for n,p in model.named_parameters() if '.reference.' in n):raise AssertionError('Reference received gradients')
            norm=torch.nn.utils.clip_grad_norm_(trainable,cfg['max_grad_norm'],error_if_nonfinite=True)
            if not math.isfinite(total_loss):raise FloatingPointError('Nonfinite DPO loss')
            optimizer.step();scheduler.step();progress.update(step=progress['step']+1,epoch=epoch,next_group=gi+1)
            with (a.output_dir/'history.jsonl').open('a') as f:f.write(json.dumps(dict(**progress,loss=total_loss,gradient_norm=float(norm),lr=scheduler.get_last_lr()))+'\n')
            if progress['step']==1 or gi+1 in epoch_milestones or progress['step']%cfg['save_steps']==0:save(f"checkpoint-{progress['step']:07d}")
        progress.update(epoch=epoch+1,next_group=0)
    save('final')


if __name__=='__main__':main()
