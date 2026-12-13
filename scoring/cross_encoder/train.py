import argparse
import json
import hashlib
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import yaml
from .dataset import PairDataset, Collator, load_rows
from .evaluate import score
from .metrics import compute_metrics
from .model import Verifier, loss_fn


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def save(path, model, optimizer, scheduler, config, state):
    checkpoint = dict(backbone_config=model.encoder.config.to_dict() if hasattr(model, 'encoder') else None, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), config=config, state=state,
                      rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
    temporary = path.with_suffix('.tmp'); torch.save(checkpoint, temporary); temporary.replace(path)


def train(config, resume=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('Training requires a CUDA GPU with BF16 support')
    seed_all(config['seed']); device = torch.device('cuda')
    checkpoint = torch.load(resume, map_location='cpu', weights_only=False) if resume else None
    if checkpoint and checkpoint['state']['bad_epochs'] >= checkpoint['config']['patience']:
        print('Checkpoint already reached early stopping'); return
    if checkpoint:
        # Schedule, data configuration and batch size must match resumed run.
        config = checkpoint['config']
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    root = Path(config['prepared_dir']); train_rows = load_rows(root/'train.jsonl'); val_rows = load_rows(root/'val.jsonl')
    if {r['chat_id'] for r in train_rows} & {r['chat_id'] for r in val_rows}: raise ValueError('Train/validation overlap')
    training = PairDataset(train_rows, tokenizer, config); validation = PairDataset(val_rows, tokenizer, config)
    if not len(training) or not len(validation): raise ValueError('Empty training/validation data')
    fingerprint = hashlib.sha256(json.dumps([train_rows, val_rows], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if checkpoint and checkpoint['state'].get('data_fingerprint') != fingerprint:
        raise ValueError('Prepared data changed since checkpoint')
    model = Verifier(config).to(device)
    optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': config['encoder_lr']}, {'params': model.head.parameters(), 'lr': config['head_lr']}], weight_decay=config['weight_decay'], betas=(config['adam_beta1'], config['adam_beta2']), eps=config['adam_epsilon'])
    n_batches = math.ceil(len(training)/config['microbatch_size']); accumulation = config['gradient_accumulation']
    total = math.ceil(n_batches/accumulation)*config['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total*config['warmup_ratio']), total)
    state = dict(data_fingerprint=fingerprint, epoch=0, next_batch=0, step=0, best=-1.0, bad_epochs=0, train_loss_sum=0.0, train_count=0)
    if checkpoint:
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer']); scheduler.load_state_dict(checkpoint['scheduler']); state = checkpoint['state']
        rng = checkpoint['rng']; random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state_all(rng['cuda'])
    out = Path(config['output_dir']); out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out/'tokenizer')
    model.encoder.config.save_pretrained(out/'backbone_config')
    started = time.monotonic()
    initial_step = state['step']
    print(json.dumps(dict(event='training_started', pairs=len(training), val_pairs=len(validation), total_steps=total, config=config)), flush=True)
    for epoch in range(state['epoch'], config['epochs']):
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(config['seed']+epoch)).tolist()
        loader = DataLoader(training, batch_size=config['microbatch_size'], sampler=order, collate_fn=Collator(tokenizer), generator=torch.Generator().manual_seed(config['seed']+epoch))
        model.train(); optimizer.zero_grad(set_to_none=True)
        start = state['next_batch'] if epoch == state['epoch'] else 0
        for index, (batch, labels, _) in enumerate(loader):
            if index < start: continue
            group_start = index//accumulation*accumulation
            # Weight by candidate count, including the final incomplete accumulation group.
            group_count = min(len(training), (group_start+accumulation)*config['microbatch_size']) - group_start*config['microbatch_size']
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_fn(model(**batch), labels.to(device))
            (loss*len(labels)/group_count).backward()
            state['train_loss_sum'] += loss.item()*len(labels); state['train_count'] += len(labels)
            if (index+1)%accumulation == 0 or index+1 == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm']); optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                state.update(epoch=epoch, next_batch=index+1, step=state['step']+1)
                if state['step'] % config.get('log_steps', 10) == 0:
                    elapsed = time.monotonic() - started
                    print(json.dumps(dict(event='progress', epoch=epoch+1, step=state['step'], total_steps=total,
                                          train_loss=state['train_loss_sum']/max(1,state['train_count']),
                                          elapsed_seconds=elapsed, seconds_per_step=elapsed/max(1,state['step']-initial_step),
                                          peak_gpu_gb=torch.cuda.max_memory_allocated()/1024**3)), flush=True)
                if state['step']%config['checkpoint_steps'] == 0:
                    save(out/'last.pt', model, optimizer, scheduler, config, state)
                    keep = config.get('keep_step_checkpoints', 0)
                    if keep:
                        import os
                        path = out/f"step-{state['step']}.pt"
                        if path.exists(): path.unlink()
                        os.link(out/'last.pt', path)
                        for obsolete in sorted(out.glob('step-*.pt'), key=lambda p:int(p.stem.split('-')[1]))[:-keep]:
                            obsolete.unlink()
                    print(json.dumps(dict(event='checkpoint',step=state['step'],path=str(out/'last.pt'))),flush=True)
        result = compute_metrics(val_rows, score(model, validation, tokenizer, config, device), config['verticals'])
        result.update(validation_loss=result['loss'], epoch=epoch+1, step=state['step'], train_loss=state['train_loss_sum']/max(1,state['train_count']))
        improved = result['macro_f1'] > state['best']
        state.update(epoch=epoch+1, next_batch=0, best=max(state['best'], result['macro_f1']), bad_epochs=0 if improved else state['bad_epochs']+1, train_loss_sum=0.0, train_count=0)
        print(json.dumps(result), flush=True)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
        save(out/'last.pt', model, optimizer, scheduler, config, state)
        if improved: save(out/'best.pt', model, optimizer, scheduler, config, state)
        if state['bad_epochs'] >= config['patience']: break


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='scoring/cross_encoder/config.yaml'); p.add_argument('--resume'); a = p.parse_args()
    config = yaml.safe_load(Path(a.config).read_text())
    try:
        train(config, a.resume)
    except torch.cuda.OutOfMemoryError:
        if a.resume or not config['auto_memory_fallback']: raise
    else:
        return
    # The exception frame must be released before allocating the fallback model.
    import gc
    gc.collect(); torch.cuda.empty_cache()
    config.update(microbatch_size=config['fallback_microbatch_size'], gradient_accumulation=config['fallback_gradient_accumulation'], gradient_checkpointing=True)
    print(f"CUDA OOM: restarting with microbatch={config['microbatch_size']}, accumulation={config['gradient_accumulation']} and gradient checkpointing", flush=True)
    train(config)

if __name__ == '__main__': main()
