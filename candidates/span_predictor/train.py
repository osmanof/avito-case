"""Single-GPU full fine-tuning with document-level batches and resumable checkpoints."""
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path

import torch
from functools import partial
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import SpanDataset, collate, move_batch
from engine import autocast, export_results, load_model, run_inference, verify_prepared
from model import SpanPredictor, loss_fn
from utils import (atomic_json, config_parser, device_and_precision, read_config,
                   restore_rng, rng_state, seed_everything)


class TimeBudgetExceeded(Exception):
    pass


def epoch_groups(lengths, batch_size, seed, epoch):
    rng = random.Random(seed + epoch)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    # Sort bounded random buckets, keeping examples of similar total length together.
    bucket = batch_size * 50
    batches = []
    for i in range(0, len(order), bucket):
        ids = sorted(order[i:i+bucket], key=lambda j: lengths[j])
        batches.extend(ids[j:j+batch_size] for j in range(0, len(ids), batch_size))
    rng.shuffle(batches)
    return batches


def make_optimizer(model, cfg):
    groups = []
    for encoder, lr in ((True, cfg['encoder_lr']), (False, cfg['heads_lr'])):
        for decay in (True, False):
            parameters = [p for name, p in model.named_parameters() if
                          name.startswith('encoder.') == encoder and
                          (p.ndim > 1 and not name.endswith('bias')) == decay]
            if parameters:
                groups.append(dict(params=parameters, lr=lr, weight_decay=cfg['weight_decay'] if decay else 0.))
    return torch.optim.AdamW(groups, fused=bool(cfg.get('fused_adamw', False) and next(model.parameters()).is_cuda))


def restore_optimizer(optimizer, state, cfg, device):
    # Set execution flags BEFORE loading so PyTorch also moves step counters correctly.
    fused = bool(cfg.get('fused_adamw', False) and device.type == 'cuda')
    groups = [dict(group, fused=fused, foreach=False if fused else group.get('foreach'))
              for group in state['param_groups']]
    optimizer.load_state_dict(dict(state, param_groups=groups))


def save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress, best=False, reuse_weights=False):
    output = Path(output)
    root = output / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    name = f"step-{progress['step']:07d}"
    destination, tmp = root / name, root / ('.' + name + '.tmp')
    if reuse_weights and (destination / 'state.pt').exists():
        # Evaluation restores RNG and never updates weights/optimizer/scheduler.
        # Keep the durable full checkpoint; only progress/best bookkeeping changed.
        atomic_json(destination / 'progress.json', progress)
        publish_checkpoint(output, root, destination, name, cfg, best)
        return destination
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 config=cfg, encoder_config=model.encoder.config.to_dict(), manifest=manifest,
                 progress=progress, rng=rng_state(), amp_scaler=None)
    with (tmp / 'state.pt').open('wb') as f:
        torch.save(state, f)
        f.flush(); os.fsync(f.fileno())
    atomic_json(tmp / 'progress.json', progress)
    if destination.exists():
        # Same-step resave at an epoch boundary: prior last remains intact until new state is durable.
        old = root / ('.' + name + '.old')
        if old.exists(): shutil.rmtree(old)
        destination.rename(old)
        tmp.rename(destination)
        shutil.rmtree(old)
    else:
        tmp.rename(destination)
    publish_checkpoint(output, root, destination, name, cfg, best)
    return destination


def publish_checkpoint(output, root, destination, name, cfg, best):
    for link in (['last', 'best'] if best else ['last']):
        target = output / link
        staged = output / ('.' + link + '.tmp')
        staged.unlink(missing_ok=True)
        staged.symlink_to(Path('checkpoints') / name, target_is_directory=True)
        staged.replace(target)
    protected = {p.resolve() for p in (output / 'last', output / 'best') if p.exists()}
    intermediate = sorted((p for p in root.glob('step-*') if p.resolve() not in protected), reverse=True)
    for p in intermediate[cfg['keep_checkpoints']:]:
        shutil.rmtree(p)


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--max-minutes', type=float, help='Wall time budget for this invocation')
    args = parser.parse_args()
    cfg = read_config(args)
    if args.max_minutes is not None:
        cfg['max_minutes'] = args.max_minutes
    for key in ('effective_batch_size','microbatch_size','window_batch_size','max_epochs','save_steps','eval_steps','log_steps'):
        if cfg[key] < 1: parser.error(f'{key} must be positive')
    if cfg['keep_checkpoints'] < 0: parser.error('keep_checkpoints must be nonnegative')
    if set(cfg['vertical_weights']) != {'Goods','Realty','Services','Transport'} or any(v <= 0 for v in cfg['vertical_weights'].values()):
        parser.error('vertical_weights must contain four positive values')
    device = device_and_precision(cfg)
    seed_everything(cfg['seed'])
    manifest = verify_prepared(cfg)
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.train.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: parser.error('Another training process is using output_dir')
        if not args.resume and (output / 'last').exists():
            parser.error('Existing training run: use --resume or a new output_dir')
        train(cfg, args.resume, output, device, manifest)


def train(cfg, resume, output, device, manifest):
    started = time.monotonic()
    deadline = started + cfg['max_minutes'] * 60 if cfg['max_minutes'] else float('inf')
    stopping = [False]
    def stop_signal(signum, frame): stopping[0] = True
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, stop_signal)
    def should_stop(): return stopping[0] or time.monotonic() >= deadline - 30
    tokenizer = AutoTokenizer.from_pretrained(Path(cfg['prepared_dir']) / 'tokenizer', local_files_only=True)
    train_data = SpanDataset(Path(cfg['prepared_dir']) / 'train.jsonl', cfg, cfg['limit_train'])
    val_data = SpanDataset(Path(cfg['prepared_dir']) / 'val.jsonl', cfg, cfg['limit_val'])
    lengths = train_data.lengths()
    if resume:
        model, state = load_model(resume, device)
        mutable = {'device','precision','max_minutes','microbatch_size','window_batch_size','num_workers',
                   'output_dir','prepared_dir','cache_dir','save_steps','eval_steps','log_steps','keep_checkpoints','max_steps',
                   'pin_memory','prefetch_factor','fused_adamw','debug_checks','multiprocessing_context','fuse_span_projections'}
        mismatches = [k for k in cfg if k not in mutable and cfg[k] != state['config'].get(k)]
        if mismatches or manifest != state['manifest']:
            raise ValueError(f'Resume config or data mismatch: {mismatches}')
        model.cfg = cfg
        model.span_head.fuse_projections = cfg.get('fuse_span_projections', False)
    else:
        model = SpanPredictor(cfg).to(device)
        state = None
    # Some older repository configs declare a pad ID inconsistent with the actual tokenizer.
    embedding = model.encoder.get_input_embeddings()
    if getattr(embedding, 'padding_idx', tokenizer.pad_token_id) != tokenizer.pad_token_id:
        raise ValueError('Backbone/tokenizer padding mismatch; refusing corrupt position IDs')
    optimizer = make_optimizer(model, cfg)
    total = math.ceil(len(train_data)/cfg['effective_batch_size']) * cfg['max_epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total*cfg['warmup_ratio']), total)
    progress = dict(step=0, epoch=0, next_group=0, best_f1=-1., bad_epochs=0, last_eval_step=-1, epoch_start_best=-1.)
    if state:
        restore_optimizer(optimizer, state['optimizer'], cfg, device)
        scheduler.load_state_dict(state['scheduler'])
        progress = dict(state['progress'])
        restore_rng(state['rng'])
        del state
    tokenizer.save_pretrained(output / 'tokenizer')
    atomic_json(output / 'config.json', cfg)
    model.train()
    optimizer_in_progress = False
    elapsed_before = 0.
    if resume and (output / 'history.jsonl').exists():
        lines = (output / 'history.jsonl').read_text().splitlines()
        if lines: elapsed_before = json.loads(lines[-1]).get('elapsed_seconds', 0.)
    def log(record):
        record.update(step=progress['step'], elapsed_seconds=elapsed_before+time.monotonic()-started,
                      session_elapsed_seconds=time.monotonic()-started)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, allow_nan=False)+'\n'); f.flush()
        tqdm.write(json.dumps(record, ensure_ascii=False))
    def evaluate():
        original_rng = rng_state()
        try:
            results, metrics = run_inference(model, val_data, cfg, tokenizer.pad_token_id,
                                            stop_callback=should_stop)
        finally:
            restore_rng(original_rng)
        export_results(output / 'validation_latest', results, metrics)
        progress['last_eval_step'] = progress['step']
        improved = metrics['macro_f1'] > progress['best_f1']
        if improved:
            progress['best_f1'] = metrics['macro_f1']
            export_results(output / 'validation_best', results, metrics)
        log(dict(event='validation', **metrics))
        return improved
    try:
        for epoch in range(progress['epoch'], cfg['max_epochs']):
            groups = epoch_groups(lengths, cfg['effective_batch_size'], cfg['seed'], epoch)
            first = progress['next_group'] if epoch == progress['epoch'] else 0
            if first == 0:
                progress['epoch_start_best'] = progress['best_f1']
            epoch_best = progress['epoch_start_best']
            microbatches = [group[i:i+cfg['microbatch_size']] for group in groups[first:]
                            for i in range(0,len(group),cfg['microbatch_size'])]
            loader_kwargs = dict(num_workers=cfg['num_workers'],
                                 pin_memory=bool(cfg.get('pin_memory', True) and device.type == 'cuda'),
                                 generator=torch.Generator().manual_seed(cfg['seed'] + epoch))
            if cfg['num_workers']:
                loader_kwargs.update(prefetch_factor=cfg.get('prefetch_factor', 2), persistent_workers=True,
                                     multiprocessing_context=cfg.get('multiprocessing_context','spawn'))
            loader = DataLoader(train_data, batch_sampler=microbatches,
                                collate_fn=partial(collate,pad_token_id=tokenizer.pad_token_id,
                                                   vertical_weights=cfg['vertical_weights']), **loader_kwargs)
            batches = iter(loader)
            bar = tqdm(range(first, len(groups)), initial=first, total=len(groups), desc=f'Epoch {epoch+1}', unit='step')
            for group_index in bar:
                if should_stop(): raise TimeBudgetExceeded()
                ids = groups[group_index]
                optimizer.zero_grad(set_to_none=True)
                sums_gpu = torch.zeros(3, device=device)
                step_started = time.monotonic()
                group_rng = rng_state()
                group_start_step = progress['step']
                for offset in range(0, len(ids), cfg['microbatch_size']):
                    selected = ids[offset:offset+cfg['microbatch_size']]
                    batch = move_batch(next(batches), device)
                    with autocast(cfg):
                        prediction = model(batch)
                        loss, details = loss_fn(prediction, batch, cfg, tensor_metrics=True)
                    scale = len(selected)/len(ids)
                    (loss*scale).backward()
                    sums_gpu.add_(torch.stack([loss.detach(), details['presence_loss'], details['span_loss']]), alpha=scale)
                    del batch, prediction, loss
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=False)
                # A single scalar transfer per optimizer step, not many transfers per microbatch.
                scalars = torch.cat([sums_gpu, grad_norm.reshape(1)]).detach().cpu().tolist()
                if not all(math.isfinite(x) for x in scalars):
                    raise FloatingPointError('Nonfinite optimizer-step loss or gradient norm')
                sums = dict(zip(('loss','presence_loss','span_loss'), scalars[:3]))
                optimizer_in_progress = True
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                progress.update(step=progress['step']+1, epoch=epoch, next_group=group_index+1)
                optimizer_in_progress = False
                if progress['step'] % cfg['log_steps'] == 0:
                    record = dict(event='train', epoch=epoch+(group_index+1)/len(groups), **sums,
                                  learning_rates=scheduler.get_last_lr(), grad_norm=scalars[3],
                                  dialogs_per_second=len(ids)/(time.monotonic()-step_started))
                    if device.type == 'cuda':
                        record.update(vram_allocated_gb=torch.cuda.memory_allocated()/2**30,
                                      vram_reserved_gb=torch.cuda.memory_reserved()/2**30,
                                      vram_peak_gb=torch.cuda.max_memory_allocated()/2**30)
                    log(record)
                bar.set_postfix(loss=f"{sums['loss']:.4f}", best_f1=f"{progress['best_f1']:.4f}")
                # Persist first, so even an interrupted validation has a resumable state.
                if progress['step'] % cfg['save_steps'] == 0:
                    save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress)
                if should_stop(): raise TimeBudgetExceeded()
                if progress['step'] % cfg['eval_steps'] == 0:
                    improved = evaluate()
                    save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress, best=improved, reuse_weights=True)
                if cfg['max_steps'] and progress['step'] >= cfg['max_steps']:
                    raise TimeBudgetExceeded()
            if progress['last_eval_step'] != progress['step']:
                if should_stop(): raise TimeBudgetExceeded()
                improved = evaluate()
            else:
                improved = False  # Periodic evaluation already updated the best pointer.
            progress['bad_epochs'] = 0 if progress['best_f1'] > epoch_best else progress['bad_epochs'] + 1
            progress.update(epoch=epoch+1, next_group=0)
            save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress, best=improved, reuse_weights=True)
            if progress['bad_epochs'] >= cfg['patience']:
                log(dict(event='early_stopping'))
                break
    except (TimeBudgetExceeded, InterruptedError):
        save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress, reuse_weights=True)
        log(dict(event='safe_stop', resume=str(output / 'last')))
    except torch.cuda.OutOfMemoryError:
        # Discard incomplete accumulated gradients; progress still points to the last full optimizer step.
        optimizer.zero_grad(set_to_none=True)
        if optimizer_in_progress:
            raise RuntimeError('OOM inside optimizer update: current state may be partial and was NOT saved. '
                               'Resume the existing last checkpoint with microbatch_size=1/window_batch_size=1; '
                               'if no last exists, restart from pretrained weights.') from None
        if 'group_rng' in locals() and progress['step'] == group_start_step:
            restore_rng(group_rng)
        save_checkpoint(output, model, optimizer, scheduler, cfg, manifest, progress)
        raise RuntimeError('CUDA OOM: saved last completed step. Resume with --set microbatch_size=1 --set window_batch_size=1') from None
    else:
        log(dict(event='completed', best_f1=progress['best_f1']))


if __name__ == '__main__':
    main()
