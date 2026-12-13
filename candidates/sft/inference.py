"""Shared deterministic inference; imports model libraries only when called."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from common import MODEL_ID, load_tokenizer, messages_for


def resolve_dtype(name: str, device: str) -> Any:
    import torch
    cuda = str(device).startswith('cuda')
    if name == 'auto':
        return torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
    if name == 'bf16' and not (cuda and torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requested but unsupported on the selected GPU')
    if name == 'fp16' and not cuda:
        raise ValueError('FP16 mode requires CUDA in this project')
    return {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[name]


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--adapter', type=Path, help='Saved LoRA adapter or checkpoint (required for generation)')
    parser.add_argument('--model', default=MODEL_ID)
    parser.add_argument('--tokenizer', help='Defaults to adapter directory')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--max-input-tokens', type=int, help='Optional safety limit; overlong prompts fail, never truncate')
    parser.add_argument('--dtype', choices=('auto', 'bf16', 'fp16', 'fp32'), default='auto')
    parser.add_argument('--device', default='auto', help='auto, cuda, cuda:0, mps or cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--cache-dir', type=Path, help='Hugging Face cache directory')
    parser.add_argument('--revision', help='Optional base-model revision/commit')
    parser.add_argument('--attn-implementation', choices=('sdpa', 'flash_attention_2', 'eager'), default='sdpa')
    parser.add_argument('--merge-adapter', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--group-by-length', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-batch-tokens', type=int, default=16384,
                        help='Soft cap on padded input+output tokens per batch; 0 disables')
    parser.add_argument('--auto-reduce-on-oom', action=argparse.BooleanOptionalAction, default=True)


def make_batch(pending: list[dict], start: int, batch_size: int,
               max_batch_tokens: int, max_new_tokens: int) -> list[dict]:
    batch = []
    longest = 0
    for item in pending[start:start + batch_size]:
        longest = max(longest, len(item['tokens']))
        if batch and max_batch_tokens and (longest + max_new_tokens) * (len(batch) + 1) > max_batch_tokens:
            break
        batch.append(item)
    return batch


def decode_batch(model, tokenizer, batch: list[dict], generation, device: str) -> list[dict]:
    prompts = [item['tokens'] for item in batch]
    inputs = tokenizer.pad({'input_ids': prompts, 'attention_mask': [[1] * len(p) for p in prompts]},
                           padding=True, return_tensors='pt').to(device)
    outputs = model.generate(**inputs, generation_config=generation, logits_to_keep=1)
    width = inputs['input_ids'].shape[1]
    # One transfer/synchronization per batch, rather than one per dialog.
    generated = outputs[:, width:].detach().cpu().tolist()
    predictions = []
    for item, ids in zip(batch, generated):
        row = item['row']
        terminated = tokenizer.eos_token_id in ids
        if terminated: ids = ids[:ids.index(tokenizer.eos_token_id)]
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        predictions.append({'row_index': row['row_index'], 'chat_id': row['chat_id'],
                            'vertical': row['vertical'], 'prediction': text,
                            'terminated': terminated, 'generated_tokens': len(ids)})
    return predictions


def run_batches(rows, prepared, model, tokenizer, generation, args, device, *, store=None):
    import gc
    import time
    import torch
    from tqdm import tqdm
    from prediction_store import atomic_json

    saved = dict(store.records) if store else {}
    pending = [item for item in prepared if item['row']['row_index'] not in saved]
    if args.group_by_length:
        pending.sort(key=lambda item: (len(item['tokens']), item['row']['row_index']))
    initial = len(saved)
    started = time.perf_counter()
    cap = args.batch_size
    position = 0
    oom_reductions = 0
    cuda = str(device).startswith('cuda')
    if cuda: torch.cuda.reset_peak_memory_stats(device)
    stats = {}
    with torch.inference_mode(), tqdm(total=len(rows), initial=initial, desc='Inference', unit='dialog') as progress:
        while position < len(pending):
            interval = getattr(args, 'save_every', 100)
            boundary_cap = min(cap, interval - len(saved) % interval) if store else cap
            batch = make_batch(pending, position, boundary_cap, args.max_batch_tokens, args.max_new_tokens)
            oom = False
            try:
                records = decode_batch(model, tokenizer, batch, generation, device)
            except torch.cuda.OutOfMemoryError:
                if not args.auto_reduce_on_oom or len(batch) == 1:
                    raise RuntimeError('CUDA OOM even at the current microbatch. Saved predictions are safe; '
                                       'free VRAM and continue with --resume. No quantization or truncation was applied.') from None
                cap = max(1, len(batch) // 2)
                oom_reductions += 1
                oom = True
            if oom:
                gc.collect(); torch.cuda.empty_cache()
                progress.write(f'CUDA OOM: retrying only unsaved rows with batch_size <= {cap}')
                continue
            if store: store.append(records)  # fsync before advancing progress
            saved.update({r['row_index']: r for r in records})
            position += len(records)
            elapsed = time.perf_counter() - started
            rate = (len(saved) - initial) / max(elapsed, 1e-9)
            memory = {}
            if cuda:
                free, total = torch.cuda.mem_get_info(device)
                memory = {'allocated_gib': torch.cuda.memory_allocated(device) / 2**30,
                          'reserved_gib': torch.cuda.memory_reserved(device) / 2**30,
                          'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
                          'free_gib': free / 2**30, 'total_gib': total / 2**30}
            stats = {'completed': len(saved), 'total': len(rows), 'resumed_rows': initial,
                     'session_new_predictions': len(saved) - initial, 'session_seconds': elapsed,
                     'dialogs_per_second': rate, 'requested_batch_size': args.batch_size,
                     'current_batch_size': len(batch), 'batch_size_cap': cap,
                     'oom_reductions': oom_reductions, 'vram': memory}
            if getattr(args, 'inference_dir', None):
                atomic_json(args.inference_dir / 'inference_stats.json', stats)
            if store and len(saved) % interval == 0:
                path = store.snapshot(len(saved), stats)
                progress.write(f'Saved {len(saved)} dialogs: {path}')
            progress.update(len(records))
            postfix = {'dlg/s': f'{rate:.2f}', 'batch': len(batch)}
            if cuda:
                postfix['VRAM GiB'] = f"{memory['allocated_gib']:.1f}/{memory['total_gib']:.1f}"
                postfix['peak'] = f"{memory['peak_allocated_gib']:.1f}"
            progress.set_postfix(postfix)
    if store and saved:
        store.snapshot(len(saved), stats, final=True)
    return [saved[row['row_index']] for row in rows]


def generate_predictions(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.adapter is None:
        raise ValueError('--adapter is required for generation')
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.max_batch_tokens < 0:
        raise ValueError('batch_size/max_new_tokens must be positive; max_batch_tokens must be >= 0')
    if args.max_input_tokens is not None and args.max_input_tokens < 1:
        raise ValueError('max_input_tokens must be positive')
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, set_seed
    from prediction_store import PredictionStore, adapter_fingerprint, fingerprint

    set_seed(args.seed)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if str(device).startswith('cuda'):
        if not torch.cuda.is_available(): raise ValueError('CUDA unavailable; use the intended GPU environment')
        torch.cuda.set_device(torch.device(device).index or 0)
        device = f'cuda:{torch.cuda.current_device()}'
        torch.backends.cuda.matmul.allow_tf32 = True
    dtype = resolve_dtype(args.dtype, device)
    tokenizer = load_tokenizer(args.tokenizer or str(args.adapter), local_files_only=args.local_files_only,
                               cache_dir=getattr(args, 'cache_dir', None))
    tokenizer.padding_side = 'left'
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, local_files_only=args.local_files_only,
                                        cache_dir=getattr(args, 'cache_dir', None))
    if getattr(config, 'quantization_config', None):
        raise ValueError('Quantized base models are not allowed')
    budget = min(args.max_input_tokens or config.max_position_embeddings - args.max_new_tokens,
                 config.max_position_embeddings - args.max_new_tokens)
    if budget < 1: raise ValueError('No space for prompt in model context')
    store = None
    if getattr(args, 'inference_dir', None):
        manifest = {'version': 1, 'data': fingerprint(rows), 'model': args.model,
                    'revision': getattr(config, '_commit_hash', None) or args.revision,
                    'adapter': adapter_fingerprint(args.adapter), 'dtype': str(dtype),
                    'attention': args.attn_implementation, 'merged': args.merge_adapter,
                    'prompt': fingerprint({'messages': [messages_for(r, labeled=False) for r in rows],
                                           'template': tokenizer.chat_template,
                                           'tokenizer': tokenizer.backend_tokenizer.to_str(),
                                           'special_tokens': tokenizer.special_tokens_map}),
                    'max_new_tokens': args.max_new_tokens, 'max_input_tokens': args.max_input_tokens,
                    'seed': args.seed, 'do_sample': False, 'num_beams': 1}
        store = PredictionStore(args.inference_dir, manifest, rows, resume=args.resume)
        interval = getattr(args, 'save_every', 100)
        store.recover_snapshots(interval, {'resumed_rows': len(store.records)})
        if len(store.records) == len(rows):
            if rows: store.snapshot(len(rows), {'resumed_rows': len(rows)}, final=True)
            print('All predictions already saved; no model weights loaded.')
            return store.ordered(rows)
    prepared = []
    for row in tqdm(rows, desc='Tokenizing', unit='dialog'):
        ids = tokenizer.apply_chat_template(messages_for(row, labeled=False), tokenize=True,
                                             add_generation_prompt=True, return_dict=False)
        if len(ids) > budget:
            raise ValueError(f"Row {row['row_index']}: {len(ids)} prompt tokens > {budget}; no truncation performed")
        prepared.append({'row': row, 'tokens': ids})
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, revision=args.revision, local_files_only=args.local_files_only,
        device_map={'': device}, attn_implementation=args.attn_implementation,
        cache_dir=getattr(args, 'cache_dir', None),
    )
    if getattr(base, 'is_loaded_in_4bit', False) or getattr(base, 'is_loaded_in_8bit', False):
        raise ValueError('Base model must not be quantized')
    model = PeftModel.from_pretrained(base, str(args.adapter), local_files_only=args.local_files_only,
                                     is_trainable=False, autocast_adapter_dtype=False)
    if args.merge_adapter:
        model = model.merge_and_unload(safe_merge=True)
    model.eval(); model.requires_grad_(False); model.config.use_cache = True
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                  bos_token_id=tokenizer.bos_token_id, use_cache=True)
    return run_batches(rows, prepared, model, tokenizer, generation, args, device, store=store)


def write_predictions(path: Path, predictions: list[dict]) -> None:
    from prediction_store import atomic_predictions
    atomic_predictions(path, predictions)


def read_predictions(path: Path, rows: list[dict]) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as f:
        predictions = list(csv.DictReader(f))
    if len(predictions) != len(rows):
        raise ValueError('Prediction count mismatch')
    for row, prediction in zip(rows, predictions):
        if any(str(row[key]) != prediction.get(key) for key in ('row_index', 'chat_id', 'vertical')):
            raise ValueError('Predictions must match CSV row order, ids and verticals')
        if not isinstance(prediction.get('prediction'), str):
            raise ValueError('Missing prediction field')
    return predictions
