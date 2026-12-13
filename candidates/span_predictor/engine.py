"""Shared inference, exact string aggregation and artifact export."""
import csv
import json
import math
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DATA_KEYS, collate, move_batch
from metrics import compute_metrics
from model import SpanPredictor, loss_fn
from utils import atomic_json, file_hash


def autocast(cfg):
    return torch.autocast('cuda', dtype=torch.bfloat16) if cfg['precision'] == 'bf16' else nullcontext()


def verify_prepared(cfg):
    path = Path(cfg['prepared_dir'])
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['model'] != cfg['model'] or manifest['preprocessing'] != {k: cfg[k] for k in DATA_KEYS}:
        raise ValueError('Preparation config mismatch; prepare data again in a new directory')
    for split in ('train', 'val'):
        if file_hash(path / f'{split}.jsonl') != manifest['prepared_sha256'][split]:
            raise ValueError(f'Prepared {split} changed since preparation')
    for name, digest in manifest['tokenizer_sha256'].items():
        if file_hash(path / 'tokenizer' / name) != digest:
            raise ValueError(f'Prepared tokenizer changed: {name}')
    return manifest


def decode_document(doc, candidates, scores, presence_logit, top_k, threshold):
    # Every physical span has a single owning window. Sum distinct occurrences of each exact string.
    physical = candidates['physical']
    groups = {}
    for i, (message, start, end) in enumerate(physical.tolist()):
        text = doc['payload'][message]['text'][start:end]
        groups.setdefault(text, []).append((i, message, start, end))
    if len(scores):
        normalizer = float(torch.logsumexp(torch.as_tensor(scores, dtype=torch.float64), 0))
    else:
        normalizer = 0.
    p = 1. / (1. + math.exp(-max(-700., min(700., presence_logit))))
    entries = []
    if groups:
        # Aggregate every group's probability, but construct position dictionaries only for Top-K.
        texts = list(groups)
        group_ids = np.empty(len(scores), dtype=np.int64)
        for group_id, text in enumerate(texts):
            group_ids[[p[0] for p in groups[text]]] = group_id
        values = np.asarray(scores, dtype=np.float64)
        maxima = np.full(len(texts), -np.inf)
        np.maximum.at(maxima, group_ids, values)
        masses = np.zeros(len(texts))
        np.add.at(masses, group_ids, np.exp(values - maxima[group_ids]))
        logits = maxima + np.log(masses)
        top = sorted(range(len(texts)), key=lambda i: (-logits[i], texts[i]))[:max(10,top_k)]
        for i in top:
            text = texts[i]
            conditional = math.exp(float(logits[i]) - normalizer)
            entries.append(dict(text=text, logit=float(logits[i]), conditional_probability=conditional,
                                joint_probability=p * conditional,
                                positions=[dict(message_index=msg,start=s,end=e,
                                                role='seller' if doc['payload'][msg]['side'] else 'buyer',
                                                logit=float(scores[index])) for index,msg,s,e in groups[text]]))
    # No legal candidates means the output distribution has only NONE.
    if not entries:
        p = 0.
    return dict(row_index=doc['row_index'], chat_id=doc['chat_id'], vertical=doc['vertical'],
                prediction=entries[0]['text'] if p >= threshold and entries else 'NONE',
                presence_logit=presence_logit, presence_probability=p, none_probability=1-p,
                candidates=entries[:max(10, top_k)], conditional_normalizer_logit=normalizer,
                probabilities_calibrated=False)


@torch.inference_mode()
def run_inference(model, dataset, cfg, pad_token_id, calculate_loss=True, stop_callback=None):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    # Buckets by total window length; restore original dataset order afterwards.
    lengths = dataset.lengths()
    order = sorted(range(len(dataset)), key=lambda i: (lengths[i], i))
    loader = DataLoader(dataset, batch_sampler=[order[i:i+cfg['microbatch_size']] for i in range(0,len(order),cfg['microbatch_size'])],
                        collate_fn=partial(collate, pad_token_id=pad_token_id, vertical_weights=cfg['vertical_weights']), num_workers=cfg['num_workers'],
                        pin_memory=bool(cfg.get('pin_memory',True) and device.type == 'cuda'),
                        generator=torch.Generator().manual_seed(cfg['seed']),
                        **({'prefetch_factor':cfg.get('prefetch_factor',2), 'persistent_workers':True, 'multiprocessing_context':cfg.get('multiprocessing_context','spawn')} if cfg['num_workers'] else {}))
    results = [None] * len(dataset)
    losses, count = 0., 0
    cursor = 0
    try:
        for batch in tqdm(loader, desc='Evaluation', unit='batch'):
            if stop_callback and stop_callback():
                raise InterruptedError('Validation interrupted for safe checkpoint')
            with autocast(cfg):
                device_batch = move_batch(batch, device)
                output = model(device_batch)
                if calculate_loss:
                    loss, _ = loss_fn(output, device_batch, cfg, tensor_metrics=True)
                    losses += loss.item() * len(batch['docs'])
                    count += len(batch['docs'])
            scores = output['span_logits'].cpu().numpy()
            presence = output['presence_logits'].cpu().tolist()
            span_doc = batch['span_doc'].numpy()
            for d, doc in enumerate(batch['docs']):
                result = decode_document(doc, batch['candidates'][d], scores[span_doc == d],
                                         presence[d], cfg['top_k'], cfg['presence_threshold'])
                results[order[cursor]] = result
                cursor += 1
    finally:
        model.train(was_training)
    metrics = compute_metrics(dataset.docs, results) if calculate_loss else {}
    if calculate_loss:
        metrics['loss'] = losses/count
    return results, metrics


def export_results(output, results, metrics=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / 'predictions.jsonl.tmp'
    with tmp.open('w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    tmp.replace(output / 'predictions.jsonl')
    tmp = output / 'answer.csv.tmp'
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['chat_id', 'target_price'])
        writer.writeheader()
        for r in results:
            writer.writerow(dict(chat_id=r['chat_id'], target_price=r['prediction']))
        f.flush(); os.fsync(f.fileno())
    tmp.replace(output / 'answer.csv')
    if metrics:
        atomic_json(output / 'metrics.json', metrics)


def load_model(checkpoint, device):
    checkpoint = Path(checkpoint)
    # Trusted locally-produced checkpoints contain optimizer/RNG Python objects.
    state = torch.load(checkpoint / 'state.pt', map_location='cpu', weights_only=False, mmap=True)
    progress_path = checkpoint / 'progress.json'
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress['step'] != state['progress']['step']:
            raise ValueError('Checkpoint progress/weight step mismatch')
        state['progress'] = progress
    cfg = state['config']
    model = SpanPredictor(cfg, pretrained=False, encoder_config=state['encoder_config'])
    model.load_state_dict(state['model'])
    model.to(device)
    return model, state
