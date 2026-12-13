"""Score external validation candidates without alteration or threshold tuning."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .dataset import PairDataset, Collator
from .evaluate import load_checkpoint
from .metrics import compute_metrics
from .prepare_data import read_csv


def select_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'unavailable'
    if name == 'cuda' and torch.cuda.is_available(): return torch.device('cuda')
    if name == 'mps' and torch.backends.mps.is_available(): return torch.device('mps')
    raise RuntimeError('CUDA or MPS is required; on macOS enable GPU access outside the sandbox')


def external_rows(path, validation):
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            if not isinstance(item.get('chat_id'), str): raise ValueError('chat_id must be a string')
            values = item.get('candidates')
            if not isinstance(values, list) or not values or any(not isinstance(c, str) for c in values):
                raise ValueError('Each record must provide a nonempty list of candidate strings')
            records.append(item)
    ids = [r['chat_id'] for r in records]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate external chat_id')
    truth = {r['chat_id']: r for r in validation}
    if len(truth) != len(validation) or set(ids) != set(truth): raise ValueError('External and validation IDs must match exactly')
    # Preserve every string, its position, and even repeated entries if provided.
    return [dict(truth[r['chat_id']], candidates=list(r['candidates'])) for r in records]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--external-candidates', required=True)
    p.add_argument('--validation', default='data/val.csv')
    p.add_argument('--output-dir', default='scoring/cross_encoder/external_validation')
    p.add_argument('--device', choices=['auto', 'mps', 'cuda'], default='auto')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--window-batch-size', type=int, default=4)
    p.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    p.add_argument('--smoke-pairs', type=int, default=0)
    a = p.parse_args()
    started = time.monotonic(); device = select_device(a.device)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows = external_rows(a.external_candidates, list(read_csv(a.validation)))
    print(json.dumps(dict(event='loading', device=str(device), dialogues=len(rows), candidates=sum(len(r['candidates']) for r in rows))), flush=True)
    model, tokenizer, config = load_checkpoint(a.checkpoint, device)
    model.eval()
    assert not model.training
    config = dict(config, microbatch_size=a.batch_size, cache_dir=str(out/'token_cache'))
    model.window_batch_size = a.window_batch_size
    dataset = PairDataset(rows, tokenizer, config)
    # Sorting only execution order reduces padding; all final outputs retain the original order.
    order = sorted(range(len(dataset)), key=lambda i:max(map(len,dataset.items[i]['windows'])))
    if a.smoke_pairs: order = order[:a.smoke_pairs]
    loader = DataLoader(dataset, batch_size=a.batch_size, sampler=order, collate_fn=Collator(tokenizer))
    values = [None] * len(dataset); cursor = 0
    dtype = torch.bfloat16 if a.precision == 'bf16' else torch.float16
    inference_started = time.monotonic()
    with torch.inference_mode():
        for step, (batch, _, items) in enumerate(loader):
            batch = {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
            with torch.autocast(device.type, dtype=dtype) if a.precision != 'fp32' else nullcontext():
                logits = model(**batch).float().cpu().tolist()
            if not all(math.isfinite(z) for z in logits): raise RuntimeError('Nonfinite logits')
            for index, logit in zip(order[cursor:cursor+len(items)], logits): values[index] = logit
            cursor += len(items)
            if step == 0 or (step+1)%50 == 0 or cursor == len(order):
                elapsed = time.monotonic()-inference_started
                print(json.dumps(dict(event='progress', completed=cursor, total=len(order), elapsed_seconds=elapsed,
                                      pairs_per_second=cursor/max(elapsed,1e-6), eta_seconds=(len(order)-cursor)*elapsed/cursor)), flush=True)
    if a.smoke_pairs:
        print(json.dumps(dict(event='smoke_complete', logits=[values[i] for i in order], precision=a.precision)),flush=True)
        return
    if any(z is None for z in values): raise RuntimeError('Incomplete inference')
    grouped = [[] for _ in rows]
    scores_path = out/'cev_val_scores.jsonl'; temporary = scores_path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        for item, logit in zip(dataset.items, values):
            row = rows[item['row']]; grouped[item['row']].append(logit)
            sigmoid = math.exp(-max(0,-logit)) / (1+math.exp(-abs(logit)))
            record = dict(chat_id=row['chat_id'],vertical=row['vertical'],candidate=item['candidate'],logit=logit,score=sigmoid)
            f.write(json.dumps(record, ensure_ascii=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    temporary.replace(scores_path)
    predictions = out/'cev_val_predictions.csv'
    with predictions.open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f); writer.writerow(['chat_id','target_price'])
        for row, logits in zip(rows, grouped):
            winner = max(range(len(logits)),key=logits.__getitem__)
            writer.writerow([row['chat_id'],row['candidates'][winner]])
    result = compute_metrics(rows, grouped, config['verticals'])
    result['run'] = dict(checkpoint=str(Path(a.checkpoint).resolve()), external_candidates=str(Path(a.external_candidates).resolve()),
                         external_candidates_sha256=hashlib.sha256(Path(a.external_candidates).read_bytes()).hexdigest(),
                         device=str(device),precision=a.precision,batch_size=a.batch_size,window_batch_size=a.window_batch_size,
                         dialogues=len(rows),candidates=len(values),elapsed_seconds=time.monotonic()-started,
                         window_aggregation='max',selection='argmax logit; first input candidate wins ties',
                         top_k_recall_definition='exact target among top K ranked entries, including NONE; all dialogues in denominator',
                         sigmoid_scores_calibrated=False)
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(event='complete',metrics=result),ensure_ascii=False),flush=True)

if __name__ == '__main__': main()
