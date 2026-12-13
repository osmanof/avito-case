"""Prepare train/val only; audit exact boundaries and remove train/val leakage."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import DATA_KEYS, prepare_row, read_rows
from utils import atomic_json, config_parser, file_hash, read_config


def dialogue_key(row):
    text = json.dumps([row['vertical'], row['payload']], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--tokenizer', help='Optional local tokenizer directory; weights are not downloaded')
    parser.add_argument('--reuse', action='store_true', help='Verify and reuse an existing prepared dataset')
    args = parser.parse_args()
    cfg = read_config(args)
    output = Path(cfg['prepared_dir'])
    if (output / 'manifest.json').exists():
        if args.reuse:
            from engine import verify_prepared
            manifest = verify_prepared(cfg)
            for split in ('train', 'val'):
                if file_hash(Path(cfg['data_dir']) / f'{split}.csv') != manifest['source_sha256'][split]:
                    parser.error(f'{split}.csv changed since preparation')
            print((output / 'audit.json').read_text())
            print('Verified existing prepared data; test was not read.')
            return
        parser.error('Prepared manifest already exists; use a new prepared_dir to avoid mixing datasets')
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or cfg['model'], use_fast=True, cache_dir=cfg['cache_dir'])
    if not tokenizer.is_fast:
        raise ValueError('Fast tokenizer with offset_mapping is required')
    tokenizer('Проверка 123', return_offsets_mapping=True)
    tokenizer.save_pretrained(output / 'tokenizer')
    train = read_rows(Path(cfg['data_dir']) / 'train.csv', True)
    val = read_rows(Path(cfg['data_dir']) / 'val.csv', True)
    val_ids, val_texts = {r['chat_id'] for r in val}, {dialogue_key(r) for r in val}
    report, exceptions = {}, []
    retained, seen = [], set()
    for row in train:
        key = dialogue_key(row)
        reason = ('train_val_chat_id' if row['chat_id'] in val_ids else
                  'train_val_dialogue' if key in val_texts else
                  'duplicate_train_dialogue' if key in seen else None)
        if reason:
            exceptions.append(dict(split='train', row_index=row['row_index'], chat_id=row['chat_id'], reason=reason))
            continue
        seen.add(key)
        retained.append(row)
    for split, rows in [('train', retained), ('val', val)]:
        stats, window_counts, lengths = Counter(), [], []
        path = output / f'{split}.jsonl'
        with path.open('w', encoding='utf-8') as f:
            for row in tqdm(rows, desc=f'Prepare {split}'):
                doc = prepare_row(row, tokenizer, cfg)
                stats[doc['span_status']] += 1
                window_counts.append(len(doc['windows']))
                if row['target'] != 'NONE':
                    lengths.append(len(tokenizer(row['target'], add_special_tokens=False)['input_ids']))
                if doc['span_status'] not in ('ok', 'none'):
                    exceptions.append(dict(split=split, row_index=row['row_index'], chat_id=row['chat_id'],
                                           reason=doc['span_status'], target=row['target']))
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')
        positives = sum(r['target'] != 'NONE' for r in rows)
        report[split] = dict(rows=len(rows), status_counts=dict(stats),
                            oracle_recall=stats['ok']/positives if positives else 0.,
                            windows=sum(window_counts), max_windows=max(window_counts),
                            target_standalone_tokens_percentiles={str(q): float(np.percentile(lengths, q)) for q in (50, 90, 95, 99, 100)} if lengths else {})
    with (output / 'exceptions.jsonl').open('w', encoding='utf-8') as f:
        for record in exceptions:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    report['train_rows_before_filter'] = len(train)
    report['removed_train_rows'] = len(train) - len(retained)
    report['note'] = 'Standalone target lengths are advisory; exact in-context oracle is authoritative. Test was not read.'
    manifest = dict(format_version=1, model=cfg['model'], preprocessing={k: cfg[k] for k in DATA_KEYS},
                    source_sha256={s: file_hash(Path(cfg['data_dir']) / f'{s}.csv') for s in ('train','val')},
                    tokenizer_sha256={p.name: file_hash(p) for p in (output / 'tokenizer').iterdir() if p.is_file()},
                    prepared_sha256={s: file_hash(output / f'{s}.jsonl') for s in ('train','val')})
    atomic_json(output / 'audit.json', report)
    atomic_json(output / 'manifest.json', manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
