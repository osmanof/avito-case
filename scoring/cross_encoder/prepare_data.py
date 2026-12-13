import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import yaml
from .candidate_generator import generate, training_candidates


def read_csv(path, labeled=True):
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            payload = json.loads(row['payload'])
            if not isinstance(payload, list) or any(not isinstance(m.get('text'), str) or type(m.get('side')) is not bool for m in payload):
                raise ValueError(f"Invalid payload: {row['chat_id']}")
            result = dict(chat_id=row['chat_id'], vertical=row['vertical'], payload=payload)
            if labeled:
                result['target'] = row['target']
            yield result


def prepare(data_dir, config):
    out = Path(config['prepared_dir']); out.mkdir(parents=True, exist_ok=True)
    seen = set(); stats = {}
    validation_rows = list(read_csv(Path(data_dir) / 'val.csv'))
    validation_ids = {r['chat_id'] for r in validation_rows}
    def dialogue_key(row):
        return json.dumps(row['payload'], ensure_ascii=False, sort_keys=True)
    validation_dialogues = {dialogue_key(r) for r in validation_rows}
    # Test is deliberately not opened by preparation/training.
    for split in ('train', 'val'):
        count = skipped = leaked = 0
        grouped = defaultdict(list)
        for row in read_csv(Path(data_dir) / f'{split}.csv'):
            grouped[row['chat_id']].append(row)
        if split == 'train' and set(grouped) & validation_ids:
            raise ValueError('Train/validation chat_id overlap')
        conflicts = {key for key, values in grouped.items() if len({json.dumps(v, sort_keys=True) for v in values}) > 1}
        if split != 'train' and conflicts:
            raise ValueError('Conflicting validation records')
        duplicate_count = sum(len(v)-1 for k,v in grouped.items() if k not in conflicts)
        with (out / f'{split}.jsonl').open('w', encoding='utf-8') as f:
            for key, values in grouped.items():
                if key in conflicts: continue
                row = values[0]
                if split == 'train' and dialogue_key(row) in validation_dialogues:
                    leaked += 1; continue
                if row['chat_id'] in seen:
                    raise ValueError(f"Duplicate/overlapping chat_id: {row['chat_id']}")
                seen.add(row['chat_id'])
                candidates = training_candidates(row['payload'], row['target'], config['max_negatives']) if split == 'train' else generate(row['payload'])
                if not candidates:
                    skipped += 1; continue
                row['candidates'] = [c.text for c in candidates]
                row['labels'] = [int(c.text == row['target']) for c in candidates]
                f.write(json.dumps(row, ensure_ascii=False) + '\n'); count += 1
        stats[split] = dict(dialogues=count, skipped_nonextractive=skipped, duplicate_rows_removed=duplicate_count, conflicting_ids_removed=len(conflicts), validation_dialogue_overlap_removed=leaked)
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    return stats


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='scoring/cross_encoder/config.yaml'); p.add_argument('--data-dir', default='data')
    a = p.parse_args(); print(prepare(a.data_dir, yaml.safe_load(Path(a.config).read_text())))

if __name__ == '__main__': main()
