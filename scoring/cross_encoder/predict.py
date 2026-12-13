import argparse
import csv
import json
import math
from pathlib import Path
import torch
from .candidate_generator import generate
from .dataset import PairDataset
from .evaluate import load_checkpoint, score
from .prepare_data import read_csv


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--data', default='data/test.csv'); p.add_argument('--external-candidates'); p.add_argument('--output-dir', default='scoring/cross_encoder/predictions')
    a = p.parse_args(); rows = list(read_csv(a.data, labeled=False)); external = None
    if a.external_candidates:
        external = {}
        with open(a.external_candidates, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line); key = str(r['chat_id']); values = r['candidates']
                if key in external or not values or any(not isinstance(c, str) or not c for c in values): raise ValueError('Invalid/duplicate external candidate record')
                external[key] = list(dict.fromkeys(values))
        if set(external) != {r['chat_id'] for r in rows}: raise ValueError('External chat IDs must exactly match input CSV')
    for row in rows: row['candidates'] = external[row['chat_id']] if external is not None else [c.text for c in generate(row['payload'])]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model, tokenizer, config = load_checkpoint(a.checkpoint, device)
    scores = score(model, PairDataset(rows, tokenizer, config), tokenizer, config, device)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out/'candidate_scores.jsonl').open('w', encoding='utf-8') as f, (out/'predictions.csv').open('w', encoding='utf-8', newline='') as g:
        writer = csv.writer(g); writer.writerow(['chat_id', 'target_price'])
        for row, values in zip(rows, scores):
            winner = max(range(len(values)), key=values.__getitem__); writer.writerow([row['chat_id'], row['candidates'][winner]])
            for candidate, value in zip(row['candidates'], values):
                sigmoid = math.exp(-max(0, -value)) / (1 + math.exp(-abs(value)))
                f.write(json.dumps(dict(chat_id=row['chat_id'], vertical=row['vertical'], candidate=candidate, logit=value, score=sigmoid), ensure_ascii=False) + '\n')

if __name__ == '__main__': main()
