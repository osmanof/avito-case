import hashlib
import json
from pathlib import Path
from typing import Any
import torch
from torch.utils.data import Dataset


def build_inputs(tokenizer: Any, token_ids: list[int]) -> list[int]:
    """Preserve RoBERTa single-sequence framing across Transformers versions."""
    legacy_builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
    if legacy_builder is not None:
        return legacy_builder(token_ids)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("RoBERTa tokenizer must define BOS and EOS tokens.")
    return [tokenizer.bos_token_id, *token_ids, tokenizer.eos_token_id]


def windows(tokenizer, row, candidate, config):
    prefix = tokenizer.encode(f"Категория: {row['vertical']}\nКандидат: {candidate}\n\n", add_special_tokens=False)
    dialogue = '\n'.join(('Продавец: ' if m['side'] else 'Покупатель: ') + m['text'] for m in row['payload'])
    tokens = tokenizer.encode(dialogue, add_special_tokens=False)
    budget = config['max_length'] - len(prefix) - tokenizer.num_special_tokens_to_add(pair=False)
    if budget <= config['window_overlap']:
        raise ValueError('Candidate prefix leaves insufficient context; increase max_length or shorten external candidates')
    step = budget - config['window_overlap']; result = []
    for start in range(0, max(1, len(tokens)), step):
        result.append(build_inputs(tokenizer, prefix + tokens[start:start + budget]))
        if start + budget >= len(tokens): break
    return result


class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, config):
        self.rows = rows
        fingerprint = dict(rows=rows, tokenizer=tokenizer.name_or_path, vocabulary=tokenizer.get_vocab(), special=tokenizer.special_tokens_map, max_length=config['max_length'], overlap=config['window_overlap'], version=1)
        digest = hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        directory = Path(config['cache_dir']); directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{digest}.json'
        if path.exists():
            self.items = json.loads(path.read_text())
        else:
            self.items = [dict(row=i, candidate=c, label=(int(c == r['target']) if 'target' in r else None), windows=windows(tokenizer, r, c, config)) for i, r in enumerate(rows) for c in r['candidates']]
            temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(self.items, ensure_ascii=False)); temp.replace(path)
    def __len__(self): return len(self.items)
    def __getitem__(self, index): return self.items[index]


class Collator:
    def __init__(self, tokenizer): self.tokenizer = tokenizer
    def __call__(self, items):
        sequences = []; owners = []
        for i, item in enumerate(items):
            sequences.extend({'input_ids': w, 'attention_mask': [1] * len(w)} for w in item['windows'])
            owners.extend([i] * len(item['windows']))
        batch = dict(self.tokenizer.pad(sequences, padding=True, return_tensors='pt'))
        batch['owners'] = torch.tensor(owners); batch['n_candidates'] = len(items)
        labels = None if items[0]['label'] is None else torch.tensor([x['label'] for x in items], dtype=torch.float32)
        return batch, labels, items


def load_rows(path):
    with open(path, encoding='utf-8') as f: return [json.loads(line) for line in f if line.strip()]
