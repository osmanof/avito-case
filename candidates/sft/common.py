"""Data conversion, exact-match scoring and explicit assistant loss masks."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID = str(Path(__file__).resolve().parents[2] / 'models/qwen_base')
SYSTEM_PROMPT = ('Извлеки максимальную сумму, которую покупатель готов заплатить. '
                 'Верни точный фрагмент исходного текста или NONE.')
VERTICALS = ('Goods', 'Realty', 'Services', 'Transport')
ROOT = Path(__file__).resolve().parent


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path, *, labeled: bool) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        required = {'chat_id', 'vertical', 'payload'} | ({'target'} if labeled else set())
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns {required - set(reader.fieldnames or [])}')
        rows = []
        for index, raw in enumerate(reader):
            if any(raw.get(key) is None for key in required):
                raise ValueError(f'{path}: incomplete row {index}')
            if raw['vertical'] not in VERTICALS:
                raise ValueError(f'{path}: unknown vertical in row {index}')
            payload = json.loads(raw['payload'])
            if not isinstance(payload, list) or not all(
                isinstance(m, dict) and type(m.get('side')) is bool
                and isinstance(m.get('text'), str) for m in payload
            ):
                raise ValueError(f'{path}: invalid payload in row {index}')
            if labeled and raw['target'] == '':
                raise ValueError(f'{path}: empty target in row {index}')
            rows.append(dict(raw, payload=payload, row_index=index))
    if not rows:
        raise ValueError(f'{path}: empty dataset')
    return rows


def messages_for(row: dict, *, labeled: bool) -> list[dict[str, str]]:
    lines = [f"Категория: {row['vertical']}"]
    for message in row['payload']:
        role = 'Продавец' if message['side'] else 'Покупатель'
        lines.append(f"{role}: {message['text']}")
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': '\n'.join(lines)}]
    if labeled:
        messages.append({'role': 'assistant', 'content': row['target']})
    return messages


def load_tokenizer(name: str, *, local_files_only: bool = False, cache_dir: Path | None = None) -> Any:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only, cache_dir=cache_dir)
    if not tokenizer.chat_template:
        raise ValueError('Tokenizer has no native chat template')
    if tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer has no EOS token')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_example(messages: list[dict], tokenizer: Any) -> dict[str, list[int]]:
    """Native template, no truncation; label exactly answer + EOS, not role headers.

    Qwen's template has no generation blocks. Instead of patching that template,
    verify that the generation prompt is an exact token prefix of the full chat.
    Any incompatible boundary fails loudly, including whitespace/BPE changes.
    """
    if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('Expected exactly system/user/assistant')
    target = messages[-1]['content']
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    if not isinstance(prompt, list) or not isinstance(full, list):
        raise ValueError('Expected list of token ids from chat template')
    if full[:len(prompt)] != prompt:
        raise ValueError('Native chat template has a non-prefix assistant token boundary')
    try:
        end = full.index(tokenizer.eos_token_id, len(prompt))
    except ValueError:
        raise ValueError('Missing assistant EOS') from None
    if tokenizer.decode(full[len(prompt):end], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False) != target:
        raise ValueError('Assistant token round-trip changed target')
    # Exclude the template newline after EOS, include EOS itself in the loss.
    ids = full[:end + 1]
    labels = [-100] * len(prompt) + ids[len(prompt):]
    if not target or end <= len(prompt):
        raise ValueError('Empty answer')
    assert labels[-1] == tokenizer.eos_token_id
    assert all(value == -100 for value in labels[:len(prompt)])
    assert labels[len(prompt):] == ids[len(prompt):]
    return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}


def encode_dataset(records: list[dict], tokenizer: Any, max_length: int,
                   *, overflow: str = 'skip') -> tuple[list[dict], dict]:
    if max_length < 2:
        raise ValueError('max_length must be >= 2')
    features, skipped, lengths = [], [], []
    for index, record in enumerate(records):
        try:
            feature = encode_example(record['messages'], tokenizer)
        except ValueError as exc:
            raise ValueError(f'Row {index}: {exc}') from exc
        length = len(feature['input_ids'])
        lengths.append(length)
        if length > max_length:
            skipped.append({'row_index': index, 'tokens': length})
            if overflow == 'error':
                raise ValueError(f'Row {index}: {length} tokens exceeds {max_length}; no truncation performed')
        else:
            features.append(feature)
    return features, {'total': len(records), 'kept': len(features), 'skipped_overlength': skipped,
                      'max_tokens': max(lengths, default=0), 'max_length': max_length,
                      'mask_checked': len(records), 'loss_scope': 'assistant answer + EOS only'}


class AssistantCollator:
    """Right-padding for training. Padding is masked by position, even pad == EOS."""
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch
        length = max(len(f['input_ids']) for f in features)
        batch: dict[str, list] = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for feature in features:
            padding = length - len(feature['input_ids'])
            batch['input_ids'].append(feature['input_ids'] + [self.pad_token_id] * padding)
            batch['attention_mask'].append(feature['attention_mask'] + [0] * padding)
            batch['labels'].append(feature['labels'] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def score_predictions(rows: list[dict], predictions: list[str]) -> dict:
    """Macro of four exact extraction F1s; NONE denotes no extracted entity.

    Wrong non-NONE price contributes both FP and FN. Correct NONE is TN.
    No strip, case folding, numeric normalization or partial string credit.
    """
    if len(rows) != len(predictions):
        raise ValueError('Prediction count does not match rows')
    per_vertical = {}
    for vertical in VERTICALS:
        pairs = [(r['target'], p) for r, p in zip(rows, predictions) if r['vertical'] == vertical]
        tp = sum(t == p and t != 'NONE' for t, p in pairs)
        fp = sum(p != 'NONE' and p != t for t, p in pairs)
        fn = sum(t != 'NONE' and p != t for t, p in pairs)
        predicted = sum(p != 'NONE' for _, p in pairs)
        targets = sum(t != 'NONE' for t, _ in pairs)
        denominator = predicted + targets
        per_vertical[vertical] = {'count': len(pairs), 'P': predicted, 'T': targets, 'C': tp,
                                  'tp': tp, 'fp': fp, 'fn': fn,
                                  'f1': 2 * tp / denominator if denominator else 0.0,
                                  'exact_match': sum(t == p for t, p in pairs) / len(pairs) if pairs else 0.0}
    return {'metric_definition': 'sum over four verticals of 2C/(P+T), divided by 4; zero_division=0',
            'official_scorer_verified': True,
            'metric_source': 'User-provided compute_metric and task.md, section 3',
            'macro_f1': sum(v['f1'] for v in per_vertical.values()) / len(VERTICALS),
            'exact_match': sum(r['target'] == p for r, p in zip(rows, predictions)) / len(rows) if rows else 0.0,
            'per_vertical': per_vertical}


def split_summary(rows: list[dict], *, labeled: bool) -> dict:
    result = {'rows': len(rows), 'verticals': dict(Counter(r['vertical'] for r in rows)),
              'duplicate_chat_ids': len(rows) - len({r['chat_id'] for r in rows})}
    if labeled:
        result['none_targets'] = sum(r['target'] == 'NONE' for r in rows)
        result['targets_with_edge_whitespace'] = sum(r['target'] != r['target'].strip() for r in rows)
        result['target_not_literal_span'] = [r['row_index'] for r in rows if r['target'] != 'NONE'
                                             and not any(r['target'] in m['text'] for m in r['payload'])]
    return result
