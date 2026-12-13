"""Exact offsets, overlapping windows and a band of valid within-message spans."""
import csv
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import VERTICALS


DATA_KEYS = ('max_length', 'overlap', 'max_span_length')


def read_rows(path, labeled):
    with Path(path).open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        required = {'chat_id', 'vertical', 'payload'} | ({'target'} if labeled else set())
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns {required - set(reader.fieldnames or [])}')
        rows = []
        for index, row in enumerate(reader):
            if any(row.get(k) is None for k in required) or row['vertical'] not in VERTICALS:
                raise ValueError(f'{path}: invalid row {index}')
            row['payload'] = json.loads(row['payload'])
            if not isinstance(row['payload'], list) or not all(
                isinstance(m, dict) and type(m.get('side')) is bool and isinstance(m.get('text'), str)
                for m in row['payload']
            ):
                raise ValueError(f'{path}: invalid payload {index}')
            if labeled and not row['target']:
                raise ValueError(f'{path}: empty target {index}')
            if not labeled:
                row.pop('target', None)  # Test labels can never influence features or reports.
            row['row_index'] = index
            rows.append(row)
    if not rows:
        raise ValueError(f'{path}: empty data')
    return rows


def occurrences(messages, target):
    found = set()
    if target == 'NONE':
        return found
    for index, message in enumerate(messages):
        start = 0
        while True:
            pos = message['text'].find(target, start)
            if pos < 0:
                break
            found.add((index, pos, pos + len(target)))
            start = pos + 1
    return found


def prepare_row(row, tokenizer, cfg):
    parts, ranges, cursor = [], [], 0
    for message in row['payload']:
        role = 'Продавец: ' if message['side'] else 'Покупатель: '
        parts.append(role + message['text'] + '\n')
        ranges.append((cursor + len(role), cursor + len(role) + len(message['text'])))
        cursor += len(parts[-1])
    text = ''.join(parts)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded['offset_mapping']
    starts = [r[0] for r in ranges]
    token_info = []
    for k, (s, e) in enumerate(offsets):
        m = bisect_right(starts, s) - 1
        valid = m >= 0 and ranges[m][0] <= s < e <= ranges[m][1]
        if valid:
            # Byte-BPE may map multiple pieces to the same Unicode character.
            start_ok = k == 0 or offsets[k - 1][1] <= s
            end_ok = k + 1 == len(offsets) or offsets[k + 1][0] >= e
            token_info.append([m, s - ranges[m][0], e - ranges[m][0], int(start_ok), int(end_ok)])
        else:
            token_info.append([-1, 0, 0, 0, 0])
    prefix_encoding = tokenizer('Категория: ' + row['vertical'], add_special_tokens=False).encodings[0]
    prefix = prefix_encoding.ids
    special = tokenizer.num_special_tokens_to_add(pair=True)
    capacity = cfg['max_length'] - len(prefix) - special
    if not 0 <= cfg['overlap'] < capacity:
        raise ValueError('overlap must be nonnegative and smaller than body window capacity')
    if not 1 <= cfg['max_span_length'] <= cfg['overlap'] + 1:
        raise ValueError('max_span_length must be <= overlap+1 so window seams cannot lose valid spans')
    windows = []
    ids = encoded['input_ids']
    body_encoding = encoded.encodings[0]
    body_encoding.truncate(capacity, stride=cfg['overlap'])
    for number, body in enumerate([body_encoding, *body_encoding.overflowing]):
        start = number * (capacity - cfg['overlap'])
        stop = start + len(body.ids)
        processed = tokenizer.backend_tokenizer.post_process(prefix_encoding, body, add_special_tokens=True)
        globals_ = []
        body_index = start
        for sequence in processed.sequence_ids:
            globals_.append(body_index if sequence == 1 else -1)
            body_index += int(sequence == 1)
        if body_index != stop:
            raise ValueError('Tokenizer pair postprocessor lost body tokens')
        windows.append(dict(input_ids=processed.ids, globals=globals_, start=start, stop=stop))
    doc = dict(row, windows=windows, token_info=token_info)
    gold = occurrences(row['payload'], row.get('target', 'NONE'))
    doc['gold_occurrences'] = [list(x) for x in sorted(gold)]
    doc['span_status'] = 'unlabeled'
    if 'target' in row:
        if row['target'] == 'NONE':
            status = 'none'
        elif not gold:
            status = 'target_absent'
        else:
            candidates = enumerate_spans(doc, cfg['max_span_length'])
            keys = set(map(tuple, candidates['physical']))
            if gold & keys:
                status = 'ok'
            else:
                begins = {tuple(t[:2]) for t in token_info if t[0] >= 0 and t[3]}
                ends = {(t[0], t[2]) for t in token_info if t[0] >= 0 and t[4]}
                aligned = any((m, s) in begins and (m, e) in ends for m, s, e in gold)
                status = 'span_too_long' if aligned else 'token_boundary'
        doc['span_status'] = status
    return doc


def enumerate_spans(doc, max_span_length):
    """O(windows * length * max_span_length), never an L x L tensor.

    Pick one context-rich owning window per physical (message, char start, char end).
    Ownership depends only on input, never on target. All repeated gold positions remain.
    """
    entries, keys, priorities = [], [], []
    info = np.asarray(doc['token_info'], dtype=np.int64).reshape(-1, 5)
    for w, window in enumerate(doc['windows']):
        glob = np.asarray(window['globals'])
        local = np.flatnonzero(glob >= 0)
        if not len(local):
            continue
        positions = local[:, None] + np.arange(max_span_length)[None, :]
        ss = np.broadcast_to(local[:, None], positions.shape)
        keep = positions < len(glob)
        ss, ee = ss[keep], positions[keep]
        gi, gj = glob[ss], glob[ee]
        keep = gj >= 0
        ss, ee, gi, gj = ss[keep], ee[keep], gi[keep], gj[keep]
        a, b = info[gi], info[gj]
        keep = (a[:, 0] >= 0) & (a[:, 0] == b[:, 0]) & (a[:, 3] == 1) & (b[:, 4] == 1) & (b[:, 2] > a[:, 1])
        ss, ee, gi, gj, a, b = ss[keep], ee[keep], gi[keep], gj[keep], a[keep], b[keep]
        entries.append(np.stack([np.full(len(ss), w), ss, ee], axis=1))
        keys.append(np.stack([a[:, 0], a[:, 1], b[:, 2]], axis=1))
        priorities.append(np.minimum(gi - window['start'], window['stop'] - 1 - gj))
    if not entries:
        return dict(indices=np.empty((0, 3), dtype=np.int64), physical=np.empty((0, 3), dtype=np.int64), gold=np.zeros(0, bool))
    entries, keys, priority = np.concatenate(entries), np.concatenate(keys), np.concatenate(priorities)
    order = np.lexsort((entries[:, 0], -priority, keys[:, 2], keys[:, 1], keys[:, 0]))
    ordered = keys[order]
    unique = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    chosen = order[unique]
    entries, keys = entries[chosen], keys[chosen]
    gold = set(map(tuple, doc['gold_occurrences']))
    matches = np.zeros(len(keys), dtype=bool)
    for message, start, end in gold:
        matches |= (keys[:, 0] == message) & (keys[:, 1] == start) & (keys[:, 2] == end)
    return dict(indices=entries, physical=keys, gold=matches)


class SpanDataset(Dataset):
    def __init__(self, path, cfg, limit=0):
        self.docs = []
        with Path(path).open(encoding='utf-8') as f:
            for line in f:
                self.docs.append(json.loads(line))
                if limit and len(self.docs) >= limit:
                    break
        self.cfg = cfg
        if not self.docs:
            raise ValueError(f'Empty prepared dataset: {path}')

    def __len__(self):
        return len(self.docs)

    @lru_cache(maxsize=32)
    def __getitem__(self, index):
        doc = self.docs[index]
        return doc, enumerate_spans(doc, self.cfg['max_span_length'])

    def lengths(self):
        return [sum(len(w['input_ids']) for w in d['windows']) for d in self.docs]


def collate(items, pad_token_id, vertical_weights=None):
    docs, candidates = zip(*items)
    windows = [w for doc in docs for w in doc['windows']]
    length = max(len(w['input_ids']) for w in windows)
    ids = np.full((len(windows), length), pad_token_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    window_doc, span_doc, indices, gold = [], [], [], []
    shift = 0
    for d, (doc, spans) in enumerate(items):
        for w in doc['windows']:
            n = len(w['input_ids'])
            ids[shift, :n] = w['input_ids']
            mask[shift, :n] = 1
            window_doc.append(d)
            shift += 1
        ix = spans['indices'].copy()
        ix[:, 0] += shift - len(doc['windows'])
        indices.append(ix)
        gold.append(spans['gold'])
        span_doc.extend([d] * len(ix))
    active = [bool(s['gold'].any()) and d.get('target', 'NONE') != 'NONE' for d,s in items]
    batch = dict(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask),
                span_active=torch.tensor(active), has_active_spans=any(active),
                window_doc=torch.tensor(window_doc), span_doc=torch.tensor(span_doc, dtype=torch.long),
                indices=torch.from_numpy(np.concatenate(indices)), gold=torch.from_numpy(np.concatenate(gold)),
                presence=torch.tensor([float(d.get('target', 'NONE') != 'NONE') for d in docs]),
                docs=docs, candidates=candidates)
    if vertical_weights is not None:
        batch['loss_weights'] = torch.tensor([vertical_weights[d['vertical']] for d in docs], dtype=torch.float32)
    return batch


def move_batch(batch, device):
    """Only tensors move; exact text/physical span metadata stays on CPU."""
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}
