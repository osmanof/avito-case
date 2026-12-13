"""Durable per-row prediction journal, bound to data/model/prompt fingerprints."""
from __future__ import annotations

import hashlib
import csv
import shutil
import json
import os
from pathlib import Path


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def adapter_fingerprint(path: Path) -> str:
    files = [path / 'adapter_config.json', *sorted(path.glob('adapter_model*.safetensors')),
             *sorted(path.glob('adapter_model*.bin'))]
    if len(files) < 2 or not files[0].is_file():
        raise ValueError(f'Adapter files missing: {path}')
    return fingerprint({p.name: hash_file(p) for p in files})


def atomic_json(path: Path, data) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    temporary.replace(path)


def atomic_predictions(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['row_index', 'chat_id', 'vertical', 'prediction',
                                              'terminated', 'generated_tokens'])
        writer.writeheader(); writer.writerows(records)
        f.flush(); os.fsync(f.fileno())
    temporary.replace(path)


class PredictionStore:
    def __init__(self, directory: Path, manifest: dict, rows: list[dict], *, resume: bool):
        directory.mkdir(parents=True, exist_ok=True)
        self.rows = {r['row_index']: r for r in rows}
        self.records = {}
        self.path = directory / 'predictions.partial.jsonl'
        meta = directory / 'inference_manifest.json'
        if meta.exists():
            if not resume:
                raise ValueError('Prediction state exists: use --resume or a different --output-dir')
            if json.loads(meta.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Resume fingerprint mismatch: input, prompt, adapter or generation settings changed')
        else:
            if resume: raise ValueError('No inference state to resume')
            if self.path.exists(): raise ValueError('Journal exists without a manifest')
            atomic_json(meta, manifest)
        if self.path.exists():
            self._recover()

    def validate(self, record: dict) -> None:
        if type(record.get('row_index')) is not int:
            raise ValueError('row_index must be an integer')
        row = self.rows.get(record.get('row_index'))
        if row is None or any(row[k] != record.get(k) for k in ('chat_id', 'vertical')):
            raise ValueError('Journal row identity mismatch')
        if (not isinstance(record.get('prediction'), str) or type(record.get('terminated')) is not bool
                or type(record.get('generated_tokens')) is not int or record['generated_tokens'] < 0):
            raise ValueError('Invalid prediction journal record')

    def _recover(self):
        # A killed write can leave one torn final line; never ignore corruption in the middle.
        with self.path.open('rb+') as f:
            lines = f.readlines()
            offset = 0
            for index, line in enumerate(lines):
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if index != len(lines) - 1 or line.endswith(b'\n'):
                        raise ValueError('Corrupt prediction journal') from None
                    f.truncate(offset); break
                self.validate(record)
                key = record['row_index']
                if key in self.records and self.records[key] != record:
                    raise ValueError('Conflicting duplicate journal row')
                self.records[key] = record
                offset += len(line)
                if index == len(lines) - 1 and not line.endswith(b'\n'):
                    f.seek(0, 2); f.write(b'\n'); f.flush(); os.fsync(f.fileno())

    def append(self, records: list[dict]):
        pending_by_key = {}
        for record in records:
            self.validate(record)
            key = record['row_index']
            if key in self.records:
                if self.records[key] != record: raise ValueError('Prediction already saved with a different answer')
            else:
                if key in pending_by_key and pending_by_key[key] != record:
                    raise ValueError('Conflicting duplicate in batch')
                pending_by_key[key] = record
        pending = list(pending_by_key.values())
        if not pending: return
        with self.path.open('a', encoding='utf-8') as f:
            f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in pending))
            f.flush(); os.fsync(f.fileno())
        self.records.update({r['row_index']: r for r in pending})

    def snapshot(self, count: int, stats: dict, *, final: bool = False) -> Path:
        from common import score_predictions
        if count < 1 or count > len(self.records): raise ValueError('Invalid snapshot count')
        root = self.path.parent
        name = 'final' if final else f'{count:06d}'
        destination = root / 'snapshots' / name
        if (destination / 'snapshot.json').exists(): return destination
        temporary = root / 'snapshots' / ('.' + name + '.tmp')
        if temporary.exists(): shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        # First N durable records by processing order, exported in original CSV order.
        keys = set(list(self.records)[:count])
        rows = [row for index, row in self.rows.items() if index in keys]
        predictions = [self.records[row['row_index']] for row in rows]
        atomic_predictions(temporary / 'predictions.csv', predictions)
        metrics = score_predictions(rows, [p['prediction'] for p in predictions]) if all('target' in r for r in rows) else {}
        metrics.update(partial=count < len(self.rows), evaluated_rows=count, total_rows=len(self.rows))
        atomic_json(temporary / 'metrics.json', metrics)
        atomic_json(temporary / 'stats.json', dict(stats, completed=count, total=len(self.rows)))
        metadata = {'completed': count, 'total': len(self.rows), 'final': final,
                    'directory': str(destination.relative_to(root))}
        atomic_json(temporary / 'snapshot.json', metadata)
        temporary.rename(destination)  # A snapshot appears only after all files are durable.
        atomic_json(root / 'latest_snapshot.json', metadata)
        return destination

    def recover_snapshots(self, interval: int, stats: dict):
        if interval < 1: raise ValueError('save_every must be positive')
        for count in range(interval, len(self.records) + 1, interval):
            self.snapshot(count, stats)

    def ordered(self, rows: list[dict]) -> list[dict]:
        if len(self.records) != len(rows): raise ValueError('Inference is not complete')
        return [self.records[r['row_index']] for r in rows]
