"""Small shared utilities; no training or inference side effects."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

VERTICALS = ('Goods', 'Realty', 'Services', 'Transport')
DEFAULT_CONFIG = Path(__file__).with_name('config.yaml')


def config_parser(description):
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                   help='Override any YAML parameter; repeatable')
    return p


def read_config(args):
    cfg = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, value = item.split('=', 1)
        if key not in cfg:
            raise ValueError(f'Unknown config key: {key}')
        cfg[key] = yaml.safe_load(value)
    return cfg


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=[torch.cuda.get_rng_state()] if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        # Single GPU training; migrate the original GPU's RNG to the new GPU.
        torch.cuda.set_rng_state(state['cuda'][0].cpu())


def device_and_precision(cfg):
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; --set device=cpu --set precision=fp32 for CPU smoke only')
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else 0)
    if not 0 <= cfg['presence_threshold'] <= 1:
        raise ValueError('presence_threshold must be between 0 and 1')
    if cfg['precision'] == 'bf16':
        if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 requires a supported CUDA GPU')
    elif cfg['precision'] != 'fp32':
        raise ValueError('precision must be bf16 or fp32')
    return device
