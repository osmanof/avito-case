import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoConfig, AutoModel
import yaml
from .dataset import PairDataset, Collator, load_rows
from .metrics import compute_metrics
from .model import Verifier


def score(model, dataset, tokenizer, config, device):
    loader = DataLoader(dataset, batch_size=config['microbatch_size'], shuffle=False, collate_fn=Collator(tokenizer))
    scores = [[] for _ in dataset.rows]; model.eval()
    with torch.inference_mode():
        for batch, _, items in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                values = model(**batch).float().cpu().tolist()
            for item, value in zip(items, values): scores[item['row']].append(value)
    return scores


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    config = checkpoint['config']
    backbone = checkpoint.get('backbone_config')
    if backbone:
        backbone = dict(backbone); model_type = backbone.pop('model_type')
        encoder = AutoModel.from_config(AutoConfig.for_model(model_type, **backbone))
        model = Verifier(config, encoder=encoder)
    else:
        model = Verifier(config)
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    model.to(device)
    tokenizer_path = Path(path).parent/'tokenizer'
    return model, AutoTokenizer.from_pretrained(tokenizer_path if tokenizer_path.exists() else config['model_name']), config


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--data', default='scoring/cross_encoder/prepared/val.jsonl'); p.add_argument('--output', default='scoring/cross_encoder/output/validation.json')
    a = p.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer, config = load_checkpoint(a.checkpoint, device); rows = load_rows(a.data)
    result = compute_metrics(rows, score(model, PairDataset(rows, tokenizer, config), tokenizer, config, device), config['verticals'])
    Path(a.output).parent.mkdir(parents=True, exist_ok=True); Path(a.output).write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
