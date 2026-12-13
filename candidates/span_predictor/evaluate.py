"""Evaluate a saved full checkpoint on validation, preserving exact strings."""
from pathlib import Path

from transformers import AutoTokenizer

from dataset import SpanDataset
from engine import export_results, load_model, run_inference, verify_prepared
from utils import config_parser, device_and_precision, read_config


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    runtime = read_config(args)
    device = device_and_precision(runtime)
    model, state = load_model(args.checkpoint, device)
    cfg = dict(state['config'])
    for key in ('device','precision','microbatch_size','window_batch_size','num_workers','prepared_dir','cache_dir','top_k','presence_threshold'):
        cfg[key] = runtime[key]
    model.cfg = cfg
    manifest = verify_prepared(cfg)
    if manifest != state['manifest']:
        raise ValueError('Prepared data differs from the training checkpoint')
    del state
    tokenizer = AutoTokenizer.from_pretrained(Path(cfg['prepared_dir'])/'tokenizer', local_files_only=True)
    dataset = SpanDataset(Path(cfg['prepared_dir'])/'val.jsonl', cfg)
    results, metrics = run_inference(model, dataset, cfg, tokenizer.pad_token_id)
    output = args.output or Path(runtime['output_dir'])/'evaluation'
    export_results(output, results, metrics)
    import json
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
