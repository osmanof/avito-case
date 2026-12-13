"""Final test-only inference; no test access during training or model selection."""
import json
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import SpanDataset, prepare_row, read_rows
from engine import export_results, load_model, run_inference
from utils import config_parser, device_and_precision, read_config


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--tokenizer', type=Path, help='Local tokenizer directory; useful for relocated checkpoints')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    runtime = read_config(args)
    device = device_and_precision(runtime)
    model, state = load_model(args.checkpoint, device)
    cfg = dict(state['config'])
    for key in ('device','precision','microbatch_size','window_batch_size','num_workers','cache_dir','top_k','presence_threshold'):
        cfg[key] = runtime[key]
    model.cfg = cfg
    del state
    # Tokenizer is saved next to checkpoint links and migrates with the run folder.
    tokenizer_path = args.tokenizer or args.checkpoint.parent / 'tokenizer'
    if args.tokenizer is None and not tokenizer_path.exists():
        tokenizer_path = args.checkpoint.resolve().parents[1] / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    rows = read_rows(args.input or Path(runtime['data_dir'])/'test.csv', labeled=False)
    if len({r['chat_id'] for r in rows}) != len(rows):
        raise ValueError('Test chat_id must be unique')
    output = args.output or Path(runtime['output_dir'])/'test'
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / 'test_prepared.jsonl'
    with prepared.open('w', encoding='utf-8') as f:
        for row in tqdm(rows, desc='Prepare test'):
            f.write(json.dumps(prepare_row(row, tokenizer, cfg), ensure_ascii=False)+'\n')
    dataset = SpanDataset(prepared, cfg)
    results, _ = run_inference(model, dataset, cfg, tokenizer.pad_token_id, calculate_loss=False)
    export_results(output, results)
    print(f'Wrote {len(results)} predictions: {output / "answer.csv"}')


if __name__ == '__main__':
    main()
