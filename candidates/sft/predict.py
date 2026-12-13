"""Generate predictions for test.csv and write answer.csv in original row order."""
import argparse
import csv
import os
from pathlib import Path

from common import ROOT, read_csv
from inference import add_inference_args, generate_predictions, write_predictions


def write_answer(path: Path, rows: list[dict], predictions: list[dict]) -> None:
    if len(rows) != len(predictions):
        raise ValueError('Prediction count mismatch')
    if len({row['chat_id'] for row in rows}) != len(rows):
        raise ValueError('Test chat_id must be unique: task requires exactly one row per chat_id')
    for row, pred in zip(rows, predictions):
        if str(row['chat_id']) != str(pred['chat_id']) or row['row_index'] != pred['row_index']:
            raise ValueError('Prediction order mismatch')
        if not isinstance(pred.get('prediction'), str) or pred['prediction'] == '':
            raise ValueError(f"Empty or invalid prediction for chat_id={row['chat_id']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['chat_id', 'target_price'])
        writer.writeheader()
        for row, pred in zip(rows, predictions):
            writer.writerow({'chat_id': row['chat_id'], 'target_price': pred['prediction']})
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)



def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT.parents[1] / 'data/test.csv')
    p.add_argument('--output', type=Path)
    p.add_argument('--persistent-dir', type=Path, default=Path('persistent_volume'))
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    add_inference_args(p)
    p.set_defaults(batch_size=16, dtype='bf16', device='cuda')
    args = p.parse_args()
    if args.save_every < 1:
        p.error('--save-every must be positive')
    if not args.adapter:
        p.error('--adapter is required')
    args.output_dir = args.output_dir or args.persistent_dir / 'test_predictions' / args.adapter.name
    args.output = args.output or args.output_dir / 'answer.csv'
    args.cache_dir = args.cache_dir or args.persistent_dir / 'hf_cache'
    args.inference_dir = args.output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.output_dir / '.inference.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('Another process is writing to this output directory')
        predict(args)


def predict(args) -> None:
    rows = read_csv(args.input, labeled=False)
    predictions = generate_predictions(rows, args)
    write_predictions(args.output.with_name(args.output.stem + '_details.csv'), predictions)
    write_answer(args.output, rows, predictions)
    print(f'Wrote {len(predictions)} rows to {args.output}')


if __name__ == '__main__':
    main()
