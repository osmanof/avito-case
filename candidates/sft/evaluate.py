"""Generate on all validation rows and score exact price strings per vertical."""
import argparse
from pathlib import Path

from common import ROOT, read_csv, score_predictions, write_json
from inference import (add_inference_args, generate_predictions, read_predictions,
                       write_predictions)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT.parents[1] / 'data/val.csv')
    p.add_argument('--persistent-dir', type=Path, default=Path('persistent_volume'))
    p.add_argument('--output-dir', type=Path, help='Defaults to persistent_volume/evaluation/<adapter name>')
    p.add_argument('--save-every', type=int, default=100, help='Save a snapshot every N completed dialogs')
    p.add_argument('--predictions-csv', type=Path, help='Score previously generated predictions without loading model')
    add_inference_args(p)
    p.set_defaults(batch_size=16, dtype='bf16', device='cuda')
    p.add_argument('--resume', action='store_true', help='Resume saved row predictions without regenerating completed rows')
    args = p.parse_args()
    if args.save_every < 1: p.error('--save-every must be positive')
    run_name = args.adapter.name if args.adapter else 'from-csv'
    args.output_dir = args.output_dir or args.persistent_dir / 'evaluation' / run_name
    args.cache_dir = args.cache_dir or args.persistent_dir / 'hf_cache'
    print(f'Persistent output: {args.output_dir.resolve()}')
    import fcntl
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.inference.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: p.error('Another evaluation is writing to this output directory')
        evaluate(args)


def evaluate(args):
    from prediction_store import atomic_json
    args.inference_dir = args.output_dir
    atomic_json(args.output_dir / 'evaluation_config.json',
                {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    rows = read_csv(args.input, labeled=True)
    predictions = (read_predictions(args.predictions_csv, rows) if args.predictions_csv
                   else generate_predictions(rows, args))
    write_predictions(args.output_dir / 'val_predictions.csv', predictions)
    texts = [prediction['prediction'] for prediction in predictions]
    metrics = score_predictions(rows, texts)
    metrics['generation_without_eos'] = sum(str(pred.get('terminated')).lower() == 'false' for pred in predictions)
    atomic_json(args.output_dir / 'metrics.json', metrics)
    print(f"Macro exact-extraction F1: {metrics['macro_f1']:.6f}")
    print(f"Exact match: {metrics['exact_match']:.6f}")
    for vertical, result in metrics['per_vertical'].items():
        print(f"  {vertical}: F1={result['f1']:.6f}  P={result['P']} T={result['T']} C={result['C']}")



if __name__ == '__main__':
    main()
