"""Convert original CSVs to native conversational SFT data, optionally audit tokens."""
import argparse
from pathlib import Path

from common import (MODEL_ID, ROOT, encode_dataset, load_tokenizer, messages_for,
                    read_csv, split_summary, write_json, write_jsonl)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT.parents[1] / 'data')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'prepared')
    p.add_argument('--tokenize', action='store_true', help='Download tokenizer only, never model weights')
    p.add_argument('--tokenizer', default=MODEL_ID)
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--overflow', choices=('skip', 'error'), default='skip')
    args = p.parse_args()
    tokenizer = load_tokenizer(args.tokenizer, local_files_only=args.local_files_only) if args.tokenize else None
    report = {}
    for split in ('train', 'val', 'test'):
        labeled = split != 'test'
        rows = read_csv(args.data_dir / f'{split}.csv', labeled=labeled)
        records = [{'messages': messages_for(row, labeled=labeled)} for row in rows]
        write_jsonl(args.output_dir / f'{split}.jsonl', records)
        write_jsonl(args.output_dir / f'{split}_index.jsonl', [
            {key: row[key] for key in ('row_index', 'chat_id', 'vertical')} for row in rows])
        report[split] = split_summary(rows, labeled=labeled)
        if tokenizer is not None and labeled:
            features, token_report = encode_dataset(records, tokenizer, args.max_length, overflow=args.overflow)
            write_jsonl(args.output_dir / f'{split}_tokenized.jsonl', features)
            report[split]['tokenization'] = token_report
        print(split, report[split]['rows'], 'rows')
    if tokenizer is not None:
        tokenizer.save_pretrained(args.output_dir / 'tokenizer')
    write_json(args.output_dir / 'report.json', report)


if __name__ == '__main__':
    main()
