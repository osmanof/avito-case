"""Frozen SFT Final generation on audited TRAIN. No DPO/training is invoked."""
import argparse
import json
from pathlib import Path

from sft_bridge import ROOT,default_adapter,require_sft_final
from common import read_csv
from inference import add_inference_args,generate_predictions,write_predictions
from prediction_store import adapter_fingerprint,hash_file,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    add_inference_args(p)
    p.set_defaults(adapter=default_adapter(),batch_size=16,dtype='bf16',device='cuda',merge_adapter=False)
    p.add_argument('--resume',action='store_true');p.add_argument('--save-every',type=int,default=100)
    a=p.parse_args()
    require_sft_final(a.adapter)
    if a.merge_adapter:raise ValueError('Keep the original SFT adapter unmerged for mining')
    a.cache_dir=a.cache_dir or ROOT/'persistent_volume/hf_cache'
    a.inference_dir=a.output_dir
    rows=read_csv(a.input,labeled=False)
    if any('source_row_index' not in r or r['chat_id']!=r.get('prompt_id',r['chat_id']) for r in rows):raise ValueError('Expected derived audited train rows')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (a.output_dir/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        predictions=generate_predictions(rows,a)
        write_predictions(a.output_dir/'train_final_predictions.csv',predictions)
        atomic_json(a.output_dir/'provenance.json',dict(input_sha256=hash_file(a.input),adapter_sha256=adapter_fingerprint(a.adapter),
                    model=a.model,merged=False,source='audited train.csv',external_llm_api=False,training=False,
                    output_sha256=hash_file(a.output_dir/'train_final_predictions.csv')))


if __name__=='__main__':main()
