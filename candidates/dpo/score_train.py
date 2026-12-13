"""EOS-inclusive SFT Final teacher forcing on train proposals, not validation."""
import argparse
from pathlib import Path

from sft_bridge import ROOT,default_adapter,require_sft_final
from prediction_store import hash_file,adapter_fingerprint,atomic_json
import teacher_forced


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mining-dir',type=Path,required=True)
    p.add_argument('--adapter',type=Path,default=default_adapter())
    p.add_argument('--device',default='cuda');p.add_argument('--dtype',default='bf16')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'persistent_volume/hf_cache')
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args();require_sft_final(a.adapter);output=a.mining_dir/'scoring';output.mkdir(parents=True,exist_ok=True)
    parser_args=argparse.Namespace(input=a.mining_dir/'scoring_train.csv',candidates=a.mining_dir/'train_candidates.jsonl',
        adapter=a.adapter,model='Qwen/Qwen3-4B-Instruct-2507',cache_dir=a.cache_dir,output_dir=output,
        mode='cache',batch_size=a.batch_size,max_batch_tokens=16384,dtype=a.dtype,readout_dtype='fp32',device=a.device,
        local_files_only=False,resume=(output/'manifest.json').exists(),save_every=100,check_dialogs=3,
        check_atol=None,check_max_prompt=1024,prefix_chunk_size=512,mps_memory_fraction=1.,limit=0)
    import fcntl
    with (output/'.scoring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        teacher_forced.run(parser_args)
        generic=output/'qwen_teacher_forced_val_scores.jsonl'
        generic.replace(output/'train_candidate_scores.jsonl')
        atomic_json(output/'provenance.json',dict(source='derived train.csv ONLY',external_llm_api=False,training=False,
              input_sha256=hash_file(parser_args.input),candidates_sha256=hash_file(parser_args.candidates),
              scores_sha256=hash_file(output/'train_candidate_scores.jsonl'),adapter_sha256=adapter_fingerprint(a.adapter)))


if __name__=='__main__':main()
