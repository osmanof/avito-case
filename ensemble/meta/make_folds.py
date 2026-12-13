"""Standalone entry point for the original nested fold generation."""
import argparse
from pathlib import Path
import numpy as np
from .common import config,jsonl,write_json
from .splits import splits

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='ensemble/meta/config.yaml');p.add_argument('--documents',required=True);a=p.parse_args();cfg=config(a.config);documents=jsonl(a.documents);out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    folds=splits(documents,np.arange(len(documents)),cfg['cv']['outer_splits'],cfg['seed'])
    inner_splits={i:splits(documents,train,cfg['cv']['inner_splits'],cfg['seed']+i+1) for i,(train,_) in enumerate(folds)}
    fold_ids={documents[int(i)]['chat_id']:fold for fold,(_,holdout) in enumerate(folds) for i in holdout}
    assert len(fold_ids)==len(documents)
    split_record=dict(assignments=fold_ids,outer=[dict(train=[documents[int(i)]['chat_id'] for i in train],holdout=[documents[int(i)]['chat_id'] for i in holdout]) for train,holdout in folds],inner={str(fold):[dict(train=[documents[int(i)]['chat_id'] for i in train],holdout=[documents[int(i)]['chat_id'] for i in valid]) for train,valid in values] for fold,values in inner_splits.items()})
    write_json(out/'folds.json',split_record)

if __name__=='__main__':main()
