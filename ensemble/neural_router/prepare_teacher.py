"""Build validation TF features from the original old-pool scorer outputs."""
import argparse
from pathlib import Path
from ensemble.meta.common import jsonl,write_json
from .prepare import read_csv
from .inference_data import teacher_frame_from_scores

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--final',required=True);p.add_argument('--checkpoint-2400',required=True);p.add_argument('--span',required=True);p.add_argument('--scores',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 rows=read_csv(a.input);experts={n:{r['chat_id']:r for r in read_csv(path)} for n,path in [('final',a.final),('checkpoint_2400',a.checkpoint_2400)]};spans={r['chat_id']:r for r in jsonl(a.span)}
 frame,schema=teacher_frame_from_scores(rows,experts,spans,jsonl(a.scores));out=Path(a.output);out.mkdir(parents=True,exist_ok=True);frame.to_pickle(out/'pairs_with_teacher.pkl');write_json(out/'feature_schema.json',schema)
if __name__=='__main__':main()
