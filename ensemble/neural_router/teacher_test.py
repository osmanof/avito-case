"""Use validated frozen SFT scorer on unlabeled inputs; prompts/scoring stay unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scoring/teacher_forcing'))
import teacher_forced
read_original=teacher_forced.read_csv
enrich_original=teacher_forced.enrich

def enrich_safe(texts,scores):
    if len(texts)!=1:return enrich_original(texts,scores)
    assert texts==['NONE']
    return [dict(candidate_index=0,text='NONE',**scores[0],softmax_sequence_logprob=1.,softmax_mean_logprob=1.,rank_sequence_logprob=1,rank_mean_logprob=1,sequence_logprob_minus_none=0.,sequence_margin_to_best_other=None)]

def read_unlabeled(path,labeled=True):
    return read_original(path,labeled=False)

if __name__=='__main__':
    teacher_forced.read_csv=read_unlabeled
    teacher_forced.enrich=enrich_safe
    teacher_forced.main()
