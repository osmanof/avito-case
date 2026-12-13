"""Turn complete TRAIN mining into hard, balanced DPO pairs; never invent missing scores."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from sft_bridge import ROOT,default_adapter,require_sft_final
from common import load_tokenizer,messages_for
from teacher_forced import prepare_dialog
from prediction_store import adapter_fingerprint,hash_file,atomic_json
from audit import audit_rows,read_train,dump_jsonl,digest
from balance import balanced_select
from selection import one_per_dialogue,diagnostics,markdown


def jsonl(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(line) for line in f]


def quantiles(values):
    import numpy as np
    return {str(q):float(np.percentile(values,q)) for q in (0,10,25,50,75,90,100)} if values else {}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,default=ROOT/'data/train.csv')
    p.add_argument('--mining-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--adapter',type=Path,default=default_adapter());p.add_argument('--max-gap',type=float,default=3.)
    p.add_argument('--max-pairs',type=int,default=6000);p.add_argument('--max-sequence-length',type=int,default=16384)
    p.add_argument('--vertical-cap',type=float,default=.35);p.add_argument('--type-cap',type=float,default=.5)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    summary,*_,eligible=audit_rows(read_train(a.train));original={r['prompt_id']:r for r in eligible}
    prep=json.loads((a.mining_dir/'preparation.json').read_text())
    if not prep['natural_predictions_provided']:raise ValueError('Final natural generation is mandatory before building final DPO pairs')
    if prep['source_sha256']!=hash_file(a.train):raise ValueError('Original train changed')
    generation=a.mining_dir/'generation';scoring=a.mining_dir/'scoring'
    gp=json.loads((generation/'provenance.json').read_text());sp=json.loads((scoring/'provenance.json').read_text())
    expected=require_sft_final(a.adapter)
    if gp['adapter_sha256']!=expected or sp['adapter_sha256']!=expected:raise ValueError('Not the expected SFT Final adapter')
    if gp['input_sha256']!=hash_file(a.mining_dir/'eligible_train.csv'):raise ValueError('Generation input mismatch')
    if gp['output_sha256']!=hash_file(generation/'train_final_predictions.csv'):raise ValueError('Generation changed')
    if sp['input_sha256']!=hash_file(a.mining_dir/'scoring_train.csv') or sp['candidates_sha256']!=hash_file(a.mining_dir/'train_candidates.jsonl'):raise ValueError('Scoring input mismatch')
    if sp['scores_sha256']!=hash_file(scoring/'train_candidate_scores.jsonl'):raise ValueError('Scores changed')
    if prep.get('selection_sha256'):
        selection=a.mining_dir/'selection.json'
        if hash_file(selection)!=prep['selection_sha256']:raise ValueError('Selection changed')
    metadata={r['prompt_id']:r for r in jsonl(a.mining_dir/'candidate_metadata.jsonl')}
    scores=jsonl(scoring/'train_candidate_scores.jsonl')
    expected_ids={i for i,r in metadata.items() if r['negatives']}
    if {r['chat_id'] for r in scores}!=expected_ids or len(scores)!=len(expected_ids):raise ValueError('Incomplete/duplicated training scores')
    tokenizer=load_tokenizer(str(a.adapter),local_files_only=True)
    reviewed=json.loads(Path(__file__).with_name('reviewed_exclusions.json').read_text())
    if reviewed['source_sha256']!=hash_file(a.train):raise ValueError('Reviewed exclusions belong to another train dataset')
    reviewed_ids={r['dialogue_id'] for r in reviewed['entries']}
    atomic_json(a.output_dir/'reviewed_exclusions.json',reviewed)
    all_pairs=[];excluded=[];seen=set();raw_gaps=[]
    for scored in scores:
        ident=scored['chat_id'];meta=metadata[ident];row=original[ident]
        if row['dialogue_id'] in reviewed_ids:
            excluded.append(dict(prompt_id=ident,reason='reviewed_suspect_label_dialogue_exclusion'));continue
        if meta['chosen']!=row['target'] or scored['vertical']!=row['vertical']:raise ValueError('Chosen/source mismatch')
        by_text={c['text']:c for c in scored['candidates']}
        expected_texts={meta['chosen'],*[n['text'] for n in meta['negatives']]}
        if set(by_text)!=expected_texts:raise ValueError('Candidate set changed after proposal creation')
        chosen=by_text[meta['chosen']]['sequence_logprob']
        for negative in meta['negatives']:
            rejected=by_text[negative['text']]['sequence_logprob'];gap=rejected-chosen
            if not all(math.isfinite(x) for x in (chosen,rejected)):raise ValueError('Nonfinite mining logprob')
            raw_gaps.append(gap)
            pair_id=digest([ident,row['target'],negative['text']])
            if pair_id in seen:continue
            seen.add(pair_id)
            if scored['prompt_tokens']+max(by_text[row['target']]['num_tokens'],by_text[negative['text']]['num_tokens'])+1>a.max_sequence_length:
                excluded.append(dict(prompt_id=ident,rejected=negative['text'],reason='context_over_budget_no_truncation'));continue
            all_pairs.append(dict(pair_id=pair_id,prompt_id=ident,dialogue_id=row['dialogue_id'],
                source_row_index=row['row_index'],source_chat_id=row['chat_id'],vertical=row['vertical'],
                prompt=messages_for(row,labeled=False),chosen=row['target'],rejected=negative['text'],
                negative_type=negative['negative_type'],natural_error='qwen_final_error' in negative['sources'],
                sources=negative['sources'],rejected_occurrences=negative['occurrences'],synthetic_rejected=negative['synthetic'],
                chosen_sequence_logprob=chosen,rejected_sequence_logprob=rejected,rejected_minus_chosen=gap,
                ))
    sensitivity=diagnostics(all_pairs,a.vertical_cap,a.type_cap)
    atomic_json(a.output_dir/'selection_sensitivity.json',sensitivity)
    (a.output_dir/'SELECTION_SENSITIVITY.md').write_text(markdown(sensitivity))
    hard=[r for r in all_pairs if r['rejected_minus_chosen']>=-a.max_gap]
    pool=one_per_dialogue(hard)
    for r in pool:
        encoded=prepare_dialog(original[r['prompt_id']],[r['chosen'],r['rejected']],tokenizer)
        r.update(prompt_input_ids=encoded['prompt'],chosen_input_ids=encoded['answers'][0]+[tokenizer.eos_token_id],
                 rejected_input_ids=encoded['answers'][1]+[tokenizer.eos_token_id],tokenization=encoded['tokenization'])
    excluded.extend(dict(prompt_id=r['prompt_id'],rejected=r['rejected'],reason='easy_negative',rejected_minus_chosen=r['rejected_minus_chosen']) for r in all_pairs if r['rejected_minus_chosen'] < -a.max_gap)
    selected=balanced_select(pool,a.max_pairs,a.vertical_cap,a.type_cap)
    dump_jsonl(a.output_dir/'dpo_train.jsonl',selected)
    dump_jsonl(a.output_dir/'hard_pool.jsonl',pool)
    dump_jsonl(a.output_dir/'excluded_negatives.jsonl',excluded)
    # Stratify 30 human-review examples by vertical/type; never select from val/test.
    examples=[]
    for v in ('Services','Realty','Goods','Transport'):
        types=sorted({r['negative_type'] for r in selected if r['vertical']==v})
        for t in types:
            items=[r for r in selected if r['vertical']==v and r['negative_type']==t]
            if items:examples.append(max(items,key=lambda r:r['rejected_minus_chosen']))
    used={r['pair_id'] for r in examples}
    examples=(examples+[r for r in sorted(selected,key=lambda r:-r['rejected_minus_chosen']) if r['pair_id'] not in used])[:30]
    dump_jsonl(a.output_dir/'review_30.jsonl',examples)
    info=dict(status='ready_for_human_review' if len(selected)>=30 else 'blocked_insufficient_hard_balanced_pairs_for_review',approved_for_training=False,
        source='train.csv ONLY',source_sha256=hash_file(a.train),adapter_sha256=expected,dataset_sha256=hash_file(a.output_dir/'dpo_train.jsonl'),
        eligible_prompts=len(eligible),selected_eligible_prompts=prep['eligible_rows'],scored_prompts=len(scores),selection_sensitivity=sensitivity,hard_pairs_before_one_per_dialogue=len(hard),lost_one_per_dialogue=len(hard)-len(pool),lost_balance_and_size=len(pool)-len(selected),candidate_negatives=len(raw_gaps),hard_unique_dialogues=len(pool),
        unique_preference_pairs=len(selected),reviewed_suspect_label_dialogues=len(reviewed_ids),natural_model_wrong_answers=prep['all_natural_wrong_predictions'],
        terminated_natural_wrong_answers=prep['natural_wrong_predictions'],unterminated_natural_predictions=prep['unterminated_natural_predictions'],
        selected_natural_errors=sum(r['natural_error'] for r in selected),verticals=dict(Counter(r['vertical'] for r in selected)),
        negative_types=dict(Counter(r['negative_type'] for r in selected)),
        selected_rejected_minus_chosen_quantiles=quantiles([r['rejected_minus_chosen'] for r in selected]),all_negative_gap_quantiles=quantiles(raw_gaps),
        excluded_reasons=dict(Counter(r['reason'] for r in excluded)),max_gap_nats=a.max_gap,max_vertical_share=a.vertical_cap,
        max_type_share=a.type_cap,min_vertical_shares={'Services':.2,'Realty':.2},review_examples=len(examples),
        max_sequence_length=a.max_sequence_length,completion_tokens_include_eos=True,training_started=False)
    atomic_json(a.output_dir/'dataset_manifest.json',info)
    print(json.dumps(info,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
