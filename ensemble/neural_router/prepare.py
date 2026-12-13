import argparse
import csv
import json
from pathlib import Path
import math
import hashlib
import numpy as np
import pandas as pd
from ensemble.meta.common import config,jsonl,write_json,digest
from ensemble.meta.features import make_features
from ensemble.meta.metrics import evaluate
from ensemble.meta.teacher_analysis import error_types


def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def prepare(settings):
    rows=read_csv(settings['validation']); spans=jsonl(settings['span_file'])
    experts={name:read_csv(settings[key]) for name,key in [('final','sft_final'),('checkpoint_2400','sft_2400'),('dpo25','dpo25'),('dpo75','dpo75')]}
    for source in [*experts.values(),spans]:
        assert len(source)==len(rows)
        assert all(a['chat_id']==b['chat_id'] and a['vertical']==b['vertical'] and str(a['row_index'])==str(i) for i,(a,b) in enumerate(zip(source,rows)))
    cev={}
    for r in jsonl(settings['cev']):
        key=(r['chat_id'],r['candidate']); assert key not in cev; cev[key]=r['logit']
    tf=pd.read_pickle(settings['teacher_features']); tf_schema=json.loads(Path(settings['teacher_schema']).read_text())
    tf_names=[name for name,deps in tf_schema['dependencies'].items() if 'tf' in deps]
    tf_by_pair={(r['chat_id'],r['candidate']):r for r in tf.to_dict('records')}
    tf_globals=[name for name in tf_names if 'entropy' in name or 'top_gap' in name or 'top_price_gap' in name or name.startswith('tf_final_')]
    pairs=[]; documents=[]; dependencies=None; categorical=None; old_candidates={}
    for i,row in enumerate(rows):
        id=row['chat_id']; span=spans[i]; payload=json.loads(row['payload']); qwen={name:source[i] for name,source in experts.items()}
        candidates=list(dict.fromkeys([*(qwen[name]['prediction'] for name in ['final','checkpoint_2400','dpo25','dpo75']),*(c['text'] for c in span['candidates'][:3]),'NONE']))
        original=list(dict.fromkeys([qwen['final']['prediction'],qwen['checkpoint_2400']['prediction'],*(c['text'] for c in span['candidates'][:3]),'NONE']))
        old_candidates[id]=original; known_cev={c:cev[(id,c)] for c in candidates if (id,c) in cev}
        known_tf={c:tf_by_pair[(id,c)] for c in candidates if (id,c) in tf_by_pair}
        tf_reference=known_tf['NONE']; coverage_tf=len(known_tf)/len(candidates); coverage_cev=len(known_cev)/len(candidates)
        for candidate in candidates:
            f=make_features(row['vertical'],payload,candidate,candidates,qwen,span,known_cev)
            values=f.values; deps=f.dependencies
            values.update(cev_missing=int(candidate not in known_cev),cev_coverage=coverage_cev,tf_available=int(candidate in known_tf),tf_missing=int(candidate not in known_tf),tf_coverage=coverage_tf)
            deps.update(cev_missing=['cev'],cev_coverage=['cev'],tf_available=['tf'],tf_missing=['tf'],tf_coverage=['tf'])
            for name in tf_names:
                values[name]=known_tf[candidate][name] if candidate in known_tf else tf_reference[name] if name in tf_globals else np.nan
                deps[name]=tf_schema['dependencies'][name]
            if dependencies is None: dependencies=deps; categorical=f.categorical
            else: assert dependencies==deps
            pairs.append(dict(chat_id=id,vertical_label=row['vertical'],candidate=candidate,label=int(candidate==row['target']),**values))
        documents.append(dict(chat_id=id,vertical=row['vertical'],target=row['target'],payload_hash=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),candidates=candidates,old_candidates=original,qwen={name:r['prediction'] for name,r in qwen.items()},span_prediction=span['prediction']))
    out=Path(settings['output_dir']); out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(pairs); frame.to_pickle(out/'pairs.pkl'); write_json(out/'schema.json',dict(dependencies=dependencies,categorical=categorical))
    with (out/'documents.jsonl').open('w',encoding='utf-8') as f:
        for d in documents: f.write(json.dumps(d,ensure_ascii=False)+'\n')
    cfg=config(settings['base_config']); verticals=cfg['verticals']
    oracle=[d['target'] if d['target'] in d['candidates'] else 'NONE' for d in documents]
    old_oracle=[d['target'] if d['target'] in d['old_candidates'] else 'NONE' for d in documents]
    base={name:[r['prediction'] for r in values] for name,values in experts.items()}; base['span']=[s['prediction'] for s in spans]
    ensemble=[d['qwen'][cfg['historical_qwen_policy'][d['vertical']]] for d in documents]
    wrong={name:{i for i,(d,p) in enumerate(zip(documents,pred)) if p!=d['target']} for name,pred in base.items()}
    names=list(base); overlap={a:{b:dict(both_wrong=len(wrong[a]&wrong[b]),error_jaccard=len(wrong[a]&wrong[b])/max(1,len(wrong[a]|wrong[b]))) for b in names} for a in names}
    unique={}
    for name in ['dpo25','dpo75']:
        others=[n for n in names if n!=name]; correct={i for i,(d,p) in enumerate(zip(documents,base[name])) if p==d['target']}
        unique[name]=dict(versus_sft_ensemble=evaluate(documents,base[name],verticals,ensemble),unique_among_all_experts=len(correct.intersection(*(wrong[n] for n in others))),
                          correct_when_both_sft_and_span_wrong=len(correct&wrong['final']&wrong['checkpoint_2400']&wrong['span']),newly_covered_gold=sum(d['target'] not in d['old_candidates'] and base[name][i]==d['target'] for i,d in enumerate(documents)))
    shift={}
    train=read_csv(settings['train_mining']); train_pred=read_csv(settings['train_final_predictions']); train_map={r['chat_id']:r for r in train_pred}
    if set(train_map)!={r['chat_id'] for r in train}: raise ValueError('Train mining alignment')
    for split,docs,pred in [('mined_train_in_sample',train,[train_map[r['chat_id']]['prediction'] for r in train]),('validation',documents,base['final'])]:
        shift[split]=dict(count=len(docs),metrics=evaluate(docs,pred,verticals),errors=error_types(docs,pred),price_prevalence=sum(d['target']!='NONE' for d in docs)/len(docs),none_prediction_fraction=sum(p=='NONE' for p in pred)/len(pred))
    patterns={}
    for i,d in enumerate(documents):
        pattern=''.join('1' if i in wrong[n] else '0' for n in names); patterns[pattern]=patterns.get(pattern,0)+1
    stats=dict(dialogues=len(documents),pairs=len(frame),old_pairs=sum(len(d['old_candidates']) for d in documents),new_pairs=sum(len(d['candidates'])-len(d['old_candidates']) for d in documents),
               oracle=evaluate(documents,oracle,verticals),old_oracle=evaluate(documents,old_oracle,verticals),cev_coverage=float(1-frame['cev_missing'].mean()),tf_coverage=float(1-frame['tf_missing'].mean()),
               expert_metrics={n:evaluate(documents,p,verticals) for n,p in base.items()},sft_ensemble=evaluate(documents,ensemble,verticals),error_overlap=overlap,error_pattern_expert_order=names,error_patterns=patterns,
               all_experts_wrong=len(set.intersection(*(wrong[n] for n in names))),dpo_unique=unique,train_shift=shift,
               train_decision='Nested validation OOF: no complete train predictions of DPO25/75, SFT2400, Span or CEV. Mining TF candidates used target and cannot be used as a natural router pool.',
               semantic_embeddings='No frozen per-dialogue semantic embeddings located; no new encoder inference.')
    write_json(out/'inventory.json',stats)
    write_json(out/'input_manifest.json',{key:dict(path=settings[key],sha256=digest(settings[key])) for key in ['validation','span_file','sft_final','sft_2400','dpo25','dpo75','cev','teacher_features','teacher_schema','folds_file']})
    return stats


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='ensemble/neural_router/config.yaml'); a=p.parse_args(); s=config(a.config); stats=prepare(s); print(json.dumps({k:stats[k] for k in ['dialogues','pairs','new_pairs','oracle','old_oracle','cev_coverage','tf_coverage','dpo_unique']},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
