"""Frozen SFT teacher likelihood features. No target is accepted by the feature builder."""
import math
from pathlib import Path
import tarfile
import numpy as np
from .common import jsonl,write_json

RAW=['sum_logprob','mean_logprob','min_logprob','eos_logprob','sequence_logprob','num_tokens']
FIELDS=['sum_logprob','mean_logprob','sequence_logprob']


def ensure_scores(settings):
    path=Path(settings['teacher_scores'])
    if path.exists(): return path
    archive=Path(settings['teacher_archive']); path.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as source:
        for name,destination in [('qwen_teacher_forced_val_scores.jsonl',path),('manifest.json',path.parent/'source_manifest.json'),('verification.json',path.parent/'source_verification.json')]:
            members=[m for m in source.getmembers() if m.isfile() and m.name.endswith('/'+name)]
            if len(members)!=1: raise ValueError(f'Expected exactly one {name} in teacher archive')
            destination.write_bytes(source.extractfile(members[0]).read())
    return path


def softmax(values):
    values=np.asarray(values,dtype=float); mass=np.exp(values-values.max())
    return mass/mass.sum()


def entropy(probabilities):
    p=np.asarray(probabilities,dtype=float); p=p[p>0]
    return float(-np.sum(p*np.log(p)))


def add_teacher(frame,schema,records,final_predictions):
    supplied={}
    for r in records:
        id=r['chat_id']
        if id in supplied: raise ValueError('Duplicate teacher chat_id')
        values={}
        for c in r['candidates']:
            if c['text'] in values: raise ValueError('Duplicate teacher candidate')
            if not all(math.isfinite(c[key]) for key in RAW): raise ValueError('Nonfinite teacher likelihood')
            if int(c['num_tokens'])!=c['num_tokens'] or c['num_tokens']<=0: raise ValueError('Invalid token count')
            if abs(c['sum_logprob']+c['eos_logprob']-c['sequence_logprob'])>1e-8: raise ValueError('Invalid sequence likelihood')
            if abs(c['sum_logprob']/c['num_tokens']-c['mean_logprob'])>1e-8: raise ValueError('Invalid mean likelihood')
            if c['min_logprob']>c['mean_logprob']+1e-8: raise ValueError('Invalid min likelihood')
            values[c['text']]=c
        supplied[id]=(r,values)
    if set(supplied)!=set(frame['chat_id']): raise ValueError('Teacher dialogue set mismatch')
    if (frame['chat_id']!=frame['chat_id'].shift()).sum()!=frame['chat_id'].nunique(): raise ValueError('Candidate groups must be contiguous')
    extended=dict(dependencies={k:list(v) for k,v in schema['dependencies'].items()},categorical=list(schema['categorical']))
    features=[]
    for id,group in frame.groupby('chat_id',sort=False):
        original,values=supplied[id]; candidates=group['candidate'].tolist()
        if original['vertical']!=group.iloc[0]['vertical_label'] or set(candidates)!=set(values): raise ValueError('Teacher pool/vertical mismatch')
        if 'NONE' not in values or final_predictions[id] not in values: raise ValueError('NONE/Qwen Final answer absent')
        final=final_predictions[id]; none_index=candidates.index('NONE'); price_indices=np.array([i for i,c in enumerate(candidates) if c!='NONE'])
        derived={}; pools={}
        for field in FIELDS:
            scores=np.array([values[c][field] for c in candidates]); probabilities=softmax(scores); order=np.argsort(-scores,kind='stable'); ranks=np.empty(len(scores),dtype=int); ranks[order]=np.arange(1,len(scores)+1)
            price_probability=np.zeros(len(scores)); price_ranks=np.full(len(scores),np.nan)
            if len(price_indices):
                price_probability[price_indices]=softmax(scores[price_indices]); price_order=price_indices[np.argsort(-scores[price_indices],kind='stable')]; price_ranks[price_order]=np.arange(1,len(price_indices)+1)
            pools[field]=dict(scores=scores,p=probabilities,ranks=ranks,price_p=price_probability,price_ranks=price_ranks,
                              gap=float(scores[order[0]]-scores[order[1]]) if len(order)>1 else np.nan,
                              price_gap=float(np.sort(scores[price_indices])[-1]-np.sort(scores[price_indices])[-2]) if len(price_indices)>1 else np.nan)
        for i,candidate in enumerate(candidates):
            row={}
            def add(name,value,family,stop=False):
                row[name]=value; deps=['tf',family]
                if stop: deps.append('tf_stop')
                extended['dependencies'][name]=sorted(set(deps))
            for key in RAW: add('tf_'+key,values[candidate][key],'tf_raw',stop=key in ['eos_logprob','sequence_logprob'])
            for field,pool in pools.items():
                stop=field=='sequence_logprob'; prefix='tf_'+field
                scores=pool['scores']; others=np.delete(scores,i); other_prices=[scores[j] for j in price_indices if j!=i]
                add(prefix+'_softmax',float(pool['p'][i]),'tf_normalized',stop)
                add(prefix+'_price_softmax',float(pool['price_p'][i]),'tf_normalized',stop)
                add(prefix+'_rank',int(pool['ranks'][i]),'tf_rank_margins',stop)
                add(prefix+'_price_rank',float(pool['price_ranks'][i]),'tf_rank_margins',stop)
                add(prefix+'_minus_none',float(scores[i]-scores[none_index]),'tf_rank_margins',stop)
                add(prefix+'_minus_best_other',float(scores[i]-max(others)) if len(others) else np.nan,'tf_rank_margins',stop)
                add(prefix+'_minus_best_other_price',float(scores[i]-max(other_prices)) if other_prices and candidate!='NONE' else np.nan,'tf_rank_margins',stop)
                add(prefix+'_top_gap',pool['gap'],'tf_rank_margins',stop)
                add(prefix+'_top_price_gap',pool['price_gap'],'tf_rank_margins',stop)
                h=entropy(pool['p']); hp=entropy(pool['price_p'][price_indices]) if len(price_indices) else 0.
                add(prefix+'_entropy',h,'tf_entropy',stop)
                add(prefix+'_normalized_entropy',h/math.log(len(scores)) if len(scores)>1 else 0.,'tf_entropy',stop)
                add(prefix+'_price_entropy',hp,'tf_entropy',stop)
            final_index=candidates.index(final); seq=pools['sequence_logprob']; mean=pools['mean_logprob']
            add('tf_final_sequence_logprob',values[final]['sequence_logprob'],'tf_original',True)
            add('tf_final_relative_probability',float(seq['p'][final_index]),'tf_original',True)
            add('tf_final_sequence_rank',int(seq['ranks'][final_index]),'tf_original',True)
            add('tf_final_minus_none',float(seq['scores'][final_index]-seq['scores'][none_index]),'tf_original',True)
            add('tf_sequence_minus_final',float(seq['scores'][i]-seq['scores'][final_index]),'tf_original',True)
            add('tf_relative_probability_minus_final',float(seq['p'][i]-seq['p'][final_index]),'tf_original',True)
            add('tf_final_mean_relative_probability',float(mean['p'][final_index]),'tf_original')
            features.append(row)
    result=frame.copy()
    for name in features[0]: result[name]=[f[name] for f in features]
    if any('qrr' in name for name in extended['dependencies']): raise ValueError('Qwen3-Reranker features are forbidden')
    return result,extended
