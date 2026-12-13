"""Predeclared evaluation slices: price-choice errors must not be hidden by NONE accuracy."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from .metrics import evaluate


def error_types(documents,predictions):
    missed=extra=wrong=0
    for d,p in zip(documents,predictions):
        missed+=d['target']!='NONE' and p=='NONE'
        extra+=d['target']=='NONE' and p!='NONE'
        wrong+=d['target']!='NONE' and p!='NONE' and p!=d['target']
    return dict(missed_price=int(missed),extra_price=int(extra),wrong_price=int(wrong),total=int(missed+extra+wrong))


def baselines(documents,cfg,folds):
    from .train import qwen_policy
    ids={d['chat_id']:i for i,d in enumerate(documents)}; cv=[None]*len(documents)
    for split in folds['outer']:
        policy=qwen_policy(documents,[ids[id] for id in split['train']],list(cfg['qwen_files']),cfg['verticals'])
        for id in split['holdout']:
            d=documents[ids[id]]; cv[ids[id]]=d['qwen'][policy[d['vertical']]]
    return dict(qwen_final=[d['qwen']['final'] for d in documents],qwen_ensemble=[d['qwen'][cfg['historical_qwen_policy'][d['vertical']]] for d in documents],qwen_ensemble_cv=cv,span=[d['span_prediction'] for d in documents])


def masks(documents,base):
    output={}; span=base['span']
    for reference in ['qwen_final','qwen_ensemble','qwen_ensemble_cv']:
        qwen=base[reference]
        disagreement=np.array([a!=b for a,b in zip(qwen,span)])
        pn=np.array([a!=b and (a=='NONE')!=(b=='NONE') for a,b in zip(qwen,span)])
        pp=np.array([a!=b and a!='NONE' and b!='NONE' for a,b in zip(qwen,span)])
        solvable=np.array([flag and d['target'] in [a,b] for flag,d,a,b in zip(pp,documents,qwen,span)])
        output[reference]=dict(disagreement=disagreement,price_none=pn,price_price=pp,price_price_solvable=solvable)
    return output


def auc(labels,scores):
    y=np.asarray(labels,dtype=int); s=np.asarray(scores,dtype=float)
    if len(y)!=len(s) or not np.isfinite(s).all(): raise ValueError('Invalid AUC inputs')
    return dict(count=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),roc_auc=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None,
                pr_auc_average_precision=float(average_precision_score(y,s)) if y.sum() else None)


def evaluate_all(documents,predictions,frame,scores,base,verticals):
    result=evaluate(documents,predictions,verticals)
    result['errors']=error_types(documents,predictions)
    result['against_baselines']={name:evaluate(documents,predictions,verticals,values) for name,values in base.items()}
    by_id={d['chat_id']:i for i,d in enumerate(documents)}; slices=masks(documents,base); result['conflicts']={}
    raw_by_id={}
    for row,s in zip(frame[['chat_id','candidate']].itertuples(index=False),scores): raw_by_id.setdefault(row.chat_id,{})[row.candidate]=float(s)
    for reference,groups in slices.items():
        result['conflicts'][reference]={}
        for name,mask in groups.items():
            selected=np.flatnonzero(mask); docs=[documents[i] for i in selected]; preds=[predictions[i] for i in selected]
            metrics=evaluate(docs,preds,verticals); metrics['errors']=error_types(docs,preds); metrics['count']=len(docs)
            metrics['baseline_exact_match']={key:sum(base[key][i]==documents[i]['target'] for i in selected)/len(selected) if len(selected) else None for key in [reference,'span']}
            if name=='price_price_solvable':
                pref=[]; forced_correct=0
                for i in selected:
                    d=documents[i]; pair=[base[reference][i],base['span'][i]]; gold=d['target']; alternative=pair[1] if pair[0]==gold else pair[0]
                    logits=raw_by_id[d['chat_id']]; pref.append(float(logits[gold]>logits[alternative])+.5*float(logits[gold]==logits[alternative]))
                    best=max((c for c in d['candidates'] if c!='NONE'),key=lambda c:logits[c])
                    forced_correct+=best==gold
                metrics['pairwise_preference_accuracy_tie_half']=float(np.mean(pref)) if pref else None
                metrics['forced_best_positive_accuracy']=forced_correct/len(selected) if len(selected) else None
                metrics['selected_none']=sum(p=='NONE' for p in preds)
            result['conflicts'][reference][name]=metrics
    final_or_ensemble=slices['qwen_final']['disagreement']|slices['qwen_ensemble']['disagreement']
    pp=slices['qwen_final']['price_price']|slices['qwen_ensemble']['price_price']
    hard=[]; proposed=[]; hard_pp=[]; margins=[]
    for row in frame[['chat_id','candidate']].itertuples(index=False):
        i=by_id[row.chat_id]; is_proposal=row.candidate!='NONE' and row.candidate in [base['qwen_final'][i],base['qwen_ensemble'][i],base['span'][i]]
        hard.append(final_or_ensemble[i]); proposed.append(final_or_ensemble[i] and is_proposal); hard_pp.append(pp[i] and is_proposal)
        competitors=[s for c,s in raw_by_id[row.chat_id].items() if c!=row.candidate and c!='NONE']
        margins.append(raw_by_id[row.chat_id][row.candidate]-max(competitors) if row.candidate!='NONE' and competitors else 0.)
    y=frame['label'].to_numpy(); z=np.asarray(scores); margin=np.asarray(margins)
    result['candidate_auc']={}
    for name,mask in [('all',np.ones(len(frame),dtype=bool)),('hard_disagreements',np.asarray(hard)),('hard_proposed_prices',np.asarray(proposed)),('hard_price_price_proposals',np.asarray(hard_pp))]:
        values=auc(y[mask],z[mask])
        if 'prices' in name or 'price_price' in name: values['relative_price_margin']=auc(y[mask],margin[mask])
        result['candidate_auc'][name]=values
    # Ranking quality conditional on a true positive target, before any abstention decision.
    positive=[i for i,d in enumerate(documents) if d['target']!='NONE']
    forced=0
    for i in positive:
        d=documents[i]; candidates=[c for c in d['candidates'] if c!='NONE']
        winner=max(candidates,key=lambda c:raw_by_id[d['chat_id']][c]) if candidates else None
        forced+=winner==d['target']
    result['positive_candidate_selection']=dict(true_price_dialogues=len(positive),forced_best_positive_correct=forced,forced_best_positive_accuracy=forced/len(positive) if positive else None)
    return result
