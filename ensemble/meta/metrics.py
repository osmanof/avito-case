"""Dialogue-level exact extraction metric; NONE is not a positive price."""
import numpy as np


def evaluate(documents, predictions, verticals, baseline=None):
    if len(documents)!=len(predictions): raise ValueError('Prediction count mismatch')
    groups={v:dict(P=0,T=0,C=0,count=0) for v in verticals}
    exact=corrected=spoiled=changed=0
    for i,(doc,pred) in enumerate(zip(documents,predictions)):
        target=doc['target']; g=groups[doc['vertical']]
        g['P']+=pred!='NONE'; g['T']+=target!='NONE'; g['C']+=pred==target and target!='NONE'; g['count']+=1
        exact+=pred==target
        if baseline is not None:
            corrected+=baseline[i]!=target and pred==target
            spoiled+=baseline[i]==target and pred!=target
            changed+=baseline[i]!=pred
    for g in groups.values():
        g['precision']=g['C']/g['P'] if g['P'] else 0.
        g['recall']=g['C']/g['T'] if g['T'] else 0.
        g['f1']=2*g['C']/(g['P']+g['T']) if g['P']+g['T'] else 0.
    result=dict(macro_f1=sum(g['f1'] for g in groups.values())/len(verticals),exact_match=exact/max(len(documents),1),by_vertical=groups)
    if baseline is not None: result.update(corrected_qwen=int(corrected),spoiled_qwen=int(spoiled),changed_qwen=int(changed),net_exact_gain=int(corrected-spoiled))
    return result


def score_groups(frame, scores):
    if len(frame)!=len(scores): raise ValueError('Score count mismatch')
    output={}
    for row,score in zip(frame[['chat_id','candidate']].itertuples(index=False),scores):
        if not np.isfinite(score): raise ValueError('Nonfinite candidate score')
        group=output.setdefault(row.chat_id,dict(none=None,best=None,best_score=-np.inf))
        if row.candidate=='NONE': group['none']=float(score)
        elif float(score)>group['best_score']: group.update(best=row.candidate,best_score=float(score))
    for g in output.values():
        if g['none'] is None: raise ValueError('NONE is required')
    return output


def decide(documents, frame, scores, thresholds):
    groups=score_groups(frame,scores); result=[]
    for doc in documents:
        g=groups[doc['chat_id']]; threshold=thresholds.get(doc['vertical'],0.)
        # A positive margin must exceed the training-fold-only NONE threshold.
        result.append(g['best'] if g['best'] is not None and g['best_score']-g['none']>threshold else 'NONE')
    return result


def tune_thresholds(documents, frame, scores, grid, verticals):
    groups=score_groups(frame,scores); thresholds={}
    for vertical in verticals:
        subset=[d for d in documents if d['vertical']==vertical]
        best=(-1.,-float('inf')); selected=0.
        for threshold in grid:
            P=T=C=0
            for doc in subset:
                g=groups[doc['chat_id']]
                prediction=g['best'] if g['best'] is not None and g['best_score']-g['none']>threshold else 'NONE'
                P+=prediction!='NONE'; T+=doc['target']!='NONE'; C+=prediction==doc['target'] and prediction!='NONE'
            f1=2*C/(P+T) if P+T else 0.
            quality=(f1,-abs(threshold))
            if quality>best: best=quality; selected=float(threshold)
        thresholds[vertical]=selected
    return thresholds
