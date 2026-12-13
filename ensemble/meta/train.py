import json
from pathlib import Path
import numpy as np
import pandas as pd
from .models import fit,predict
from .metrics import evaluate,decide,tune_thresholds
def subset(frame,documents,indices):
    ids={documents[int(i)]['chat_id'] for i in indices}
    return frame[frame['chat_id'].isin(ids)]

def save_array(path,values):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f: np.save(f,values)
    temporary.replace(path)

def qwen_policy(documents,indices,names,verticals):
    policy={}
    for vertical in verticals:
        rows=[documents[int(i)] for i in indices if documents[int(i)]['vertical']==vertical]
        # Each vertical is an independent summand in Macro-F1. Ties prefer configured order.
        qualities=[]
        for name in names:
            predictions=[d['qwen'][name] for d in rows]
            qualities.append(evaluate(rows,predictions,[vertical])['macro_f1'])
        policy[vertical]=names[int(np.argmax(qualities))]
    return policy

def parameter_grid(kind,cfg):
    return [dict(C=c) for c in cfg['logistic']['C_grid']] if kind=='logistic' else cfg['catboost']['grid']

def tune(experiment,frame,documents,train_indices,inner_folds,features,schema,cfg,out,fold):
    outer_train=subset(frame,documents,train_indices)
    train_docs=[documents[int(i)] for i in train_indices]
    best=None; trials=[]
    for number,params in enumerate(parameter_grid(experiment['model'],cfg)):
        cache=out/'tuning_cache'/experiment['name']/f'fold_{fold}_params_{number}.npy'
        if cache.exists(): values=np.load(cache)
        else:
            series=pd.Series(np.nan,index=outer_train.index,dtype=float)
            for inner,(train,valid) in enumerate(inner_folds):
                assert set(train).issubset(set(train_indices)) and set(valid).issubset(set(train_indices))
                training=subset(frame,documents,train); validation=subset(frame,documents,valid)
                model=fit(experiment['model'],training,features,schema['categorical'],params,cfg,cfg['seed']+fold*1000+inner)
                series.loc[validation.index]=predict(model,experiment['model'],validation,features,schema['categorical'])
                del model
            values=series.to_numpy()
            if not np.isfinite(values).all(): raise AssertionError('Incomplete inner OOF')
            save_array(cache,values)
        if len(values)!=len(outer_train): raise AssertionError('Stale tuning cache')
        thresholds=tune_thresholds(train_docs,outer_train,values,cfg['cv']['threshold_grid'],cfg['verticals'])
        predictions=decide(train_docs,outer_train,values,thresholds)
        quality=evaluate(train_docs,predictions,cfg['verticals'])['macro_f1']
        trial=dict(params=params,inner_macro_f1=quality,thresholds=thresholds)
        trials.append(trial)
        if best is None or quality>best['inner_macro_f1']: best=trial
        print(json.dumps(dict(event='inner_search',experiment=experiment['name'],fold=fold,trial=number,**trial)),flush=True)
    return best,trials
