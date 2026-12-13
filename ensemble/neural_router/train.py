import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
import torch
from ensemble.meta.common import config,jsonl,write_json,digest
from ensemble.meta.features import select_features
from ensemble.meta.train import subset,tune,save_array
from ensemble.meta.models import fit as fit_cat,predict as predict_cat,importance
from ensemble.meta.metrics import evaluate,decide,tune_thresholds
from ensemble.meta.argmax import argmax_predictions
from ensemble.meta.teacher_analysis import baselines,evaluate_all
from .engine import guard,fit_router,predict_frame


def train_kind(kind,settings):
    cfg=config(settings['base_config']); torch.set_num_threads(settings['threads']); out=Path(settings['output_dir']); folder=out/kind; folder.mkdir(exist_ok=True)
    frame=pd.read_pickle(out/'pairs.pkl'); documents=jsonl(out/'documents.jsonl'); schema=json.load(open(out/'schema.json')); features=list(schema['dependencies']); folds=json.load(open(settings['folds_file'])); lookup={d['chat_id']:i for i,d in enumerate(documents)}
    signature=dict(settings=settings,kind=kind,inputs={name:digest(out/name) for name in ['pairs.pkl','documents.jsonl','schema.json']},folds=digest(settings['folds_file']),code={name:digest(Path(__file__).parent/name) for name in ['train.py','engine.py','data.py','model.py','prepare.py']})
    fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest(); marker=folder/'manifest.json'
    if marker.exists() and json.loads(marker.read_text())['fingerprint']!=fingerprint: raise ValueError('Inputs/config/code changed')
    write_json(marker,dict(fingerprint=fingerprint,details=signature))
    scores=np.full(len(frame),np.nan); predictions=[None]*len(documents); direct=[None]*len(documents); audit=[]; started=time.monotonic()
    for fold,split in enumerate(folds['outer']):
        directory=folder/f'fold_{fold}'; directory.mkdir(exist_ok=True)
        train=np.array([lookup[id] for id in split['train']]); held=np.array([lookup[id] for id in split['holdout']])
        training=subset(frame,documents,train); heldout=subset(frame,documents,held); train_docs=[documents[i] for i in train]; valid_docs=[documents[i] for i in held]
        inner=[(np.array([lookup[id] for id in child['train']]),np.array([lookup[id] for id in child['holdout']])) for child in folds['inner'][str(fold)]]
        for a,b in inner: assert not set(a)&set(b) and set(a)|set(b)==set(train) and not (set(a)|set(b))&set(held)
        completed=directory/'result.json'
        if completed.exists(): info=json.load(completed.open()); values=np.load(directory/'scores.npy')
        else:
            guard(settings)
            if kind=='catboost':
                best,trials=tune(dict(name=kind,model='catboost'),frame,documents,train,inner,features,schema,cfg,folder,fold)
                guard(settings); model=fit_cat('catboost',training,features,schema['categorical'],best['params'],cfg,cfg['seed']+fold*1000+999)
                values=predict_cat(model,'catboost',heldout,features,schema['categorical']); model.save_model(str(directory/'model.cbm'))
                extras=dict(importance=importance(model,'catboost',training,features,schema['categorical'])); del model
            else:
                trials=[]
                for trial,lr in enumerate(settings['router']['learning_rates']):
                    cache=folder/'inner_cache'/f'fold_{fold}_lr_{trial}.npy'; details=cache.with_suffix('.json')
                    if cache.exists() and details.exists(): inner_values=np.load(cache); fit_details=json.load(details.open())
                    else:
                        series=pd.Series(np.nan,index=training.index); fit_details=[]
                        for j,(a,b) in enumerate(inner):
                            guard(settings); tf=subset(frame,documents,a); vf=subset(frame,documents,b); td=[documents[i] for i in a]; vd=[documents[i] for i in b]
                            model,prep,detail=fit_router(kind,tf,td,features,schema['categorical'],lr,settings['router']['max_epochs'],settings,cfg['seed']+fold*1000+j,validation=(vf,vd))
                            series.loc[vf.index]=predict_frame(model,prep,vf,vd,settings)
                            detail.update(train_ids=[d['chat_id'] for d in td],early_stopping_ids=[d['chat_id'] for d in vd]); fit_details.append(detail); del model,prep
                        inner_values=series.to_numpy(); save_array(cache,inner_values); write_json(details,fit_details)
                    assert np.isfinite(inner_values).all()
                    tau=tune_thresholds(train_docs,training,inner_values,cfg['cv']['threshold_grid'],cfg['verticals'])
                    quality=evaluate(train_docs,decide(train_docs,training,inner_values,tau),cfg['verticals'])['macro_f1']
                    trials.append(dict(params=dict(learning_rate=lr,epochs=int(np.median([d['best_epoch'] for d in fit_details]))),thresholds=tau,inner_macro_f1=quality,inner_best_epochs=[d['best_epoch'] for d in fit_details]))
                    print(json.dumps(dict(event='inner_trial',model=kind,fold=fold,**trials[-1])),flush=True)
                best=max(trials,key=lambda t:t['inner_macro_f1'])
                model,prep,detail=fit_router(kind,training,train_docs,features,schema['categorical'],best['params']['learning_rate'],best['params']['epochs'],settings,cfg['seed']+fold*1000+999)
                values=predict_frame(model,prep,heldout,valid_docs,settings)
                torch.save(dict(model=model.state_dict(),input_dim=detail['input_dim'],kind=kind,settings=settings['router'],features=features,training_info=detail),directory/'model.pt')
                with (directory/'preprocessor.pkl').open('wb') as f: pickle.dump(prep,f)
                extras=dict(training=detail,outer_early_stopping=False); del model,prep
            predicted=decide(valid_docs,heldout,values,best['thresholds']); argmax=argmax_predictions(heldout,values,split['holdout'])
            info=dict(best=best,trials=trials,features=features,categorical=schema['categorical'],train_ids=split['train'],holdout_ids=split['holdout'],predictions=predicted,argmax=argmax,**extras)
            save_array(directory/'scores.npy',values); write_json(completed,info)
        assert info['holdout_ids']==split['holdout']
        scores[heldout.index]=values
        for i,p,a in zip(held,info['predictions'],info['argmax']): predictions[i]=p; direct[i]=a
        metric=evaluate(valid_docs,info['predictions'],cfg['verticals']); write_json(directory/'metrics.json',metric); audit.append(dict(fold=fold,best=info['best'],metrics=metric))
        print(json.dumps(dict(event='outer_complete',model=kind,fold=fold,macro_f1=metric['macro_f1'])),flush=True)
    assert np.isfinite(scores).all() and all(p is not None for p in predictions)
    base=baselines(documents,cfg,folds); metrics=evaluate_all(documents,predictions,frame,scores,base,cfg['verticals']); metrics['argmax_metrics']=evaluate_all(documents,direct,frame,scores,base,cfg['verticals']); metrics['folds']=audit
    save_array(folder/'oof_raw_scores.npy',scores)
    with (folder/'oof_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        import csv
        writer=csv.writer(f); writer.writerow(['chat_id','vertical','fold','target','target_price','argmax_price']); writer.writerows((d['chat_id'],d['vertical'],folds['assignments'][d['chat_id']],d['target'],p,a) for d,p,a in zip(documents,predictions,direct))
    with (folder/'oof_candidate_scores.jsonl').open('w',encoding='utf-8') as f:
        for row,z in zip(frame[['chat_id','vertical_label','candidate','label']].itertuples(index=False),scores): f.write(json.dumps(dict(chat_id=row.chat_id,vertical=row.vertical_label,candidate=row.candidate,fold=folds['assignments'][row.chat_id],label=int(row.label),raw_score=float(z)),ensure_ascii=False)+'\n')
    metrics.update(model=kind,elapsed_seconds=time.monotonic()-started); write_json(folder/'metrics.json',metrics)
    print(json.dumps(dict(event='complete',model=kind,macro_f1=metrics['macro_f1'],elapsed_seconds=metrics['elapsed_seconds'])),flush=True)
    return metrics


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='ensemble/neural_router/config.yaml'); p.add_argument('--model',choices=['mlp','transformer','catboost'],required=True); a=p.parse_args(); train_kind(a.model,config(a.config))

if __name__=='__main__': main()
