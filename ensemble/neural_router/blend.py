"""Convex router blend selected exclusively on each outer training fold's inner OOF."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import pandas as pd
from ensemble.meta.common import config,jsonl,write_json
from ensemble.meta.train import subset,save_array
from ensemble.meta.metrics import tune_thresholds,decide,evaluate
from ensemble.meta.argmax import argmax_predictions
from ensemble.meta.teacher_analysis import baselines,evaluate_all
from .engine import guard

KINDS=['mlp','transformer','catboost']


def normalize(frame,scores):
    # Listwise normalization for all three sources, without fitting on any labels.
    out=pd.Series(np.nan,index=frame.index); z=pd.Series(np.asarray(scores,dtype=float),index=frame.index)
    for _,group in frame.groupby('chat_id',sort=False):
        v=z.loc[group.index].to_numpy(); mass=np.exp(v-v.max()); out.loc[group.index]=mass/mass.sum()
    return out.to_numpy()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='ensemble/neural_router/config.yaml'); a=p.parse_args(); settings=config(a.config); guard(settings); cfg=config(settings['base_config'])
    root=Path(settings['output_dir']); out=root/'blend'; out.mkdir(exist_ok=True); frame=pd.read_pickle(root/'pairs.pkl'); docs=jsonl(root/'documents.jsonl'); folds=json.load(open(settings['folds_file'])); lookup={d['chat_id']:i for i,d in enumerate(docs)}
    scores=np.full(len(frame),np.nan); predictions=[None]*len(docs); direct=[None]*len(docs); info=[]
    grid=[(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)]
    for fold,split in enumerate(folds['outer']):
        training=subset(frame,docs,[lookup[id] for id in split['train']]); held=subset(frame,docs,[lookup[id] for id in split['holdout']]); td=[docs[lookup[id]] for id in split['train']]; vd=[docs[lookup[id]] for id in split['holdout']]
        inner=[]; outer=[]
        for kind in KINDS:
            result=json.load(open(root/kind/f'fold_{fold}/result.json')); best=result['best']
            if kind=='catboost':
                trial=next(i for i,t in enumerate(result['trials']) if t['params']==best['params']); cache=root/kind/'tuning_cache'/kind/f'fold_{fold}_params_{trial}.npy'
            else:
                trial=settings['router']['learning_rates'].index(best['params']['learning_rate']); cache=root/kind/'inner_cache'/f'fold_{fold}_lr_{trial}.npy'
            inner.append(normalize(training,np.load(cache))); outer.append(normalize(held,np.load(root/kind/f'fold_{fold}/scores.npy')))
        chosen=None; trials=[]
        for weights in grid:
            log_scores=np.log(np.maximum(np.average(np.stack(inner),axis=0,weights=weights),1e-12))
            tau=tune_thresholds(td,training,log_scores,cfg['cv']['threshold_grid'],cfg['verticals']); pred=decide(td,training,log_scores,tau); quality=evaluate(td,pred,cfg['verticals'])['macro_f1']
            trial=dict(weights=dict(zip(KINDS,weights)),thresholds=tau,inner_macro_f1=quality); trials.append(trial)
            if chosen is None or quality>chosen['inner_macro_f1']: chosen=trial
        weights=[chosen['weights'][k] for k in KINDS]; values=np.log(np.maximum(np.average(np.stack(outer),axis=0,weights=weights),1e-12))
        pred=decide(vd,held,values,chosen['thresholds']); am=argmax_predictions(held,values,split['holdout']); scores[held.index]=values
        for id,p,a in zip(split['holdout'],pred,am): predictions[lookup[id]]=p; direct[lookup[id]]=a
        directory=out/f'fold_{fold}'; directory.mkdir(exist_ok=True); save_array(directory/'scores.npy',values); write_json(directory/'result.json',dict(best=chosen,trials=trials,train_ids=split['train'],holdout_ids=split['holdout']))
        info.append(dict(fold=fold,best=chosen,metrics=evaluate(vd,pred,cfg['verticals'])))
    base=baselines(docs,cfg,folds); metrics=evaluate_all(docs,predictions,frame,scores,base,cfg['verticals']); metrics['argmax_metrics']=evaluate_all(docs,direct,frame,scores,base,cfg['verticals']); metrics['folds']=info; metrics['model']='blend'
    save_array(out/'oof_raw_scores.npy',scores)
    with (out/'oof_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['chat_id','vertical','fold','target','target_price','argmax_price']); w.writerows((d['chat_id'],d['vertical'],folds['assignments'][d['chat_id']],d['target'],p,a) for d,p,a in zip(docs,predictions,direct))
    with (out/'oof_candidate_scores.jsonl').open('w',encoding='utf-8') as f:
        for row,z in zip(frame[['chat_id','vertical_label','candidate','label']].itertuples(index=False),scores):f.write(json.dumps(dict(chat_id=row.chat_id,vertical=row.vertical_label,candidate=row.candidate,fold=folds['assignments'][row.chat_id],label=int(row.label),raw_score=float(z)),ensure_ascii=False)+'\n')
    write_json(out/'metrics.json',metrics);print(json.dumps(dict(macro_f1=metrics['macro_f1'],exact_match=metrics['exact_match'],argmax=metrics['argmax_metrics']['macro_f1'])))

if __name__=='__main__': main()
