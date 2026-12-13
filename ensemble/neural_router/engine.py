import copy
from datetime import datetime
import time
import numpy as np
import pandas as pd
import torch
from ensemble.meta.metrics import evaluate
from .model import CandidateRouter,listwise_loss
from .data import make_preprocessor,pack


def guard(settings):
    if settings.get('experiment_cutoff') and datetime.now().astimezone().timestamp()>=datetime.fromisoformat(settings['experiment_cutoff']).timestamp():
        raise TimeoutError('Experiment cutoff reached; preserve at least 40 minutes for submission')


def predict_packed(model,x,valid,batch_size):
    model.eval(); result=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch_size): result.append(model(x[start:start+batch_size],valid[start:start+batch_size]).numpy())
    return np.concatenate(result) if result else np.empty((0,valid.shape[1]))


def predict_frame(model,preprocessor,frame,documents,settings):
    transformed=preprocessor.transform(frame); x,valid,_,rows=pack(frame,transformed,documents,settings['router']['input_clip'])
    matrix=predict_packed(model,x,valid,settings['router']['batch_size']); series=pd.Series(np.nan,index=frame.index)
    for i,indices in enumerate(rows): series.loc[indices]=matrix[i,:len(indices)]
    if not np.isfinite(series).all(): raise AssertionError('Incomplete router prediction')
    return series.to_numpy(dtype=float)


def fit_router(kind,frame,documents,features,categorical,lr,epochs,settings,seed,validation=None):
    guard(settings); torch.manual_seed(seed); np.random.seed(seed)
    prep=make_preprocessor(features,categorical); transformed=prep.fit_transform(frame)
    x,valid,y,rows=pack(frame,transformed,documents,settings['router']['input_clip'])
    if not (y>=0).any(): raise ValueError('No extractive targets in training pool')
    model=CandidateRouter(x.shape[-1],kind,settings['router']); optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=settings['router']['weight_decay'])
    generator=torch.Generator().manual_seed(seed); batch=settings['router']['batch_size']; history=[]; best=-1.; best_loss=float('inf'); best_epoch=1; state=None; bad=0; started=time.monotonic()
    if validation:
        vf,vd=validation; vx,vvalid,vy,vrows=pack(vf,prep.transform(vf),vd,settings['router']['input_clip'])
    for epoch in range(1,epochs+1):
        guard(settings); model.train(); total=0.; count=0
        for indices in torch.randperm(len(x),generator=generator).split(batch):
            optimizer.zero_grad(set_to_none=True); logits=model(x[indices],valid[indices]); loss=listwise_loss(logits,y[indices])
            if loss is None: continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),settings['router']['max_grad_norm']); optimizer.step()
            eligible=int((y[indices]>=0).sum()); total+=loss.item()*eligible; count+=eligible
        record=dict(epoch=epoch,train_loss=total/max(count,1))
        if validation:
            matrix=predict_packed(model,vx,vvalid,batch)
            predictions=[vf.loc[indices,'candidate'].tolist()[int(np.argmax(matrix[i,:len(indices)]))] for i,indices in enumerate(vrows)]
            metric=evaluate(vd,predictions,['Goods','Realty','Transport','Services'])['macro_f1']
            vl=listwise_loss(torch.from_numpy(matrix),vy); value=float(vl) if vl is not None else float('inf')
            record.update(validation_macro_f1=metric,validation_loss=value)
            improved=metric>best+1e-6
            if improved or metric==best and value<best_loss:
                best=metric; best_loss=value; best_epoch=epoch; state=copy.deepcopy(model.state_dict())
            bad=0 if improved else bad+1
            history.append(record)
            if bad>=settings['router']['patience']: break
        else: history.append(record)
    if validation: model.load_state_dict(state)
    return model,prep,dict(best_epoch=best_epoch if validation else epochs,history=history,elapsed_seconds=time.monotonic()-started,parameters=sum(p.numel() for p in model.parameters()),input_dim=x.shape[-1],ignored_missing_gold_dialogues=int((y<0).sum()))
