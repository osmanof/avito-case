"""Frozen five-fold ensemble deployment. Never fits on test."""
import argparse,csv,json,pickle
from pathlib import Path
import numpy as np,pandas as pd,torch
from catboost import CatBoostClassifier
from ensemble.meta.common import config,jsonl,write_json
from ensemble.meta.models import predict as cat_predict
from .model import CandidateRouter
from .engine import predict_frame
from .blend import normalize

def score(frame,documents,root,settings):
 outputs=[];all_fold=[]
 for fold in range(5):
  best=json.load(open(root/'blend'/f'fold_{fold}'/'result.json'))['best'];mass=np.zeros(len(frame))
  for kind,weight in best['weights'].items():
   if not weight:continue
   d=root/kind/f'fold_{fold}';info=json.load(open(d/'result.json'))
   if kind=='catboost':
    model=CatBoostClassifier();model.load_model(str(d/'model.cbm'));z=cat_predict(model,'catboost',frame,info['features'],info['categorical'])
   else:
    state=torch.load(d/'model.pt',map_location='cpu',weights_only=False);model=CandidateRouter(state['input_dim'],kind,state['settings']);model.load_state_dict(state['model']);prep=pickle.load(open(d/'preprocessor.pkl','rb'));z=predict_frame(model,prep,frame,documents,settings)
   mass+=weight*normalize(frame,z)
  z=np.log(np.maximum(mass,1e-12));none=frame['candidate'].eq('NONE').to_numpy();z[none]+=frame.loc[none,'vertical_label'].map(best['thresholds']).to_numpy();all_fold.append(z)
 final=np.mean(all_fold,axis=0)
 for d,(_,g) in zip(documents,frame.groupby('chat_id',sort=False)):
  assert d['chat_id']==g.iloc[0]['chat_id'];values=final[g.index];n=list(g['candidate']).index('NONE');positive=[i for i in range(len(g)) if i!=n];best=max(positive,key=lambda i:values[i]) if positive else n;outputs.append(g.iloc[best]['candidate'] if values[best]>values[n] else 'NONE')
 return final,outputs,np.stack(all_fold)

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='ensemble/neural_router/config.yaml');p.add_argument('--features',required=True);p.add_argument('--documents',required=True);p.add_argument('--output',default='ensemble/neural_router/deployment/final');a=p.parse_args();settings=config(a.config);torch.set_num_threads(settings['threads']);frame=pd.read_pickle(a.features).reset_index(drop=True);docs=jsonl(a.documents);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);z,pred,folds=score(frame,docs,Path(settings['output_dir']),settings)
 with open(out/'submission_neural_router.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['chat_id','target_price']);w.writerows((d['chat_id'],p) for d,p in zip(docs,pred))
 with open(out/'candidate_scores.jsonl','w') as f:
  for r,v,fold in zip(frame.to_dict('records'),z,folds.T):f.write(json.dumps(dict(chat_id=r['chat_id'],vertical=r['vertical_label'],candidate=r['candidate'],score=float(v),fold_scores=fold.tolist()),ensure_ascii=False)+'\n')
 write_json(out/'summary.json',dict(dialogues=len(docs),candidates=len(frame),none_predictions=pred.count('NONE'),fit_on_test=False,score_note='Mean offset-adjusted log listwise probabilities; not calibrated probabilities.'))
 print(out)
if __name__=='__main__':main()
