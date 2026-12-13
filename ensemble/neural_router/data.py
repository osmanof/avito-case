import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline


def make_preprocessor(features,categorical):
    categorical=[name for name in categorical if name in features]; numeric=[name for name in features if name not in categorical]
    return ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),numeric),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)])


def pack(frame,transformed,documents,clip=8.):
    transformed=np.clip(np.asarray(transformed,dtype=np.float32),-clip,clip)
    by_id={id:group for id,group in frame.groupby('chat_id',sort=False)}; position={int(index):i for i,index in enumerate(frame.index)}
    maximum=max(len(by_id[d['chat_id']]) for d in documents); x=np.zeros((len(documents),maximum,transformed.shape[1]),dtype=np.float32); valid=np.zeros((len(documents),maximum),dtype=bool); labels=np.full(len(documents),-100,dtype=np.int64); rows=[]
    for i,d in enumerate(documents):
        group=by_id[d['chat_id']]; indices=[position[int(j)] for j in group.index]; n=len(indices)
        x[i,:n]=transformed[indices]; valid[i,:n]=True
        candidates=group['candidate'].tolist()
        if d['target'] in candidates: labels[i]=candidates.index(d['target'])
        rows.append(group.index.to_numpy())
    return torch.from_numpy(x),torch.from_numpy(valid),torch.from_numpy(labels),rows
