import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def splits(documents, indices, n_splits, seed):
    indices=np.asarray(indices,dtype=int)
    strata=np.array([documents[i]['vertical']+'|'+str(int(documents[i]['target']!='NONE')) for i in indices])
    groups=np.array([documents[i]['payload_hash'] for i in indices])
    cv=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    result=[]
    for train,holdout in cv.split(np.zeros(len(indices)),strata,groups):
        a,b=indices[train],indices[holdout]
        if {documents[i]['chat_id'] for i in a}&{documents[i]['chat_id'] for i in b}: raise AssertionError('Chat leakage')
        if {documents[i]['payload_hash'] for i in a}&{documents[i]['payload_hash'] for i in b}: raise AssertionError('Duplicate dialogue leakage')
        result.append((a,b))
    return result
