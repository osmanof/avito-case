import numpy as np
from catboost import CatBoostClassifier,CatBoostRanker,Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler


def group_weights(frame):
    counts=frame.groupby('chat_id')['chat_id'].transform('size').to_numpy()
    return 1/counts


def pool(frame,features,categorical,labeled=True,ranking=False,weighted=True):
    if ranking:
        # All callers supply complete documents in contiguous original row order.
        runs=(frame['chat_id']!=frame['chat_id'].shift()).sum()
        if runs!=frame['chat_id'].nunique(): raise ValueError('Ranker groups must be contiguous')
    return Pool(frame[features],label=frame['label'] if labeled else None,cat_features=categorical,
                group_id=frame['chat_id'] if ranking else None,
                weight=group_weights(frame) if labeled and weighted and not ranking else None)


def fit(kind,frame,features,categorical,params,cfg,seed):
    categorical=[f for f in categorical if f in features]
    if kind=='logistic':
        numeric=[f for f in features if f not in categorical]
        prep=ColumnTransformer([
            ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),numeric),
            ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)])
        model=Pipeline([('prep',prep),('classifier',LogisticRegression(C=params['C'],max_iter=cfg['logistic']['max_iter'],solver=cfg['logistic']['solver'],random_state=seed))])
        model.fit(frame[features],frame['label'],classifier__sample_weight=group_weights(frame) if cfg['sample_weight']=='equal_dialogue' else np.ones(len(frame)))
        return model
    settings={k:v for k,v in cfg['catboost'].items() if k!='grid'}
    settings.update(params,random_seed=seed,task_type='CPU',verbose=False,allow_writing_files=False)
    if kind=='ranker':
        settings.update(loss_function=cfg['ranker']['loss_function'],iterations=params.get('iterations',cfg['ranker']['iterations']))
        model=CatBoostRanker(**settings)
    else: model=CatBoostClassifier(loss_function='Logloss',**settings)
    model.fit(pool(frame,features,categorical,ranking=kind=='ranker',weighted=cfg['sample_weight']=='equal_dialogue'))
    return model


def predict(model,kind,frame,features,categorical):
    if kind=='logistic': return np.asarray(model.decision_function(frame[features]),dtype=float)
    data=pool(frame,features,[f for f in categorical if f in features],labeled=False,ranking=kind=='ranker',weighted=False)
    return np.asarray(model.predict(data,**({'prediction_type':'RawFormulaVal'} if kind=='catboost' else {})),dtype=float)


def importance(model,kind,frame,features,categorical):
    if kind=='logistic':
        names=model.named_steps['prep'].get_feature_names_out()
        values=np.abs(model.named_steps['classifier'].coef_[0])
        return list(zip(names.tolist(),values.tolist()))
    data=pool(frame,features,[f for f in categorical if f in features],ranking=kind=='ranker')
    return list(zip(features,model.get_feature_importance(data=data,type='PredictionValuesChange').tolist()))
