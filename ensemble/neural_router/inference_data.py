"""Label-blind feature construction for deployment; mirrors validation preparation exactly."""
import json
import numpy as np
import pandas as pd
from ensemble.meta.features import make_features
from ensemble.meta.teacher_features import add_teacher


def old_pool(rows,experts,spans):
    return {r['chat_id']:list(dict.fromkeys([experts['checkpoint_2400'][r['chat_id']]['prediction'],experts['final'][r['chat_id']]['prediction'],*(c['text'] for c in spans[r['chat_id']]['candidates'][:3]),'NONE'])) for r in rows}


def teacher_frame_from_scores(rows,experts,spans,records):
    pools=old_pool(rows,experts,spans); data=[]
    for r in rows:
        for c in pools[r['chat_id']]: data.append(dict(chat_id=r['chat_id'],vertical_label=r['vertical'],candidate=c))
    frame,schema=add_teacher(pd.DataFrame(data),dict(dependencies={},categorical=[]),records,{r['chat_id']:experts['final'][r['chat_id']]['prediction'] for r in rows})
    return frame,schema


def build(rows,experts,spans,cev,teacher,teacher_schema):
    tf_names=[name for name,deps in teacher_schema['dependencies'].items() if 'tf' in deps]
    tf_globals=[name for name in tf_names if 'entropy' in name or 'top_gap' in name or 'top_price_gap' in name or name.startswith('tf_final_')]
    tf={(r['chat_id'],r['candidate']):r for r in teacher.to_dict('records')}; pairs=[]; documents=[]
    for r in rows:
        id=r['chat_id']; qwen={name:source[id] for name,source in experts.items()}; span=spans[id]; payload=json.loads(r['payload']) if isinstance(r['payload'],str) else r['payload']
        candidates=list(dict.fromkeys([*(qwen[name]['prediction'] for name in ['final','checkpoint_2400','dpo25','dpo75']),*(c['text'] for c in span['candidates'][:3]),'NONE']))
        known_cev={c:cev[(id,c)] for c in candidates if (id,c) in cev}; known_tf={c:tf[(id,c)] for c in candidates if (id,c) in tf}; reference=known_tf['NONE']
        for candidate in candidates:
            f=make_features(r['vertical'],payload,candidate,candidates,qwen,span,known_cev); values=f.values
            values.update(cev_missing=int(candidate not in known_cev),cev_coverage=len(known_cev)/len(candidates),tf_available=int(candidate in known_tf),tf_missing=int(candidate not in known_tf),tf_coverage=len(known_tf)/len(candidates))
            for name in tf_names: values[name]=known_tf[candidate][name] if candidate in known_tf else reference[name] if name in tf_globals else np.nan
            pairs.append(dict(chat_id=id,vertical_label=r['vertical'],candidate=candidate,label=None,**values))
        documents.append(dict(chat_id=id,vertical=r['vertical'],target=None,candidates=candidates))
    return pd.DataFrame(pairs),documents
