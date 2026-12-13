"""Label-blind features and explicit dependency graph for honest ablations."""
import math
import re
import numpy as np


class Features:
    def __init__(self): self.values = {}; self.dependencies = {}; self.categorical = []
    def add(self, name, value, *families, categorical=False):
        self.values[name] = value
        self.dependencies[name] = sorted(set(families))
        if categorical: self.categorical.append(name)


def logp(x):
    return math.log(max(float(x), 1e-12)) if x is not None and math.isfinite(float(x)) else np.nan


def make_features(vertical, payload, candidate, pool, qwen, span, cev):
    """Never accepts a target. Strings are features only; candidate identity is untouched."""
    f = Features(); add = f.add; is_none = candidate == 'NONE'
    text = '\n'.join(m['text'] for m in payload); n = len(payload)
    add('is_none',int(is_none),'identity')
    add('vertical',vertical,'vertical',categorical=True)
    add('vertical_none',vertical if is_none else 'PRICE','vertical',categorical=True)
    form = 'none' if is_none else 'number' if re.fullmatch(r'\d+(?:[ \u00a0\u202f.,]\d+)*', candidate) else 'suffix' if re.search(r'тыс|млн|руб|₽|[кk]$',candidate,re.I) else 'mixed'
    add('candidate_form',form,'candidate',categorical=True)
    add('candidate_length',len(candidate),'candidate')
    add('candidate_digits',sum(c.isdigit() for c in candidate),'candidate')
    add('candidate_spaces',sum(c.isspace() for c in candidate),'candidate')
    add('candidate_letters',sum(c.isalpha() for c in candidate),'candidate')
    add('candidate_tokens',len(candidate.split()),'candidate')
    add('candidate_edge_whitespace',int(candidate != candidate.strip()),'candidate')
    add('candidate_trailing_punctuation',int(bool(candidate) and not candidate[-1].isalnum()),'candidate')
    add('candidate_has_decimal',int(bool(re.search(r'\d[.,]\d',candidate))),'candidate')
    add('candidate_currency',int(bool(re.search(r'руб|₽|[$€]|тыс|млн|[кk]$',candidate,re.I))),'candidate')
    others = [c for c in pool if c != candidate and c != 'NONE']
    add('candidate_substring_of_others',sum(candidate in c for c in others) if not is_none else 0,'candidate')
    add('candidate_contains_others',sum(c in candidate for c in others) if not is_none else 0,'candidate')
    add('dialogue_messages',n,'dialogue')
    add('dialogue_chars',len(text),'dialogue')
    add('dialogue_buyer_fraction',sum(not m['side'] for m in payload)/max(n,1),'dialogue')
    add('dialogue_digit_mentions',len(re.findall(r'\d+',text)),'dialogue')
    add('dialogue_last_seller',int(payload[-1]['side']) if payload else 0,'dialogue')
    add('dialogue_candidate_count',len(pool),'dialogue')
    occurrences=[]; clean_boundaries=0
    if candidate and not is_none:
        pattern=re.compile(re.escape(candidate))
        for i,m in enumerate(payload):
            for match in pattern.finditer(m['text']):
                occurrences.append((i,m['side']))
                left=match.start()==0 or not m['text'][match.start()-1].isalnum()
                right=match.end()==len(m['text']) or not m['text'][match.end()].isalnum()
                clean_boundaries+=left and right
    add('candidate_literal_present',int(bool(occurrences)),'candidate','dialogue')
    add('candidate_occurrences',len(occurrences),'candidate','dialogue')
    add('candidate_buyer_occurrences',sum(not side for _,side in occurrences),'candidate','dialogue')
    add('candidate_seller_occurrences',sum(side for _,side in occurrences),'candidate','dialogue')
    add('candidate_clean_boundaries',clean_boundaries,'candidate','dialogue')
    add('candidate_last_position',max((i/max(n-1,1) for i,_ in occurrences),default=-1),'candidate','dialogue')
    votes=0
    for name, row in qwen.items():
        chosen=int(row['prediction']==candidate); votes+=chosen
        add(f'qwen_{name}_chosen',chosen,'qwen')
        add(f'qwen_{name}_tokens',float(row.get('generated_tokens') or 0),'qwen')
        add(f'qwen_{name}_terminated',int(str(row.get('terminated','')).lower()=='true'),'qwen')
    add('qwen_votes',votes,'qwen')
    add('qwen_any_chosen',int(votes>0),'qwen')
    add('qwen_all_agree',int(len({r['prediction'] for r in qwen.values()})==1),'qwen','agreement')
    entries={c['text']:c for c in span['candidates']}
    current=entries.get(candidate)
    ordered=sorted(span['candidates'],key=lambda c:-c['logit'])
    ranks={c['text']:i+1 for i,c in enumerate(ordered)}
    best_span=ordered[0]['text'] if ordered else 'NONE'
    span_chosen=span['prediction']==candidate
    add('span_listed',int(current is not None),'span')
    add('span_chosen',int(span_chosen),'span','presence')
    add('span_logit',float(current['logit']) if current else np.nan,'span')
    add('span_conditional_probability',float(current['conditional_probability']) if current else np.nan,'span')
    add('span_log_conditional_probability',logp(current['conditional_probability']) if current else np.nan,'span')
    add('span_rank',ranks.get(candidate,np.nan),'span')
    joint=float(span['none_probability']) if is_none else float(current['joint_probability']) if current else np.nan
    add('span_joint_probability',joint,'span','presence')
    add('span_log_joint_probability',logp(joint),'span','presence')
    add('presence_logit',float(span['presence_logit']),'presence')
    add('presence_probability',float(span['presence_probability']),'presence')
    add('presence_none_probability',float(span['none_probability']),'presence')
    add('presence_logit_if_none',float(span['presence_logit'])*is_none,'presence')
    add('presence_logit_if_price',float(span['presence_logit'])*(not is_none),'presence')
    positions=current.get('positions',[]) if current else []
    add('span_positions',len(positions),'span')
    add('span_buyer_positions',sum(p.get('role')=='buyer' for p in positions),'span')
    add('span_seller_positions',sum(p.get('role')=='seller' for p in positions),'span')
    add('span_length_difference_from_top',len(candidate)-len(best_span),'span','candidate')
    add('span_boundary_substring_of_top',int(not is_none and candidate!=best_span and candidate in best_span),'span','candidate')
    span_other=max((c['logit'] for c in ordered if c['text']!=candidate),default=np.nan)
    add('span_logit_minus_best_other',float(current['logit'])-span_other if current else np.nan,'span','margins')
    add('span_log_joint_minus_none',logp(joint)-logp(span['none_probability']),'span','presence','margins')
    cev_order=sorted(cev,key=lambda c:-cev[c])
    cev_top=cev_order[0] if cev_order else None
    cev_logit=cev.get(candidate,np.nan)
    add('cev_available',int(candidate in cev),'cev')
    add('cev_logit',cev_logit,'cev')
    add('cev_rank',cev_order.index(candidate)+1 if candidate in cev else np.nan,'cev')
    add('cev_chosen',int(candidate==cev_top),'cev')
    add('cev_margin_to_none',cev_logit-cev.get('NONE',np.nan),'cev','margins')
    cev_other=max((score for c,score in cev.items() if c!=candidate),default=np.nan)
    add('cev_margin_to_best_other',cev_logit-cev_other,'cev','margins')
    add('cev_top_gap',cev[cev_order[0]]-cev[cev_order[1]] if len(cev_order)>1 else np.nan,'cev','margins')
    add('agreement_qwen_span',int(votes>0 and span_chosen),'agreement','qwen','span','presence')
    add('agreement_qwen_cev',int(votes>0 and candidate==cev_top),'agreement','qwen','cev')
    add('agreement_span_cev',int(span_chosen and candidate==cev_top),'agreement','span','cev','presence')
    add('agreement_all_three',int(votes>0 and span_chosen and candidate==cev_top),'agreement','qwen','span','cev','presence')
    add('agreement_span_cev_rank_difference',ranks.get(candidate,np.nan)-(cev_order.index(candidate)+1 if candidate in cev else np.nan),'agreement','span','cev')
    return f


def select_features(schema, dropped=()):
    forbidden=set(dropped)
    return [name for name,deps in schema['dependencies'].items() if not forbidden.intersection(deps)]
