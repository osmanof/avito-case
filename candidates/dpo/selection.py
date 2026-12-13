"""Cheap post-scoring diagnostics, without extra model passes or threshold tuning."""
from collections import defaultdict, Counter
from balance import balanced_select


def one_per_dialogue(records):
    groups=defaultdict(list)
    for r in records:groups[r['dialogue_id']].append(r)
    return [max(rs,key=lambda r:(r['natural_error'],r['rejected_minus_chosen'],r['pair_id'])) for rs in groups.values()]


def diagnostics(records,vertical_cap=.35,type_cap=.5):
    result=[]
    for gap in (1,3,5,10,None):
        hard=[r for r in records if gap is None or r['rejected_minus_chosen']>=-gap]
        one=one_per_dialogue(hard)
        n=len(one)
        vertical=balanced_select(one,n,vertical_cap,1.)
        both=balanced_select(one,n,vertical_cap,type_cap)
        result.append(dict(max_gap_nats=gap,unique_eligible_pairs=len(hard),after_one_per_dialogue=n,
            lost_one_per_dialogue=len(hard)-n,after_vertical_quotas=len(vertical),
            lost_vertical_quotas=n-len(vertical),after_all_quotas=len(both),
            additional_lost_type_quota=len(vertical)-len(both),lost_all_quotas=n-len(both),
            final_verticals=dict(Counter(r['vertical'] for r in both))))
    return result


def markdown(rows):
    lines=['## Отбор при разных max_gap (без дополнительного GPU-scoring)', '',
        'gap = chosen sequence_logprob − rejected sequence_logprob; EOS включён. Порог не выбирается по validation. Потери показаны последовательно: одна пара → вертикали → тип rejected. Лимит размера датасета здесь отключён.', '',
        '| max_gap | Все пары | После 1/диалог | Потеря 1/диалог | После вертикалей | Потеря вертикали | После всех квот | Доп. потеря тип |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| '+' | '.join(str(x) for x in (r['max_gap_nats'] if r['max_gap_nats'] is not None else 'без ограничения',
            r['unique_eligible_pairs'],r['after_one_per_dialogue'],r['lost_one_per_dialogue'],r['after_vertical_quotas'],
            r['lost_vertical_quotas'],r['after_all_quotas'],r['additional_lost_type_quota']))+' |')
    return '\n'.join(lines)+'\n'
