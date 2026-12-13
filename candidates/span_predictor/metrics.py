"""Competition metric and candidate/boundary diagnostics (exact strings only)."""
from utils import VERTICALS


def compute_metrics(docs, results):
    if len(docs) != len(results):
        raise ValueError('Prediction count mismatch')
    per_vertical = {}
    for vertical in VERTICALS:
        pairs = [(d, r) for d, r in zip(docs, results) if d['vertical'] == vertical]
        P = sum(r['prediction'] != 'NONE' for _, r in pairs)
        T = sum(d['target'] != 'NONE' for d, _ in pairs)
        C = sum(d['target'] == r['prediction'] and d['target'] != 'NONE' for d, r in pairs)
        per_vertical[vertical] = dict(P=P, T=T, C=C, f1=2*C/(P+T) if P+T else 0.,
                                      precision=C/P if P else 0., recall=C/T if T else 0., count=len(pairs),
                                      missed_prices=sum(d['target'] != 'NONE' and r['prediction'] == 'NONE' for d,r in pairs),
                                      false_extractions=sum(d['target'] == 'NONE' and r['prediction'] != 'NONE' for d,r in pairs),
                                      wrong_prices=sum(d['target'] != 'NONE' and r['prediction'] != 'NONE' and d['target'] != r['prediction'] for d,r in pairs))
    positives = sum(d['target'] != 'NONE' for d in docs)
    def positive_recall(predicate):
        return sum(d['target'] != 'NONE' and predicate(d, r) for d, r in zip(docs, results)) / positives if positives else 0.
    boundary_stats = {}
    for doc in docs:
        key = doc['span_status']
        boundary_stats[key] = boundary_stats.get(key, 0) + 1
    return dict(macro_f1=sum(v['f1'] for v in per_vertical.values()) / 4,
                exact_match=sum(d['target'] == r['prediction'] for d, r in zip(docs, results))/len(docs),
                per_vertical=per_vertical,
                missed_prices=sum(d['target'] != 'NONE' and r['prediction'] == 'NONE' for d, r in zip(docs, results)),
                false_extractions=sum(d['target'] == 'NONE' and r['prediction'] != 'NONE' for d, r in zip(docs, results)),
                wrong_prices=sum(d['target'] != 'NONE' and r['prediction'] != 'NONE' and d['target'] != r['prediction'] for d, r in zip(docs, results)),
                token_span_oracle_recall=sum(d['span_status'] == 'ok' for d in docs)/positives if positives else 0.,
                candidate_recall={str(k): positive_recall(lambda d, r: d['target'] in [c['text'] for c in r['candidates'][:k]]) for k in (1, 3, 5, 10)},
                span_status_counts=boundary_stats,
                boundary_errors_among_wrong=sum(d['target'] != 'NONE' and r['prediction'] != d['target'] and
                    bool(r['prediction']) and r['prediction'] != 'NONE' and
                    (r['prediction'] in d['target'] or d['target'] in r['prediction'])
                    for d, r in zip(docs, results)))
