import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_metrics(rows, scores, verticals):
    groups = {v: dict(P=0, T=0, C=0) for v in verticals}
    exact = oracle = 0; tops = {k: 0 for k in (1, 3, 5)}; labels = []; logits = []
    for row, values in zip(rows, scores):
        if row['vertical'] not in groups: raise ValueError(f"Unknown vertical {row['vertical']}")
        candidates = row['candidates']; order = sorted(range(len(values)), key=lambda i: -values[i])
        target = row['target']; predicted = candidates[order[0]]; g = groups[row['vertical']]
        g['P'] += predicted != 'NONE'; g['T'] += target != 'NONE'; g['C'] += predicted == target and target != 'NONE'
        exact += predicted == target; oracle += target in candidates
        for k in tops: tops[k] += target in [candidates[i] for i in order[:k]]
        labels.extend(int(c == target) for c in candidates); logits.extend(values)
    for g in groups.values():
        g['precision'] = g['C'] / g['P'] if g['P'] else 0.0
        g['recall'] = g['C'] / g['T'] if g['T'] else 0.0
        g['f1'] = 2 * g['C'] / (g['P'] + g['T']) if g['P'] + g['T'] else 0.0
    n = max(1, len(rows)); y = np.array(labels); z = np.array(logits)
    return dict(by_vertical=groups, macro_f1=sum(g['f1'] for g in groups.values()) / len(verticals), exact_match=exact/n, candidate_oracle_recall=oracle/n,
                **{f'top_{k}_recall': v/n for k, v in tops.items()},
                roc_auc=float(roc_auc_score(y, z)) if len(set(labels)) == 2 else None,
                pr_auc=float(average_precision_score(y, z)) if len(set(labels)) == 2 else None,
                loss=float(np.mean(np.logaddexp(0, z) - y*z)) if len(y) else None)
