# Cross-Encoder Verifier

`prepare_data.py`, `candidate_generator.py`, `dataset.py` создают пары диалог/кандидат; `model.py` и `train.py` обучают verifier; `evaluate.py`, `score_external.py` и `predict.py` оценивают сохранённые веса.

```bash
python -m scoring.cross_encoder.prepare_data --config scoring/cross_encoder/config.yaml --data-dir data
python -m scoring.cross_encoder.train --config scoring/cross_encoder/config.yaml
python -m scoring.cross_encoder.score_external --checkpoint models/cev/best.pt --external-candidates ensemble/neural_router/deployment/teacher_candidates.jsonl --validation data/val.csv --output-dir scoring/cross_encoder/external_validation
```

Пути backbone/cache/output/prepared задаются в YAML. Для test и неполного cache используется `python -m ensemble.neural_router.cev_fill` из ensemble README; выход — JSONL с chat_id, vertical, candidate, logit и score. CEV оценивает исходный пул SFT+Span, а новые DPO-кандидаты имеют индикатор отсутствующей оценки.
