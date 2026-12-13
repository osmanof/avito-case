# Token Span Predictor

`prepare_data.py`, `dataset.py` — оконная токенизация; `model.py` — encoder, biaffine scoring и Presence Head; `engine.py` — обучение/инференс; `metrics.py` — оценка; `utils.py` — конфигурация. Выходы содержат span-кандидатов и presence score.

```bash
python candidates/span_predictor/prepare_data.py --config candidates/span_predictor/config.yaml
python candidates/span_predictor/train.py --config candidates/span_predictor/config.yaml
python candidates/span_predictor/evaluate.py --checkpoint models/span/checkpoints/step-0001800 --output candidates/span_predictor/validation
python candidates/span_predictor/predict.py --checkpoint models/span/checkpoints/step-0001800 --tokenizer models/span/tokenizer --input data/test.csv --output ensemble/neural_router/deployment/span_test
```

Финальный checkpoint — шаг 1800. Имена локальных файлов можно менять в аргументе `--checkpoint`. Конфигурация позволяет `--set model=/absolute/path/to/ruRoberta`, `--set data_dir=...`, `--set prepared_dir=...`, `--set output_dir=...`. Tokenizer должен находиться рядом с checkpoint или в ожидаемом родительском каталоге (см. models README). `predictions.jsonl` содержит top-10; роутер берёт top-3.

При перенесённых или символически связанных весах явно задавайте `--tokenizer`: исторический fallback зависит от физического расположения checkpoint.
