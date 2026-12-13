# Cross-Encoder Verifier

Бинарный классификатор на базе ruRoBERTa. На вход подается диалог и один из кандидатов на ответ. Модель оценивает, является ли данный кандидат правильным ответом.

## Подготовка данных

```bash
python -m scoring.cross_encoder.prepare_data \
    --config scoring/cross_encoder/config.yaml \
    --data-dir data
```

## Обучение

```bash
python -m scoring.cross_encoder.train \
    --config scoring/cross_encoder/config.yaml
```

Параметры обучения и пути к данным размещены в `config.yaml`.

## Валидация

```bash
python -m scoring.cross_encoder.score_external \
    --checkpoint models/cev/best.pt \
    --external-candidates ensemble/neural_router/deployment/teacher_candidates.jsonl \
    --validation data/val.csv \
    --output-dir scoring/cross_encoder/external_validation
```

## Инференс

```bash
python -m ensemble.neural_router.cev_fill
```

Модель оценивает кандидатов, полученных от SFT и Token Span Predictor. Для кандидатов, которые появились только после добавления DPO, оценка CEV отсутствует (это учитывается отдельным признаком при ансамблировании).

Результаты сохраняются в JSONL с полями `chat_id`, `vertical`, `candidate`, `logit` и `score`.
