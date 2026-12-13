# Token Span Predictor

Модель построена на базе ruRoBERTa. Для оценки границ подстрок используется биаффинный скоринг, для оценки наличия ответа в диалоге — Presence Head.

## Подготовка данных

```bash
python candidates/span_predictor/prepare_data.py \
    --config candidates/span_predictor/config.yaml
```

## Обучение

```bash
python candidates/span_predictor/train.py \
    --config candidates/span_predictor/config.yaml
```

Параметры обучения размещены в `config.yaml`. Для изменения отдельных параметров можно использовать `--set KEY=VALUE`.

Максимальное число эпох — 8. Валидация проводится каждые 100 шагов и в конце каждой эпохи. Если Macro-F1 не улучшается в течение двух эпох, обучение прекращается.

## Валидация

Лучший результат на валидационной выборке (Macro-F1 = 0.88856) получил на 1800 шаге. Этот чекпоинт и использовал в ансамбле.

```bash
python candidates/span_predictor/evaluate.py \
    --checkpoint models/span/checkpoints/step-0001800 \
    --output candidates/span_predictor/validation
```

## Инференс

```bash
python candidates/span_predictor/predict.py \
    --checkpoint models/span/checkpoints/step-0001800 \
    --tokenizer models/span/tokenizer \
    --input data/test.csv \
    --output ensemble/neural_router/deployment/span_test
```

В `predictions.jsonl` сохраняются 10 наиболее вероятных подстрок для каждого диалога и оценка Presence Head. При ансамблировании используются только первые три кандидата.
