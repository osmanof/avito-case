# Ансамблирование

## Подготовка данных

Для обучения моделей необходимо получить предсказания четырех Qwen (SFT Final, SFT 2400, DPO 25% и DPO 75%) и Token Span Predictor на валидационной выборке.

Оценки CEV и Teacher Forcing вычисляются для кандидатов SFT Final, SFT 2400, первых трех кандидатов Token Span Predictor и `NONE`. Для кандидатов, полученных только от DPO, отсутствие этих оценок учитывается отдельными признаками.

Команда для подготовки признаков:

```bash
python -m ensemble.neural_router.prepare_teacher \
    --input data/val.csv \
    --final candidates/span_predictor/artifacts/validation_exports/qwen_final_val.csv \
    --checkpoint-2400 candidates/span_predictor/artifacts/validation_exports/qwen_checkpoint_2400_val.csv \
    --span candidates/span_predictor/artifacts/validation_exports/span_checkpoint_1800_val_top10.jsonl \
    --scores ensemble/neural_router/deployment/teacher_validation/qwen_teacher_forced_val_scores.jsonl \
    --output ensemble/meta/results_teacher

python -m ensemble.neural_router.prepare \
    --config ensemble/neural_router/config.yaml
```

Данные, полученные при Hard Negative Mining, используются только для анализа различий между обучающей и валидационной выборками. Сами метамодели обучаются на валидационной выборке (потому что train было уже недостаточно).

## Обучение

Для обучения использовал вложенную кросс-валидацию (5 внешних и 3 внутренних разбиения). Одинаковые диалоги при разбиении попадают в одну группу.

```bash
python -m ensemble.meta.make_folds \
    --documents ensemble/neural_router/results/documents.jsonl

python -m ensemble.neural_router.train \
    --config ensemble/neural_router/config.yaml \
    --model mlp

python -m ensemble.neural_router.train --model transformer
python -m ensemble.neural_router.train --model catboost
python -m ensemble.neural_router.blend
```

Параметры обучения размещены в `neural_router/config.yaml`. Веса моделей в ансамбле и поправки к оценке `NONE` подбираются на внутренних разбиениях при запуске `blend`.

В результате получаем по пять обученных MLP, Transformer и CatBoost. Для воспроизведения использованных разбиений можно взять `models/router/folds.json`.

Если хотите заново обучить метамодели, измените `output_dir` в конфигурации, чтобы не перезаписать скачанные веса. Путь к `documents.jsonl` в команде `make_folds` также нужно изменить.

## Инференс

Предварительно нужно скачать веса (см. [README](../README.md)) и получить предсказания четырех Qwen и Token Span Predictor на тестовой выборке:

- [Qwen (SFT и DPO)](../candidates/sft/README.md)
- [Token Span Predictor](../candidates/span_predictor/README.md)

Пути к данным и предсказаниям размещены в `neural_router/inference.yaml`.

```bash
python -m ensemble.neural_router.deployment_inputs

python -m ensemble.neural_router.cev_fill \
    --rows ensemble/neural_router/deployment/cev_missing_rows.jsonl \
    --checkpoint models/cev/best.pt \
    --output ensemble/neural_router/deployment/cev_filled.jsonl

python -m ensemble.neural_router.teacher_test \
    --input data/test.csv \
    --candidates ensemble/neural_router/deployment/teacher_candidates.jsonl \
    --adapter models/sft_final \
    --output-dir ensemble/neural_router/deployment/teacher_test \
    --device cuda \
    --dtype bf16 \
    --readout-dtype fp32 \
    --mode cache \
    --prefix-chunk-size 512

python -m ensemble.neural_router.build_test_features

python -m ensemble.neural_router.predict_final \
    --features ensemble/neural_router/deployment/test_pairs.pkl \
    --documents ensemble/neural_router/deployment/test_documents.jsonl

python -m ensemble.neural_router.verify_submission
```

Если оценки CEV уже вычислялись, их можно поместить в `ensemble/neural_router/deployment/cev_cache.jsonl`. В таком случае CEV оценит только оставшихся кандидатов. Если оценены все кандидаты, вместо запуска `cev_fill` достаточно создать пустой `cev_filled.jsonl` в том же каталоге.

Веса метамоделей по умолчанию берутся из `models/router/`. Если вы обучили собственные метамодели, передайте путь к соответствующей конфигурации через `--config` при запуске `build_test_features` и `predict_final`.

Итоговый файл хранится в `ensemble/neural_router/deployment/final/answer.csv`.
