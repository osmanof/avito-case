# SFT

Для дообучения Qwen3-4B-Instruct-2507 использовались Unsloth, TRL и LoRA.

## Подготовка данных

```bash
python candidates/sft/prepare_data.py --data-dir data --output-dir candidates/sft/prepared
```

## Обучение

```bash
python candidates/sft/train.py \
    --data-dir candidates/sft/prepared \
    --output-dir persistent_volume/sft_train \
    --batch-size 8 \
    --effective-batch-size 16 \
    --max-length 2048 \
    --epochs 3 \
    --save-steps 200 \
    --save-total-limit 3
```

Параметры обучения размещены в `recorded_training.json`. Обучение SFT Final продолжалось с checkpoint 2400. Если хотите продолжить обучение с определенного checkpoint, используйте `--resume-from-checkpoint`.

## Валидация

```bash
python candidates/sft/evaluate.py \
    --input data/val.csv \
    --adapter models/sft_final \
    --output-dir candidates/sft/validation_final \
    --device cuda \
    --dtype bf16 \
    --no-merge-adapter
```

## Инференс

```bash
python candidates/sft/predict.py \
    --input data/test.csv \
    --adapter models/sft_final \
    --output-dir ensemble/neural_router/deployment/qwen_final \
    --device cuda \
    --dtype bf16 \
    --no-merge-adapter \
    --batch-size 32 \
    --max-new-tokens 64 \
    --max-batch-tokens 16384 \
    --seed 42
```

Для остальных моделей (в том числе DPO) используются те же команды, но с другими значениями `--adapter` и `--output-dir`:

| Модель | `--adapter` | `--output-dir` |
|---|---|---|
| SFT Final | `models/sft_final` | `ensemble/neural_router/deployment/qwen_final` |
| SFT 2400 | `models/sft_2400` | `ensemble/neural_router/deployment/qwen_2400` |
| DPO 25% | `models/dpo25` | `ensemble/neural_router/deployment/dpo25` |
| DPO 75% | `models/dpo75` | `ensemble/neural_router/deployment/dpo75` |

Если веса Qwen уже скачаны, можно указать путь к ним через `--model` и передать `--local-files-only`.

При прерывании инференса достаточно повторно выполнить команду (готовые предсказания сохраняются).

На выходе получаем два файла:

- `answer.csv` — предсказания в формате соревнования.
- `answer_details.csv` — предсказания с дополнительными полями (`row_index`, `chat_id`, `vertical`, `prediction`), которые используются при ансамблировании.
