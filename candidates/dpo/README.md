# Hard Negative Mining и DPO

Для построения датасета предпочтений использовался Hard Negative Mining на основе предсказаний SFT Final.

## Подготовка данных

```bash
python candidates/dpo/run_mining.py \
    --train data/train.csv \
    --adapter models/sft_final \
    --output-dir persistent_volume/dpo_preparation \
    --device cuda

python candidates/dpo/build.py \
    --train data/train.csv \
    --mining-dir persistent_volume/dpo_preparation/mining \
    --output-dir persistent_volume/dpo_gap10/dataset \
    --adapter models/sft_final \
    --max-gap 10 \
    --max-pairs 6000
```

По умолчанию `--max-gap` равен 3. Для итогового решения использовал 10.

Датасет предпочтений сохраняется в `dpo_train.jsonl`.

## Обучение

```bash
python candidates/dpo/train.py \
    --dataset persistent_volume/dpo_gap10/dataset/dpo_train.jsonl \
    --approved-dataset-sha256 SHA256 \
    --adapter models/sft_final \
    --output-dir persistent_volume/dpo_gap10/training
```

В качестве `--approved-dataset-sha256` нужно передать контрольную сумму датасета (ее можно найти в манифесте).

Параметры обучения размещены в `training_config.yaml`. Для изменения отдельных параметров можно использовать `--set KEY=VALUE`.

В качестве reference model используется SFT Final (ее веса в процессе DPO не меняются).

## Инференс

В итоговом решении использовал два checkpoint:

| Модель | Checkpoint |
|---|---|
| DPO 25% | `checkpoint-0000025/adapter/policy` |
| DPO 75% | `checkpoint-0000075/adapter/policy` |

При повторном обучении номера checkpoint могут отличаться.

Инференс выполняется так же, как и для [SFT](../sft/README.md), но с адаптерами `models/dpo25` и `models/dpo75`. Предсказания обеих моделей нужны для всех четырех вертикалей.
