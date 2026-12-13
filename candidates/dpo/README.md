# Hard Negative Mining и DPO

`audit.py` проверяет train и группы диалогов; `negative_candidates.py`, `prepare.py` собирают negatives; `generate_train.py` и `score_train.py` применяют SFT Final. `selection.py`, `balance.py`, `build.py` создают preference JSONL. `run_mining.py` объединяет этапы с временным бюджетом. `train.py`/`dpo_loss.py` обучают policy при замороженном SFT reference. `sft_bridge.py` подключает исходные SFT-функции и проверяет fingerprint Final из `source_identity.json`.

```bash
python candidates/dpo/run_mining.py --train data/train.csv --adapter models/sft_final --output-dir persistent_volume/dpo_preparation --device cuda
python candidates/dpo/build.py --train data/train.csv --mining-dir persistent_volume/dpo_preparation/mining --output-dir persistent_volume/dpo_gap10/dataset --adapter models/sft_final --max-gap 10 --max-pairs 6000
```

Финальный вариант gap10 использовал `--max-gap 10`; default build равен 3. Выход build: `dpo_train.jsonl`, manifest и материалы ручного просмотра. После проверки конкретного dataset запускается:

```bash
python candidates/dpo/train.py --dataset persistent_volume/dpo_gap10/dataset/dpo_train.jsonl --approved-dataset-sha256 SHA256_ПРОВЕРЕННОГО_ФАЙЛА --adapter models/sft_final --output-dir persistent_volume/dpo_gap10/training
```

`SHA256_ПРОВЕРЕННОГО_ФАЙЛА` замените фактическим хешем из manifest. Исходный train gate сохранён. Настройки — `training_config.yaml`, изменения путей/значений доступны через `--set KEY=VALUE`. Исторические checkpoints 25% и 75% — `checkpoint-0000025/adapter/policy` и `checkpoint-0000075/adapter/policy`; при новом mining номера могут измениться. Inference выполняется `candidates/sft/predict.py --adapter ...` (см. SFT README). Полные CSV каждого эксперта нужны для всех вертикалей.
