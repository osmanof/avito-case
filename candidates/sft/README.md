# SFT и Qwen inference

`common.py` сохраняет официальный формат prompt, токенизацию и метрику; `prepare_data.py` преобразует CSV в conversational JSONL. `train.py` — прежний Unsloth/TRL LoRA; `tracking.py` сохраняет адаптеры. `inference.py`, `batching.py`, `prediction_store.py` реализуют генерацию и возобновление, `predict.py`/`evaluate.py` — CLI.

```bash
python candidates/sft/prepare_data.py --data-dir data --output-dir candidates/sft/prepared
python candidates/sft/train.py --data-dir candidates/sft/prepared --output-dir persistent_volume/sft_train --batch-size 8 --effective-batch-size 16 --max-length 2048 --epochs 3 --save-steps 200 --save-total-limit 3
python candidates/sft/evaluate.py --input data/val.csv --adapter models/sft_final --output-dir candidates/sft/validation_final --device cuda --dtype bf16 --no-merge-adapter
python candidates/sft/predict.py --input data/test.csv --adapter models/sft_final --output-dir ensemble/neural_router/deployment/qwen_final --device cuda --dtype bf16 --no-merge-adapter --batch-size 32 --max-new-tokens 64 --max-batch-tokens 16384 --seed 42
```

Команда обучения показывает старт с нуля; исторический Final продолжал checkpoint 2400. `--save-total-limit 3` служит сохранению промежуточного 2400 при новом запуске, это не исторический параметр (был 3). Остальные записанные настройки — `recorded_training.json`; возобновление задаётся `--resume-from-checkpoint`. Значения эпох/номеров шагов зависят от исходных данных.

Повторите predict для `models/sft_2400`, `models/dpo25`, `models/dpo75` с выходами соответственно `deployment/qwen_2400`, `deployment/dpo25`, `deployment/dpo75` внутри `ensemble/neural_router`. Для локального base-model используйте `--model /absolute/path/to/Qwen` и `--local-files-only`. Выход `answer_details.csv` содержит row_index, chat_id, vertical и prediction; `answer.csv` — submission отдельного эксперта. Оба файла приватные.
