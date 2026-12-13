# Данные

Разместите локально `train.csv`, `val.csv`, `test.csv` либо передавайте пути через аргументы/конфигурацию. CSV: `chat_id`, `vertical`, `payload`; train/val также содержат строковый `target` (цена или `NONE`). `payload` — JSON-список сообщений с полями `side` (bool) и `text` (str). Вертикали: Goods, Realty, Services, Transport. Test не должен содержать target.

Исходные CSV и содержимое диалогов не публикуются. SFT-подготовка: `python candidates/sft/prepare_data.py --data-dir data --output-dir candidates/sft/prepared`. Другие подготовительные скрипты находятся рядом с моделями. `generate_dataset.py` исходного проекта использовал внешнюю генерацию и не нужен финальному решению; он не перенесён.
