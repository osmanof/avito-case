# Признаки, nested CV и финальный blend

`meta/features.py` — исходные признаки Qwen/Span/CEV; `meta/teacher_features.py` — TF-признаки; `meta/metrics.py` — официальная метрика, выбор кандидата и NONE-offsets. `meta/models.py` сохранён целиком: реализации нескольких моделей находились в одном файле, финальный роутер вызывает CatBoost. `meta/train.py` содержит только необходимые исходные функции CV; `meta/argmax.py` — неизменённая функция из старого reranker-модуля, без экспериментальных зависимостей. `meta/splits.py` группирует одинаковые payload.

`neural_router/model.py` содержит обе исходные архитектуры, `data.py` и `engine.py` — preprocessing/listwise loss. `train.py` обучает внешние folds, `blend.py` выбирает веса/offsets на внутренних OOF. `inference_data.py` сохраняет старый пул для TF/CEV и расширяет его DPO-кандидатами. `prepare.py` собирает validation-признаки и диагностический inventory, `predict_final.py` формирует CSV без обучения.

## Validation и обучение метамоделей

Пути validation CSV, четырёх expert CSV, Span JSONL, CEV JSONL, mining train CSV и SFT train predictions указываются в `neural_router/config.yaml`. Можно указать абсолютные пути исходных локальных артефактов. Эти приватные файлы не копируются в Git. Для TF нужен исходный пул SFT2400, SFT Final, Span top-3 и NONE; его можно сформировать `deployment_inputs`, временно направив `inference.yaml` на validation и её четыре expert CSV. Выходы validation сохраните отдельно перед test. CEV/TF считаются только для этого пула, расширенные DPO-кандидаты получают missing flags.

После teacher scoring подготовьте TF-признаки (здесь пути соответствуют артефактам, описанным в config):

```bash
python -m ensemble.neural_router.prepare_teacher --input data/val.csv --final candidates/span_predictor/artifacts/validation_exports/qwen_final_val.csv --checkpoint-2400 candidates/span_predictor/artifacts/validation_exports/qwen_checkpoint_2400_val.csv --span candidates/span_predictor/artifacts/validation_exports/span_checkpoint_1800_val_top10.jsonl --scores ensemble/neural_router/deployment/teacher_validation/qwen_teacher_forced_val_scores.jsonl --output ensemble/meta/results_teacher
python -m ensemble.neural_router.prepare --config ensemble/neural_router/config.yaml
python -m ensemble.meta.make_folds --documents ensemble/neural_router/results/documents.jsonl
python -m ensemble.neural_router.train --config ensemble/neural_router/config.yaml --model mlp
python -m ensemble.neural_router.train --model transformer
python -m ensemble.neural_router.train --model catboost
python -m ensemble.neural_router.blend
```

`make_folds` сохраняет прежнюю генерацию 5×3 split в `ensemble/meta/results/folds.json`; для точного исторического запуска используйте исходный folds.json. Mining-файлы нужны `prepare` только для диагностики train/validation shift, метамодели обучаются на validation с nested CV. Train mining с добавленным target не используется как естественный пул роутера. `meta/prepare_data.py` сохранён для чтения прежнего validation ZIP, но для приведённого маршрута не нужен.

## Финальный test inference

Обученные веса уже находятся в models (см. models README). Сформируйте **полные** CSV четырёх Qwen командами SFT README, Span командой Span README. Проверьте `neural_router/inference.yaml`; затем:

```bash
python -m ensemble.neural_router.deployment_inputs
python -m ensemble.neural_router.cev_fill --rows ensemble/neural_router/deployment/cev_missing_rows.jsonl --checkpoint models/cev/best.pt --output ensemble/neural_router/deployment/cev_filled.jsonl
python -m ensemble.neural_router.teacher_test --input data/test.csv --candidates ensemble/neural_router/deployment/teacher_candidates.jsonl --adapter models/sft_final --output-dir ensemble/neural_router/deployment/teacher_test --device cuda --dtype bf16 --readout-dtype fp32 --mode cache --prefix-chunk-size 512
python -m ensemble.neural_router.build_test_features
python -m ensemble.neural_router.predict_final --features ensemble/neural_router/deployment/test_pairs.pkl --documents ensemble/neural_router/deployment/test_documents.jsonl
python -m ensemble.neural_router.verify_submission
```

`deployment_inputs` создаёт каталог и исходный пул. Необязательный `deployment/cev_cache.jsonl` позволяет переиспользовать имеющиеся CEV logits; без него весь старый пул оценивается заново. Если cache покрывает всё, не запускайте `cev_fill` на пустом списке: создайте пустой `cev_filled.jsonl`. Исторический cache использовал те же замороженные веса.

`build_test_features` сверяет schema с `config.yaml: output_dir`. По умолчанию это `models/router`; в нём `predict_final` ищет пять folds. Оба CLI принимают `--config` для внешнего расположения моделей; другие пути deployment остаются относительными к корню проекта. `verify_submission` сверяет порядок/уникальность IDs, пул, пять конечных scores и решение с приоритетом NONE при равенстве.

Выход: `ensemble/neural_router/deployment/final/submission_neural_router.csv` (`chat_id,target_price`), приватные candidate scores и summary. Пул не использует test target. Отправка на соревнование не автоматизирована.

Для нового обучения измените output_dir на новый каталог; models/router содержит финальные замороженные folds. При изменении output_dir также поправьте путь documents.jsonl в make_folds.
