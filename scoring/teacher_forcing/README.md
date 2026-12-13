# Teacher-forced candidate scoring

`teacher_forced.py` перенесён из SFT: raw token log-probabilities, EOS, sequence и length-normalized likelihood, KV cache и проверка full-forward. Он использует прежние SFT prompt/tokenizer helpers. Выход — `qwen_teacher_forced_val_scores.jsonl`, один record на диалог со списком кандидатов.

```bash
python scoring/teacher_forcing/teacher_forced.py --input data/val.csv --candidates ensemble/neural_router/deployment/teacher_candidates.jsonl --adapter models/sft_final --output-dir ensemble/neural_router/deployment/teacher_validation --device cuda --dtype bf16 --readout-dtype fp32 --mode cache --prefix-chunk-size 512
```

Для test используйте `python -m ensemble.neural_router.teacher_test` с теми же аргументами и `--input data/test.csv`. Эта сохранённая обёртка читает unlabeled CSV и корректно обрабатывает пул из одного `NONE`. Путь base-model: `--model /absolute/path/to/Qwen --local-files-only`.
