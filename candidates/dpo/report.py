"""Report real audit and mining results; missing model measurements remain null/pending."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit import ROOT,dump_jsonl


def load(path):return json.loads(path.read_text()) if path.exists() else None

def jsonl(path):
    if not path.exists():return []
    with path.open(encoding='utf-8') as f:return [json.loads(s) for s in f]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,default=ROOT/'candidates/dpo/artifacts')
    a=p.parse_args();audit=load(a.run_dir/'audit/audit.json')
    if audit is None:raise ValueError('Run audit first')
    prep=load(a.run_dir/'mining/preparation.json');dataset=load(a.run_dir/'dataset/dataset_manifest.json')
    conflicts=jsonl(a.run_dir/'audit/contradictory_groups.jsonl');defects=jsonl(a.run_dir/'audit/defective_targets.jsonl')
    lines=['# DPO поверх Qwen SFT Final: аудит и подготовка','',
        '**Обучение DPO не запускалось.** Исходный train.csv не изменён. В pipeline не открываются val.csv/test.csv и не вызываются внешние LLM API.','',
        '## Аудит train','',f"Исходных строк: **{audit['total_rows']}**. Уникальных последовательностей `(side,text)`: **{audit['unique_dialogues']}**; уникальных полных SFT-входов с учётом вертикали: **{audit['unique_sft_inputs']}**.",
        f"Дубликатных групп: **{audit['duplicate_dialogue_groups']}**, строк в них: **{audit['rows_in_duplicate_groups']}**. Противоречивых групп: **{audit['contradictory_groups']}** ({audit['rows_in_contradictory_groups']} строк). Дефектных положительных эталонов: **{audit['defective_positive_rows']}**. После исключения целых противоречивых/дефектных групп и повторных одинаковых SFT-входов: **{audit['eligible_unique_prompts']}**.",'',
        'Диалог группируется по точным исходным текстам и порядку ролей, без chat_id и без нормализации. Вертикаль игнорируется при поиске противоречивых target, но входит в идентичность реального входа модели. Одинаковая сумма с другим написанием — другой target.','',
        '| Вертикаль | Всего | Положительных | NONE | После исключений |','|---|---:|---:|---:|---:|']
    for v in ('Goods','Realty','Services','Transport'):
        x=audit['targets_by_vertical'][v];lines.append(f"| {v} | {x['total']} | {x['positive']} | {x['none']} | {audit['eligible_verticals'].get(v,0)} |")
    lines+=['','### Противоречия','']
    for g in conflicts:lines.append(f"- Строки {g['rows']}, chat_id {g['chat_ids']}: {json.dumps(g['targets'],ensure_ascii=False)}; вертикали {g['verticals']}. Вся группа исключена.")
    lines+=['','### Эталоны без точного вхождения','']
    for r in defects:lines.append(f"- Строка {r['row_index']}, chat_id {r['chat_id']}, {r['vertical']}: `{json.dumps(r['target'],ensure_ascii=False)}`.")
    lines+=['','## Данные предпочтений','']
    if dataset:
        lines+=[f"Статус: **{dataset['status']}**. Уникальных preference-пар: **{dataset['unique_preference_pairs']}**.",
                f"Неправильных естественных ответов Final: **{dataset['natural_model_wrong_answers']}**; полных с EOS: **{dataset['terminated_natural_wrong_answers']}**; selected natural error pairs: **{dataset['selected_natural_errors']}**.",
                '', '### Распределение выбранных пар','',
                '```json',json.dumps({'verticals':dataset['verticals'],'negative_types':dataset['negative_types'],'excluded_reasons':dataset['excluded_reasons']},ensure_ascii=False,indent=2),'```','',
                '### Разница sequence logprob','',
                'Знак: `rejected_minus_chosen = log P(rejected + EOS) - log P(chosen + EOS)`. Чем больше значение, тем сложнее отрицательный ответ для SFT Final. Порог задаётся на train до запуска, не подбирается по validation.','',
                '```json',json.dumps({'selected_quantiles':dataset['selected_rejected_minus_chosen_quantiles'],'all_negative_quantiles':dataset['all_negative_gap_quantiles']},indent=2),'```','',
                f"Dataset SHA256: `{dataset['dataset_sha256']}`. `dpo_train.jsonl` и `review_30.jsonl` находятся в dataset/. Обучение потребует отдельного подтверждения именно этого SHA."]
        examples=jsonl(a.run_dir/'dataset/review_30.jsonl')
        lines+=['','### Пары для ручной проверки','']
        for i,r in enumerate(examples,1):
            lines += [f"#### {i}. {r['vertical']}, chat_id {r['source_chat_id']}, {r['negative_type']}",
                      f"Chosen: `{json.dumps(r['chosen'],ensure_ascii=False)}`; rejected: `{json.dumps(r['rejected'],ensure_ascii=False)}`; gap={r['rejected_minus_chosen']:.4f}; natural={r['natural_error']}.",'',
                      '```text',r['prompt'][1]['content'],'```','']
    else:
        lines += ['**Финальных preference-пар ещё нет: генерация Final и teacher-forced scoring пока не запускались.** Поэтому количество естественных ошибок, финальные квоты и распределение logprob неизвестны. Их нельзя выводить из эвристических кандидатов.','']
        if prep:lines += [f"CPU-предложения: {prep['scoring_prompts']} диалогов с правдоподобными альтернативами, {prep['candidates']} строк-кандидатов вместе с chosen. Остальные диалоги не заполняются случайными ложными ценами; после генерации естественная ошибка может добавить им отрицательный ответ.",'']
        eligible={r['prompt_id']:r for r in jsonl(a.run_dir/'audit/eligible_train.jsonl')}
        metadata=jsonl(a.run_dir/'mining/candidate_metadata.jsonl');preview=[];used=set()
        for v in ('Services','Realty','Goods','Transport'):
            types=sorted({n['negative_type'] for r in metadata if r['vertical']==v for n in r['negatives']})
            for typ in types:
                match=next(((r,n) for r in metadata if r['vertical']==v for n in r['negatives'] if n['negative_type']==typ),None)
                if match:
                    r,n=match;preview.append((r,n));used.add((r['prompt_id'],n['text']))
        for r in metadata:
            for n in r['negatives']:
                if len(preview)>=30:break
                if (r['prompt_id'],n['text']) not in used:preview.append((r,n));used.add((r['prompt_id'],n['text']))
            if len(preview)>=30:break
        draft=[]
        for r,n in preview[:30]:
            source=eligible[r['prompt_id']]
            draft.append(dict(stage='unscored_proposal_NOT_final_DPO',source_row_index=source['row_index'],source_chat_id=source['chat_id'],
                vertical=source['vertical'],payload=source['payload'],chosen=source['target'],rejected=n['text'],sources=n['sources'],negative_type=n['negative_type'],sequence_logprob_gap=None))
        dump_jsonl(a.run_dir/'proposal_preview_30.jsonl',draft)
        lines+=['`proposal_preview_30.jsonl` — только структурный просмотр 30 предложений. Они НЕ названы сложными и НЕ предназначены для обучения до scoring/отбора. После майнинга появятся 30 фактических выбранных пар в review_30.jsonl.','']
    reviewed=load(a.run_dir/'dataset/reviewed_exclusions.json')
    if reviewed:
        lines.extend(['', '## Дополнительная проверка эталонов', '', f"Исключено {len(reviewed['entries'])} подозрительных групп без изменения target; причины в dataset/reviewed_exclusions.json. Это консервативная фильтрация для DPO, а не исправленная разметка train."])
    sensitivity=load(a.run_dir/'dataset/selection_sensitivity.json')
    if sensitivity:
        from selection import markdown
        lines.extend(['',markdown(sensitivity)])
    lines += ['','## Отбор','',
      '- Chosen сохраняется точно, включая whitespace. Все target сначала проверяются на точное вхождение в сообщения (кроме NONE).',
      '- Источники rejected: реальная генерация SFT Final, альтернативы покупателя, предложения продавца, локальные ошибки границ, маркированные варианты записи той же суммы, NONE/ложные цены.',
      '- Тексты предложений из диалогов сохраняются без изменений и с позициями/ролями. Только явно помеченные synthetic spelling варианты могут отсутствовать в исходном тексте.',
      '- Все предложенные строки оцениваются исходной Final через teacher forcing, с EOS. Пары с rejected logprob более чем на 3 nats ниже chosen исключаются как лёгкие (параметр доступен в build.py).',
      '- Не более одной пары на уникальный полный prompt. Среди подходящих — приоритет реальной ошибке модели, затем максимальному rejected-minus-chosen. Повторные пары хешируются и удаляются.',
      '- Баланс целочисленным flow: Services/Realty минимум по 20%, любая вертикаль максимум 35%, один тип негативов максимум 50%. Если квоты не совместимы со сложными примерами — уменьшается размер, лёгкие пары не добавляются.',
      '- Минимум 30 разных выбранных пар для статуса ready_for_human_review. Невыполнимые ограничения блокируют дальнейшее обучение.',
      '- Промпт/response токены и EOS сохраняются в dataset. Никакого обрезания ответов; сверх контекстного бюджета исключается вся пара с причиной.',
      '', '## Будущее DPO','',
      'Policy и reference загружаются из ОДНОГО существующего SFT Final. Backbone общий и заморожен; policy LoRA продолжается, reference LoRA заморожена. Отключение адаптера как reference запрещено: это была бы pretrained Qwen. Loss = -logsigmoid(beta*((policy_chosen-policy_rejected)-(ref_chosen-ref_rejected))). Logprobs — сумма по completion + EOS, без prompt/padding.',
      '', 'Начальные параметры: beta 0.1, LR 5e-6, 1 эпоха, BF16, clipping 1.0, checkpoints каждые 0.25 epoch, после первого шага и каждые 25 optimizer steps. Microbatch 1, effective batch 16, gradient checkpointing; квантизации нет. Конфигурация: training_config.yaml. Начало обучения защищено обязательным --approved-dataset-sha256. Никакая подготовительная команда train.py не вызывает.','',
      '## Вычислительные затраты','',
      'Рекомендуемая машина RunPod: RTX 4090 24 GB, CPU от 8 vCPU, RAM от 32 GB, persistent disk 60 GB и более. Для подготовки и DPO не требуются две физические GPU или два полных backbone. Два LoRA-адаптера reference/policy используют один замороженный BF16 backbone.',
      '', 'Подготовка: CPU-аудит/предложения — десятки секунд. Генерация на ~20k чистых train-входов плюс scoring примерно 12k–20k контекстов — ориентир **0.5–2 GPU-часа** на RTX 4090, с зависимостью от числа кандидатов/длин. Это инженерная оценка, GPU-майнинг этого проекта ещё не измерялся. Имеющийся замер scoring на A100 MIG — 7.31 диалога/с при примерно 4 кандидатах; здесь средний список может быть длиннее. Добавьте загрузку модели/данных и запас на OOM/сеть. Для первого этапа разумный резерв аренды — 2 часа.',
      '', 'DPO: число отобранных пар пока неизвестно, поэтому фиксированная стоимость была бы выдумкой. На RTX 4090 предварительный ориентир: 1k пар — 5–20 минут, 10k пар — 30–90 минут за 1 эпоху, плюс сохранения; нужны замеры после утверждения. Денежная стоимость = фактические GPU-часы × тариф выбранного RunPod. Текущий тариф не зафиксирован; старые цены из других запусков не используются.',
      '', 'После запуска run_mining.py длительности стадий сохраняются в timings.jsonl и заменят предварительную оценку подготовки фактической.',
      '', '## Ограничения','',
      'SFT Final уже обучалась на train. Её уверенность здесь внутривыборочная, поэтому hard pool может оказаться маленьким; нельзя ради объёма заполнять его лёгкими случайными негативами. Конфликтные эталоны полностью исключаются, а не исправляются предположениями. Отсутствие противоречия не доказывает идеальную разметку: 30 выбранных пар должны пройти ручной просмотр. Validation/test нужны позднее для независимой оценки DPO, а не для формирования этих пар.',
      '', 'DPO пока НЕ запускалось. Никаких внешних LLM API.']
    verification=a.run_dir/'verification.json'
    if verification.exists():
        check=json.loads(verification.read_text())
        lines.extend(['', '## Выполненные CPU-проверки', '', f"Пройдено {check['cpu_unit_tests_passed']} unit-проверок; родной tokenizer/template проверен на {check['native_template_pairs_checked']} парах без загрузки весов. SHA train.csv подтверждён неизменным. GPU-inference, обучение и реальный GPU-resume ещё не проверялись."])
    (a.run_dir/'DPO_PREPARATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(a.run_dir/'DPO_PREPARATION_REPORT.md')


if __name__=='__main__':main()
