"""Teacher-forced exact candidate likelihoods; no generation, weight updates or gold injection."""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
from pathlib import Path
import time

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"candidates/sft"))

from common import MODEL_ID, ROOT, encode_example, load_tokenizer, messages_for, read_csv
from prediction_store import adapter_fingerprint, atomic_json, fingerprint, hash_file

FIELDS = ('sum_logprob', 'mean_logprob', 'min_logprob', 'eos_logprob', 'sequence_logprob')


def load_candidates(path, rows):
    by_id = {}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            key = str(record['chat_id'])
            candidates = record['candidates']
            if key in by_id or not isinstance(candidates, list) or not candidates:
                raise ValueError(f'Duplicate ID or invalid candidate list: {key}')
            if any(not isinstance(c, str) or not c for c in candidates):
                raise ValueError(f'Empty/non-string candidate: {key}')
            if len(set(candidates)) != len(candidates) or candidates.count('NONE') != 1:
                raise ValueError(f'Candidates must be unique and contain exactly one NONE: {key}')
            by_id[key] = candidates
    ids = [str(r['chat_id']) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Validation chat_id is not unique; candidate alignment is ambiguous')
    if set(ids) != set(by_id):
        raise ValueError('Candidate IDs must match validation IDs exactly')
    return [by_id[key] for key in ids]


def prepare_dialog(row, candidates, tokenizer):
    messages = messages_for(row, labeled=False)
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    answers, modes = [], []
    for candidate in candidates:
        # Reuse the exact training formatter and native prefix/EOS/roundtrip checks.
        full_messages = messages + [dict(role='assistant', content=candidate)]
        try:
            feature = encode_example(full_messages, tokenizer)
            mode = 'native_chat_prefix'
        except ValueError as error:
            if 'non-prefix assistant token boundary' not in str(error):raise
            # A generated continuation cannot retokenize the already supplied prompt.
            # For leading newlines, full-string BPE can merge across the role boundary.
            # Preserve native prompt IDs AND the exact answer bytes; never trim/rewrite.
            prefix_text = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(full_messages,tokenize=False,add_generation_prompt=False)
            if full_text != prefix_text + candidate + tokenizer.eos_token + '\n':
                raise ValueError('Native template rewrote candidate text') from error
            continuation = tokenizer.encode(candidate,add_special_tokens=False)
            if tokenizer.eos_token_id in continuation or tokenizer.decode(continuation,skip_special_tokens=False,
                    clean_up_tokenization_spaces=False) != candidate:
                raise ValueError('Continuation boundary cannot preserve exact candidate') from error
            feature=dict(input_ids=prompt+continuation+[tokenizer.eos_token_id],
                         labels=[-100]*len(prompt)+continuation+[tokenizer.eos_token_id])
            mode='fixed_prompt_continuation'
        n = len(prompt)
        if feature['input_ids'][:n] != prompt or feature['labels'][:n] != [-100] * n:
            raise ValueError('Assistant prompt boundary mismatch')
        answer = feature['input_ids'][n:-1]
        if not answer or feature['input_ids'][-1] != tokenizer.eos_token_id:
            raise ValueError('Missing answer tokens or native assistant EOS')
        answers.append(answer)
        modes.append(mode)
    return dict(prompt=prompt, answers=answers, texts=candidates,tokenization=modes)


def summarize(answer_logprobs, eos_logprob):
    if not answer_logprobs or not all(math.isfinite(x) for x in [*answer_logprobs, eos_logprob]):
        raise FloatingPointError('Empty answer or nonfinite token logprob')
    total = math.fsum(answer_logprobs)
    return dict(sum_logprob=total, mean_logprob=total / len(answer_logprobs),
                min_logprob=min(answer_logprobs), eos_logprob=eos_logprob,
                sequence_logprob=total + eos_logprob, num_tokens=len(answer_logprobs))


def enrich(texts, scores):
    result = [dict(candidate_index=i, text=text, **score) for i, (text, score) in enumerate(zip(texts, scores))]
    none = next(s['sequence_logprob'] for s in result if s['text'] == 'NONE')
    for field in ('sequence_logprob', 'mean_logprob'):
        values = [s[field] for s in result]
        m = max(values)
        mass = [math.exp(v-m) for v in values]
        z = math.fsum(mass)
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        for rank, i in enumerate(order, 1):
            result[i]['softmax_' + field] = mass[i] / z
            result[i]['rank_' + field] = rank
    for i, s in enumerate(result):
        s['sequence_logprob_minus_none'] = s['sequence_logprob'] - none
        s['sequence_margin_to_best_other'] = s['sequence_logprob'] - max(
            other['sequence_logprob'] for j, other in enumerate(result) if i != j)
    return result


def cache_keyword(model):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    return 'cache' if 'cache' in inspect.signature(base.forward).parameters else 'past_key_values'


def model_device(model):
    return next(model.parameters()).device


def install_fp32_readout(model):
    """Use an exact FP32 copy for scoring logits; original learned tensors remain untouched."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    head=model.get_output_embeddings()
    if not isinstance(head,nn.Linear):raise ValueError('FP32 readout requires a plain LM head, not an adapted head')
    class Readout(nn.Module):
        def __init__(self,original):
            super().__init__();self.original=original
            self.register_buffer('scoring_weight',original.weight.detach().float().clone(),persistent=False)
            self.register_buffer('scoring_bias',original.bias.detach().float().clone() if original.bias is not None else None,persistent=False)
        @property
        def weight(self):return self.original.weight
        def forward(self,hidden):
            with torch.autocast(device_type=hidden.device.type,enabled=False):
                return F.linear(hidden.float(),self.scoring_weight,self.scoring_bias)
    model.set_output_embeddings(Readout(head))


def full_batch(model, features, pad_id, eos_id):
    """Independent full-prefix forward, dynamically LEFT padded; score answer and EOS only."""
    import torch
    from torch.nn import functional as F
    device = model_device(model)
    width = max(len(p) + len(a) for p, a in features)
    keep = max(len(a) + 1 for _, a in features)
    ids = torch.full((len(features), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    labels = torch.full((len(features), keep), -100, dtype=torch.long, device=device)
    for i, (prompt, answer) in enumerate(features):
        tokens = prompt + answer  # EOS is a prediction target, not a conditioning input.
        ids[i, -len(tokens):] = torch.tensor(tokens, device=device)
        mask[i, -len(tokens):] = 1
        labels[i, -len(answer)-1:] = torch.tensor(answer + [eos_id], device=device)
    positions = (mask.cumsum(-1)-1).masked_fill(mask == 0, 0)
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=keep)
        logits = output.logits
        if logits.shape[1] != keep:
            raise ValueError('Model did not honor logits_to_keep; refusing a score alignment guess')
        logps = -F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                ignore_index=-100, reduction='none').reshape(labels.shape)
        values = logps.cpu().tolist()
    return [summarize(values[i][-len(answer)-1:-1], values[i][-1]) for i, (_, answer) in enumerate(features)]


def cached_dialog(model, prepared, pad_id, eos_id, batch_size, max_batch_tokens, prefix_chunk_size=0):
    """Prefill once, clone immutable prefix KV for each candidate batch. No generate()."""
    import torch
    from torch.nn import functional as F
    device = model_device(model)
    prompt, answers = prepared['prompt'], prepared['answers']
    key = cache_keyword(model)
    with torch.inference_mode():
        cache = None
        chunk_size = prefix_chunk_size or len(prompt)
        for offset in range(0,len(prompt),chunk_size):
            stop=min(len(prompt),offset+chunk_size)
            ids=torch.tensor([prompt[offset:stop]],device=device)
            kwargs={key:cache} if cache is not None else {}
            pref = model(input_ids=ids, attention_mask=torch.ones((1,stop),dtype=torch.long,device=device),
                         position_ids=torch.arange(offset,stop,device=device)[None],
                         use_cache=True, logits_to_keep=1, **kwargs)
            cache = getattr(pref,key,None)
            if cache is None:raise ValueError(f'Model returned no {key}; use --mode full')
        first_logps = pref.logits[0, -1].float().log_softmax(-1)
        del pref
        results = []
        start = 0
        cap = batch_size
        while start < len(answers):
            n = min(cap, len(answers)-start)
            while n > 1 and max_batch_tokens and n*(len(prompt)+max(map(len, answers[start:start+n]))) > max_batch_tokens:
                n -= 1
            subset = answers[start:start+n]
            width = max(map(len, subset))
            branch = None
            try:
                # The prefix itself is never mutated. Branching also prevents candidates
                # sharing/mutating each other's cache or attending to another answer.
                branch = copy.deepcopy(cache)
                if n>1:branch.batch_repeat_interleave(n)
                suffix = torch.full((n, width), pad_id, dtype=torch.long, device=device)
                attention = torch.zeros((n, len(prompt)+width), dtype=torch.long, device=device)
                attention[:, :len(prompt)] = 1
                labels = torch.full_like(suffix, -100)
                for i, answer in enumerate(subset):
                    suffix[i, :len(answer)] = torch.tensor(answer, device=device)
                    attention[i, len(prompt):len(prompt)+len(answer)] = 1
                    labels[i, :len(answer)] = torch.tensor(answer[1:]+[eos_id], device=device)
                positions = torch.arange(len(prompt), len(prompt)+width, device=device)[None].expand(n, -1)
                out = model(input_ids=suffix, attention_mask=attention, position_ids=positions,
                            use_cache=True, logits_to_keep=width, **{key: branch})
                logits = out.logits
                tail = -F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                        ignore_index=-100, reduction='none').reshape(n, width)
                first = first_logps[torch.tensor([a[0] for a in subset], device=device)]
                compact = torch.cat([first[:, None], tail], 1).cpu().tolist()
                for answer, values in zip(subset, compact):
                    results.append(summarize([values[0]] + values[1:len(answer)], values[len(answer)]))
                start += n
                del out, logits, tail, first, compact, branch
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower() or n == 1:
                    raise
                branch = None
                gc.collect()
                if device.type == 'cuda': torch.cuda.empty_cache()
                elif device.type == 'mps': torch.mps.empty_cache()
                cap = max(1, n//2)
    return results


def adaptive_full(model, features, pad_id, eos_id, batch_size, max_batch_tokens):
    import torch
    result=[]; start=0; cap=batch_size
    while start<len(features):
        n=min(cap,len(features)-start)
        while n>1 and max_batch_tokens and n*max(len(p)+len(a) for p,a in features[start:start+n])>max_batch_tokens:n-=1
        try:
            result.extend(full_batch(model,features[start:start+n],pad_id,eos_id));start+=n
        except RuntimeError as error:
            if 'out of memory' not in str(error).lower() or n==1:raise
            cap=max(1,n//2);gc.collect()
            if model_device(model).type=='cuda':torch.cuda.empty_cache()
            elif model_device(model).type=='mps':torch.mps.empty_cache()
    return result


def verify_scoring(model, prepared, pad_id, eos_id, batch_size, max_batch_tokens, atol, prefix_chunk_size=0):
    """Compare cached candidate batch and variable-prompt full batch to independent forwards."""
    records, failures = [], []
    for row_index, dialog in prepared:
        print(f"Verify row {row_index}: {len(dialog['prompt'])} prompt tokens, {len(dialog['answers'])} candidates",flush=True)
        singles = [full_batch(model, [(dialog['prompt'], a)], pad_id, eos_id)[0] for a in dialog['answers']]
        batched = adaptive_full(model, [(dialog['prompt'], a) for a in dialog['answers']], pad_id, eos_id,batch_size,max_batch_tokens)
        cached = cached_dialog(model, dialog, pad_id, eos_id, batch_size, max_batch_tokens,prefix_chunk_size)
        errors = {}
        for name, actual in [('full_batch', batched), ('cached_batch', cached)]:
            maximum = 0.
            for reference, score in zip(singles, actual):
                if score['num_tokens'] != reference['num_tokens']: raise AssertionError('Token count mismatch')
                for field in FIELDS:
                    difference = abs(score[field]-reference[field])
                    maximum = max(maximum, difference)
                    scale = reference['num_tokens'] + int(field == 'sequence_logprob') if field in ('sum_logprob','sequence_logprob') else 1
                    if difference > atol*scale:
                        failures.append(dict(row_index=row_index,mode=name,field=field,absolute_difference=difference,tolerance=atol*scale))
            errors[name] = maximum
        records.append(dict(row_index=row_index, max_absolute_differences=errors))
    # Explicitly test padding across DIFFERENT prompt lengths, not just candidates of one dialogue.
    features = [(d['prompt'], d['answers'][0]) for _, d in prepared]
    if features:
        batch = adaptive_full(model, features, pad_id, eos_id,batch_size,max_batch_tokens)
        for feature, actual in zip(features, batch):
            reference = full_batch(model, [feature], pad_id, eos_id)[0]
            for field in FIELDS:
                scale = reference['num_tokens']+1 if field in ('sum_logprob','sequence_logprob') else 1
                if abs(actual[field]-reference[field]) > atol*scale:
                    failures.append(dict(mode='mixed_prompt_batch',field=field,absolute_difference=abs(actual[field]-reference[field]),tolerance=atol*scale))
    return dict(passed=not failures, failures=failures,dialogs=len(records), per_token_atol=atol, comparisons=records,
                modes=['single full forward','batched full forward','batched cached forward','mixed-length prompt batch'])


class ScoreJournal:
    def __init__(self, path, manifest, rows, candidates, resume):
        self.path = Path(path); self.path.mkdir(parents=True, exist_ok=True)
        self.file = self.path / 'scores.partial.jsonl'
        self.rows, self.candidates, self.records = rows, candidates, {}
        meta = self.path / 'manifest.json'
        if meta.exists():
            if not resume: raise ValueError('Existing run: use --resume')
            if json.loads(meta.read_text()) != manifest: raise ValueError('Resume fingerprint mismatch')
        else:
            if resume or self.file.exists(): raise ValueError('No valid manifest for requested resume')
            atomic_json(meta, manifest)
        if self.file.exists():
            with self.file.open('rb+') as f:
                while True:
                    start = f.tell(); line = f.readline()
                    if not line: break
                    try: record = json.loads(line)
                    except (json.JSONDecodeError,UnicodeDecodeError):
                        if not line.endswith(b'\n') and not f.read(1):
                            f.seek(start); f.truncate(); break
                        raise ValueError('Invalid journal line') from None
                    self.validate(record)
                    i = record['row_index']
                    if i in self.records: raise ValueError('Duplicate journal row')
                    self.records[i] = record
                    if not line.endswith(b'\n'):
                        f.seek(0, 2); f.write(b'\n'); f.flush(); os.fsync(f.fileno())

    def validate(self, record):
        i = record['row_index']
        if type(i) is not int or not 0 <= i < len(self.rows): raise ValueError('Invalid saved row')
        row = self.rows[i]
        if (record['chat_id'], record['vertical']) != (row['chat_id'], row['vertical']): raise ValueError('Saved row alignment mismatch')
        if [c['text'] for c in record['candidates']] != self.candidates[i]: raise ValueError('Saved candidate strings differ')
        for c in record['candidates']:
            if not all(math.isfinite(c[k]) for k in FIELDS): raise ValueError('Invalid saved likelihood')

    def append(self, record):
        self.validate(record)
        with self.file.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        self.records[record['row_index']] = record

    def export(self, name):
        path = self.path / name; tmp = path.with_suffix(path.suffix+'.tmp')
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open('w', encoding='utf-8') as f:
            for i in sorted(self.records): f.write(json.dumps(self.records[i], ensure_ascii=False, allow_nan=False)+'\n')
            f.flush(); os.fsync(f.fileno())
        tmp.replace(path)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT.parents[1]/'data/val.csv')
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, default=ROOT.parents[1]/'models/sft_final')
    parser.add_argument('--model', default=MODEL_ID)
    parser.add_argument('--cache-dir', type=Path, default=ROOT/'web/cache')
    parser.add_argument('--output-dir', type=Path, default=Path('persistent_volume/qwen_teacher_forced'))
    parser.add_argument('--mode', choices=['cache','full'], default='cache')
    parser.add_argument('--batch-size', type=int, default=4, help='Candidate microbatch size')
    parser.add_argument('--max-batch-tokens', type=int, default=8192)
    parser.add_argument('--dtype', choices=['auto','bf16','fp32'], default='auto')
    parser.add_argument('--readout-dtype',choices=['native','fp32'],default='native')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--check-dialogs', type=int, default=3)
    parser.add_argument('--check-atol', type=float, default=None)
    parser.add_argument('--check-max-prompt',type=int,default=1024,help='Choose reference full-forward checks within this memory budget; scoring is NEVER truncated')
    parser.add_argument('--prefix-chunk-size',type=int,default=512,help='KV-cached prompt prefill block size; 0=whole prompt')
    parser.add_argument('--mps-memory-fraction',type=float,default=1.0)
    parser.add_argument('--limit', type=int, default=0, help='Smoke only; partial outputs are marked')
    args = parser.parse_args()
    if min(args.batch_size,args.save_every,args.check_dialogs) < 1: parser.error('Batch/save/check counts must be positive')
    if args.prefix_chunk_size<0 or args.max_batch_tokens<0 or args.check_max_prompt<1 or not 0<args.mps_memory_fraction<=1:
        parser.error('Invalid context/memory budget')
    import fcntl
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'.scoring.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: parser.error('Another scorer is using output-dir')
        run(args)


def run(args):
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoConfig, AutoModelForCausalLM
    device = args.device
    if device == 'auto': device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device.startswith('cuda'): torch.cuda.set_device(torch.device(device).index or 0)
    if device=='mps':torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    dtype = torch.bfloat16 if args.dtype == 'bf16' or (args.dtype == 'auto' and device != 'cpu') else torch.float32
    if device.startswith('cuda') and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(): raise ValueError('CUDA BF16 unsupported')
    rows = read_csv(args.input, labeled=True)
    candidates = load_candidates(args.candidates, rows)
    tokenizer = load_tokenizer(str(args.adapter), local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=args.local_files_only)
    if getattr(config, 'quantization_config', None): raise ValueError('Quantized base forbidden')
    prepared = [prepare_dialog(r, c, tokenizer) for r, c in zip(tqdm(rows, desc='Check native boundaries'), candidates)]
    for i, d in enumerate(prepared):
        if len(d['prompt'])+max(map(len,d['answers']))+1 > config.max_position_embeddings:
            raise ValueError(f'Context overflow at row {i}; no truncation applied')
    manifest = dict(version=3, model=args.model, revision=getattr(config,'_commit_hash',None),
                    adapter_sha256=adapter_fingerprint(args.adapter), input_sha256=hash_file(args.input),
                    candidates_sha256=hash_file(args.candidates), prompt_tokenizer=fingerprint(dict(
                        template=tokenizer.chat_template, tokenizer=tokenizer.backend_tokenizer.to_str(),
                        prompts=[d['prompt'] for d in prepared], answers=[d['answers'] for d in prepared])),
                    mode=args.mode, dtype=str(dtype), device_type=device.split(':')[0], merged=False,
                    prefix_chunk_size=args.prefix_chunk_size,
                    boundary_policy='native SFT prefix when exact; frozen native prompt + exact continuation for cross-boundary BPE merges',
                    continuation_boundary_candidates=sum(m=='fixed_prompt_continuation' for d in prepared for m in d['tokenization']),
                    continuation_boundary_dialogs=sum('fixed_prompt_continuation' in d['tokenization'] for d in prepared),
                    logits='raw unscaled float32 log-softmax; no decoding processors')
    if args.readout_dtype!='native':manifest.update(version=4,readout_dtype=args.readout_dtype)
    journal = ScoreJournal(args.output_dir, manifest, rows, candidates, args.resume)
    stop = min(len(rows), args.limit) if args.limit else len(rows)
    if len(journal.records) >= stop:
        path=journal.export('qwen_teacher_forced_val_scores.jsonl' if stop==len(rows) else 'scores_smoke.jsonl')
        print(f'Already scored: {len(journal.records)}; {path}'); return
    base = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=args.local_files_only,
                                               dtype=dtype, device_map={'':device}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False,
                                     local_files_only=True, autocast_adapter_dtype=False)
    model.requires_grad_(False); model.eval()
    if args.readout_dtype=='fp32':install_fp32_readout(model)
    if any(p.requires_grad for p in model.parameters()): raise AssertionError('Trainable parameters detected')
    # Fixed spread of prompt lengths; no model-quality/threshold optimization on val.
    ordered=sorted((i for i in range(len(rows)) if len(prepared[i]['prompt'])<=args.check_max_prompt),key=lambda i:len(prepared[i]['prompt']))
    if not ordered:raise ValueError('No reference examples within check-max-prompt budget')
    indices=sorted(set(ordered[round(j*(len(ordered)-1)/max(1,args.check_dialogs-1))] for j in range(args.check_dialogs)))
    boundary_examples=[i for i,d in enumerate(prepared) if 'fixed_prompt_continuation' in d['tokenization'] and len(d['prompt'])<=args.check_max_prompt]
    if boundary_examples:indices=sorted(set(indices+[boundary_examples[0]]))
    # BF16 logits at magnitude 16--32 have ULP 0.125--0.25; MPS batched GEMMs
    # can land on adjacent representable values. This is a numerical check,
    # not a score transformation or a threshold selected for validation quality.
    atol=args.check_atol if args.check_atol is not None else (.25 if dtype==torch.bfloat16 else 1e-4)
    check=verify_scoring(model,[(i,prepared[i]) for i in indices],tokenizer.pad_token_id,tokenizer.eos_token_id,
                         args.batch_size,args.max_batch_tokens,atol,args.prefix_chunk_size)
    check.update(reference_prompt_limit=args.check_max_prompt,actual_max_prompt_tokens=max(len(d['prompt']) for d in prepared),
                 scoring_truncation=False,prefix_chunk_size=args.prefix_chunk_size)
    production_mode,production_batch=args.mode,args.batch_size
    if not check['passed']:
        failed={f['mode'] for f in check['failures']}
        if args.mode=='cache' and 'cached_batch' not in failed:
            check['selected_mode_verified']=True
        elif 'full_batch' not in failed and 'mixed_prompt_batch' not in failed:
            production_mode='full';check['selected_mode_verified']=True
        else:
            # Use the independent reference path itself. Never waive a failed comparison.
            production_mode,production_batch='full',1
            check['selected_mode_verified']=True
            check['fallback_reason']='Batch/cache disagreed with full-single reference: production uses full-single forwards'
    else:check['selected_mode_verified']=True
    check.update(production_mode=production_mode,production_batch_size=production_batch,readout_dtype=args.readout_dtype)
    print('Verification selected:',production_mode,'candidate batch',production_batch,flush=True)
    atomic_json(args.output_dir/'verification.json',check)
    pending=[i for i in range(stop) if i not in journal.records]
    pending.sort(key=lambda i:len(prepared[i]['prompt']))
    started=time.perf_counter();done=0;cap=production_batch
    for i in tqdm(pending,desc='Teacher-forced scoring',unit='dialog'):
        d=prepared[i]
        if production_mode=='cache':
            scores=cached_dialog(model,d,tokenizer.pad_token_id,tokenizer.eos_token_id,cap,args.max_batch_tokens,args.prefix_chunk_size)
        else:
            scores=[];offset=0
            while offset<len(d['answers']):
                n=min(cap,len(d['answers'])-offset)
                while n>1 and args.max_batch_tokens and n*(len(d['prompt'])+max(map(len,d['answers'][offset:offset+n])))>args.max_batch_tokens:n-=1
                try:
                    scores.extend(full_batch(model,[(d['prompt'],a) for a in d['answers'][offset:offset+n]],tokenizer.pad_token_id,tokenizer.eos_token_id));offset+=n
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower() or n==1:raise
                    cap=max(1,n//2);gc.collect()
                    if device.startswith('cuda'):torch.cuda.empty_cache()
                    elif device=='mps':torch.mps.empty_cache()
        enriched=enrich(d['texts'],scores)
        for candidate,mode in zip(enriched,d['tokenization']):candidate['tokenization']=mode
        journal.append(dict(row_index=i,chat_id=rows[i]['chat_id'],vertical=rows[i]['vertical'],
                            prompt_tokens=len(d['prompt']),candidates=enriched))
        done+=1
        if len(journal.records)%args.save_every==0:
            journal.export(f'snapshots/scores_{len(journal.records):06d}.jsonl')
        stats=dict(completed=len(journal.records),total=len(rows),session_dialogs_per_second=done/(time.perf_counter()-started),
                   mode=production_mode,partial=len(journal.records)!=len(rows))
        if device.startswith('cuda'):stats.update(vram_allocated_gib=torch.cuda.memory_allocated()/2**30,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        elif device=='mps':stats.update(mps_allocated_gib=torch.mps.current_allocated_memory()/2**30)
        atomic_json(args.output_dir/'progress.json',stats)
    output=journal.export('qwen_teacher_forced_val_scores.jsonl' if stop==len(rows) else 'scores_smoke.jsonl')
    print(f'Saved {len(journal.records)} dialogs: {output}')


if __name__=='__main__':main()
