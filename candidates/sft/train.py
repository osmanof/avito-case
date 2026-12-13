"""Unsloth BF16 LoRA for one RTX 4090; explicit QLoRA alternative."""
import argparse
import inspect
import os
from pathlib import Path

from common import (MODEL_ID, ROOT, AssistantCollator, encode_dataset, load_tokenizer,
                    read_jsonl, write_json)


def model_load_flags(mode: str) -> dict:
    if mode not in ('lora', 'qlora'):
        raise ValueError('Unknown training mode')
    return {'load_in_4bit': mode == 'qlora', 'load_in_8bit': False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=MODEL_ID)
    p.add_argument('--tokenizer', help='Defaults to model; use saved native tokenizer directory if offline')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'prepared')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'runs/qwen3-4b-lora')
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.05)
    p.add_argument('--target-modules', default='all-linear', help='all-linear or comma-separated module names')
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--mode', choices=('lora', 'qlora'), default='lora')
    p.add_argument('--batch-size', default='auto', help='auto or a positive microbatch size')
    p.add_argument('--effective-batch-size', type=int, default=16)
    p.add_argument('--max-microbatch', type=int, default=8)
    p.add_argument('--memory-reserve-gb', type=float, default=2.0)
    p.add_argument('--probe-steps', type=int, default=3)
    p.add_argument('--probe-only', action='store_true', help='GPU memory test only, no parameter updates or training')
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--gradient-accumulation-steps', type=int, help='Manual override; requires fixed --batch-size')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dtype', choices=('bf16',), default='bf16')
    p.add_argument('--optim', choices=('adamw_torch_fused', 'adamw_torch'), default='adamw_torch_fused')
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--lr-scheduler-type', default='cosine')
    p.add_argument('--save-steps', type=int, default=200)
    p.add_argument('--eval-steps', type=int, default=200)
    p.add_argument('--eval-strategy', choices=('no', 'steps', 'epoch'), default='steps')
    p.add_argument('--eval-on-start', action='store_true')
    p.add_argument('--logging-steps', type=int, default=1)
    p.add_argument('--save-total-limit', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--overflow', choices=('skip', 'error'), default='skip')
    p.add_argument('--resume-from-checkpoint', help='Path to a checkpoint directory')
    p.add_argument('--local-files-only', action='store_true')
    args = p.parse_args()
    if min(args.rank, args.alpha, args.eval_batch_size, args.effective_batch_size, args.max_microbatch,
           args.probe_steps, args.save_steps, args.eval_steps, args.logging_steps) < 1:
        p.error('Rank, alpha, batch sizes and step counts must be positive')
    if not 0 <= args.dropout < 1 or not 0 <= args.warmup_ratio < 1 or args.learning_rate <= 0 or args.epochs <= 0:
        p.error('Invalid dropout, learning rate or epochs')

    if args.memory_reserve_gb < 0:
        p.error('--memory-reserve-gb must be nonnegative')
    if args.batch_size != 'auto':
        try:
            args.batch_size = int(args.batch_size)
        except ValueError:
            p.error('--batch-size must be auto or a positive integer')
        if args.batch_size < 1:
            p.error('--batch-size must be positive')
    if args.gradient_accumulation_steps is not None and (args.batch_size == 'auto' or args.gradient_accumulation_steps < 1):
        p.error('Explicit gradient accumulation requires fixed positive --batch-size')
    if args.resume_from_checkpoint and (args.batch_size == 'auto' or args.probe_only):
        p.error('Resume requires the saved fixed --batch-size and --gradient-accumulation-steps; no probing')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        p.error('This memory autotuner is for one GPU; use one process')

    # Disable Unsloth's automatic rotated INT8 base path even when HF quantization flags are false.
    os.environ['UNSLOTH_LORA_BASE_INT8'] = '0'
    os.environ['UNSLOTH_LORA_BASE_INT8_FROM_4BIT'] = '0'
    # Unsloth must patch dependencies BEFORE importing Transformers, PEFT or TRL.
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from batching import batch_candidates, probe_cuda_batch, select_microbatch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This RTX 4090 configuration requires a CUDA GPU with BF16 support')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.tokenizer or args.model, local_files_only=args.local_files_only)
    tokenizer.padding_side = 'right'
    datasets = {}
    audits = {}
    for split in (('train', 'val') if args.eval_strategy != 'no' else ('train',)):
        records = read_jsonl(args.data_dir / f'{split}.jsonl')
        features, audits[split] = encode_dataset(records, tokenizer, args.max_length, overflow=args.overflow)
        if not features:
            raise ValueError(f'No {split} examples fit max_length={args.max_length}')
        datasets[split] = Dataset.from_list(features)
    write_json(args.output_dir / 'mask_audit.json', audits)
    model, _ = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_length, dtype=torch.bfloat16,
        **model_load_flags(args.mode),
        full_finetuning=False, fast_inference=False, use_exact_model_name=True,
        fix_tokenizer=False, device_map={'': torch.cuda.current_device()},
        local_files_only=args.local_files_only,
    )
    if args.mode == 'lora' and (getattr(model, 'is_loaded_in_4bit', False)
                                or getattr(model, 'is_loaded_in_8bit', False)
                                or getattr(model.config, 'quantization_config', None)
                                or getattr(model, '_unsloth_fp8_lora_recipe', None)):
        raise RuntimeError('LoRA mode forbids a quantized base model')
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError('max_length exceeds model context window')
    if args.mode == 'qlora' and not getattr(model, 'is_loaded_in_4bit', False):
        raise RuntimeError('QLoRA mode requires a loaded 4-bit base model')
    model.config.use_cache = False
    target_modules = args.target_modules if args.target_modules == 'all-linear' else args.target_modules.split(',')
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=target_modules, bias='none',
        use_gradient_checkpointing='unsloth' if args.gradient_checkpointing else False,
        random_state=args.seed,
    )
    from collections import Counter
    write_json(args.output_dir / 'precision_audit.json', {
        'mode': args.mode, **model_load_flags(args.mode),
        'internal_lowbit_recipe': getattr(model, '_unsloth_fp8_lora_recipe', None),
        'frozen_parameter_dtypes': dict(Counter(str(p.dtype) for p in model.parameters() if not p.requires_grad)),
        'trainable_parameter_dtypes': dict(Counter(str(p.dtype) for p in model.parameters() if p.requires_grad)),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
    })
    collator = AssistantCollator(tokenizer.pad_token_id)
    memory_report = {'mode': args.mode, 'gpu': torch.cuda.get_device_name(), 'attempts': []}
    if args.batch_size == 'auto' or args.probe_only:
        # Duplicate the longest actual example: worst-case dynamic padding, not mean length.
        longest = max((f for dataset in datasets.values() for f in dataset), key=lambda f: len(f['input_ids']))
        candidates = (batch_candidates(args.effective_batch_size, args.max_microbatch)
                      if args.batch_size == 'auto' else [args.batch_size])
        def probe(size):
            result = probe_cuda_batch(model, collator, longest, size,
                                      reserve_gb=args.memory_reserve_gb, steps=args.probe_steps,
                                      fused_optimizer=args.optim == 'adamw_torch_fused')
            memory_report['attempts'].append(dict(result, batch_size=size))
            write_json(args.output_dir / 'memory_probe.json', memory_report)
            return result
        microbatch, _ = select_microbatch(candidates, probe)
    else:
        microbatch = args.batch_size
    accumulation = args.gradient_accumulation_steps
    if accumulation is None:
        if args.effective_batch_size % microbatch:
            raise ValueError('effective-batch-size must be divisible by microbatch; or set gradient accumulation explicitly')
        accumulation = args.effective_batch_size // microbatch
    resolved = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    resolved.update(resolved_batch_size=microbatch, resolved_gradient_accumulation_steps=accumulation,
                    resolved_effective_batch_size=microbatch * accumulation,
                    **model_load_flags(args.mode))
    from importlib.metadata import version
    resolved['versions'] = {name: version(name) for name in ('torch', 'transformers', 'trl', 'peft', 'unsloth')}
    write_json(args.output_dir / 'run_config.json', resolved)
    print(f'Mode={args.mode}, BF16, microbatch={microbatch}, accumulation={accumulation}, effective={microbatch * accumulation}')
    if args.probe_only:
        print('Memory probe finished. No training started; parameters unchanged.')
        return
    # Transformers moved warmup ratio to fractional warmup_steps in newer releases.
    warmup = ({'warmup_ratio': args.warmup_ratio} if 'warmup_ratio' in inspect.signature(SFTConfig).parameters
              else {'warmup_steps': args.warmup_ratio})
    config = SFTConfig(
        output_dir=str(args.output_dir), learning_rate=args.learning_rate, num_train_epochs=args.epochs,
        per_device_train_batch_size=microbatch, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=accumulation,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={'use_reentrant': False} if args.gradient_checkpointing else None,
        bf16=True, fp16=False, tf32=True, optim=args.optim, prediction_loss_only=True,
        seed=args.seed, data_seed=args.seed, **warmup,
        weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler_type,
        eval_strategy=args.eval_strategy, eval_steps=args.eval_steps, eval_on_start=args.eval_on_start,
        save_strategy='steps', save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps, report_to='none',
        # All labels are supplied by our collator. TRL must not re-template or truncate.
        dataset_kwargs={'skip_prepare_dataset': True}, max_length=None,
        packing=False, padding_free=False, completion_only_loss=False, assistant_only_loss=False,
        remove_unused_columns=False, eos_token=tokenizer.eos_token,
    )
    from tracking import tracking_callback, snapshot_checkpoint
    if args.resume_from_checkpoint:
        snapshot_checkpoint(Path(args.resume_from_checkpoint), args.output_dir / 'adapter_snapshots')
    trainer = SFTTrainer(model=model, args=config, train_dataset=datasets['train'],
                         eval_dataset=datasets.get('val'), processing_class=tokenizer,
                         data_collator=collator, callbacks=[tracking_callback(args.output_dir)])
    trainer.model.print_trainable_parameters()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.log_metrics('train', result.metrics)
    trainer.save_metrics('train', result.metrics)
    trainer.save_state()
    trainer.save_model(str(args.output_dir / 'final'))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir / 'final')


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            print('OOM: free GPU memory / reduce microbatch. QLoRA is opt-in: --mode qlora with a new output-dir.')
        raise
