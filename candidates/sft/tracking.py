"""Preserve epoch adapters and train loss for validation on a different device."""
import json
from pathlib import Path
import shutil

from common import write_json


def snapshot_checkpoint(checkpoint: Path, snapshots: Path) -> Path:
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    step = state['global_step']
    destination = snapshots / f'step-{step:06d}'
    if (destination / 'snapshot.json').exists():
        return destination
    temporary = snapshots / f'.step-{step:06d}.tmp'
    temporary.mkdir(parents=True, exist_ok=True)
    names = {'adapter_config.json', 'adapter_model.safetensors', 'adapter_model.bin',
             'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
             'chat_template.jinja', 'vocab.json', 'merges.txt', 'tokenizer.model', 'added_tokens.json'}
    for source in checkpoint.iterdir():
        if source.is_file() and source.name in names:
            shutil.copy2(source, temporary / source.name)
    if not any((temporary / name).exists() for name in ('adapter_model.safetensors', 'adapter_model.bin')):
        raise ValueError('Checkpoint has no adapter weights')
    recent = next((entry for entry in reversed(state.get('log_history', [])) if 'loss' in entry), {})
    write_json(temporary / 'snapshot.json', {'global_step': step, 'epoch': state.get('epoch'),
                                            'train_loss': recent.get('loss'),
                                            'validation': 'run separately on another device'})
    temporary.rename(destination)
    return destination


def tracking_callback(output: Path):
    from transformers import TrainerCallback

    class TrackTraining(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            # Override the interval restored from an older checkpoint too.
            state.logging_steps = int(args.logging_steps)
            if getattr(args, 'eval_strategy', 'no') != 'no':
                state.eval_steps = int(args.eval_steps)
            history = output / 'train_history.jsonl'
            if not history.exists():
                with history.open('w', encoding='utf-8') as f:
                    for entry in state.log_history:
                        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        def on_log(self, args, state, control, logs=None, **kwargs):
            with (output / 'train_history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(logs or {}, step=state.global_step, epoch=state.epoch), default=str) + '\n')

        def on_epoch_end(self, args, state, control, **kwargs):
            # Save an exact epoch boundary in addition to periodic recovery checkpoints.
            control.should_save = True
            if (getattr(args, 'eval_strategy', 'no') != 'no'
                    and state.global_step >= getattr(state, 'max_steps', float('inf'))):
                control.should_evaluate = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if state.epoch is not None and abs(state.epoch - round(state.epoch)) < 1e-6:
                snapshot_checkpoint(output / f'checkpoint-{state.global_step}', output / 'adapter_snapshots')

    return TrackTraining()
