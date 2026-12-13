"""Bounded CUDA memory probing. No imports of model/GPU libraries at module load."""
from __future__ import annotations

from typing import Callable


def batch_candidates(effective_batch: int, max_microbatch: int) -> list[int]:
    if effective_batch < 1 or max_microbatch < 1:
        raise ValueError('Batch sizes must be positive')
    return [size for size in range(1, min(effective_batch, max_microbatch) + 1)
            if effective_batch % size == 0]


def select_microbatch(candidates: list[int], probe: Callable[[int], dict]) -> tuple[int, list[dict]]:
    """Only probe larger batches while smaller ones fit; finite search."""
    attempts = []
    selected = None
    for size in sorted(set(candidates)):
        result = dict(probe(size), batch_size=size)
        attempts.append(result)
        if not result['fits']:
            break
        selected = size
    if selected is None:
        raise RuntimeError('Microbatch 1 does not fit with the requested VRAM reserve. '
                           'Free GPU memory or explicitly try --mode qlora in a NEW output directory.')
    return selected, attempts


def probe_cuda_batch(model, collator, feature: dict, size: int, *, reserve_gb: float,
                     steps: int, fused_optimizer: bool) -> dict:
    """Probe actual fwd/bwd/AdamW memory; lr=0 and weight_decay=0 preserve weights.

    Optimizer state is allocated and retained over repeated steps. Discard it after
    probing, then Trainer creates a fresh optimizer. RNG is restored too.
    """
    import gc
    import torch
    device = torch.cuda.current_device()
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    baseline = torch.cuda.memory_allocated(device)
    allowed_peak = baseline + free - reserve_gb * 1024 ** 3
    optimizer = None
    batch = None
    output = None
    result = {}
    was_training = model.training
    try:
        with torch.random.fork_rng(devices=[device]):
            model.train()
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                         lr=0.0, weight_decay=0.0, fused=fused_optimizer)
            batch = {key: tensor.to(device) for key, tensor in collator([feature] * size).items()}
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    output = model(**batch)
                    loss = output.loss
                if not torch.isfinite(loss).item():
                    raise RuntimeError('Non-finite loss during memory probe')
                loss.backward()
                if not all(torch.isfinite(p.grad).all().item() for p in model.parameters()
                           if p.requires_grad and p.grad is not None):
                    raise RuntimeError('Non-finite gradients during memory probe; no optimizer step performed')
                optimizer.step()  # lr=0: allocate moments, do not update parameters
                del loss
                output = None
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            result = {'fits': peak <= allowed_peak, 'reason': 'ok' if peak <= allowed_peak else 'reserve',
                      'peak_allocated_gb': peak / 1024 ** 3, 'free_before_gb': free / 1024 ** 3,
                      'total_gb': total / 1024 ** 3, 'reserve_gb': reserve_gb,
                      'sequence_tokens': len(feature['input_ids']), 'probe_steps': steps}
    except torch.cuda.OutOfMemoryError:
        result = {'fits': False, 'reason': 'cuda_oom', 'reserve_gb': reserve_gb}
    finally:
        model.zero_grad(set_to_none=True)
        output = None; batch = None; optimizer = None
        model.train(was_training)
        gc.collect(); torch.cuda.empty_cache()
    return result
