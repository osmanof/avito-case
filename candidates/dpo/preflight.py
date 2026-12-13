"""Future-training gate: one reversible optimizer probe, never called during mining."""
import math
import hashlib
import torch
from dpo_loss import activate,dpo_loss,sequence_logps


def verify_initial_dpo(model,batch,beta=.1,atol=1e-4):
    policy={n:p for n,p in model.named_parameters() if '.policy.' in n}
    reference={n:p for n,p in model.named_parameters() if '.reference.' in n}
    if not policy or not reference:raise ValueError('Both SFT Final adapters must be loaded')
    snapshot={n:p.detach().cpu().clone() for n,p in policy.items()}
    def frozen_hash():
        h=hashlib.sha256()
        for n,p in model.named_parameters():
            if n not in policy:
                h.update(n.encode());h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()
    frozen=frozen_hash()
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
    result={}
    try:
        activate(model,'reference',False)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):ref=sequence_logps(model,batch)
        activate(model,'policy',True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pi=sequence_logps(model,batch);loss=dpo_loss(pi,ref,beta)
        difference=float((pi.detach()-ref).abs().max())
        if difference>atol:raise AssertionError(f'Initial policy/reference logprob difference {difference} > {atol}')
        if abs(loss.item()-math.log(2))>atol:raise AssertionError('Initial DPO loss is not ln(2)')
        model.zero_grad(set_to_none=True);loss.backward()
        gradients=[n for n,p in model.named_parameters() if p.grad is not None]
        if not gradients or any(n not in policy for n in gradients):raise AssertionError('Gradient outside policy LoRA')
        if not all(torch.isfinite(policy[n].grad).all() for n in gradients):raise AssertionError('Nonfinite gradient')
        if not any(torch.count_nonzero(policy[n].grad).item() for n in gradients):raise AssertionError('Policy gradients are all zero')
        probe=torch.optim.SGD(list(policy.values()),lr=5e-6)
        probe.step()
        changed=any(not torch.equal(p.detach().cpu(),snapshot[n]) for n,p in policy.items())
        if not changed:raise AssertionError('Probe optimizer step did not update policy')
        if frozen_hash()!=frozen:
            raise AssertionError('Reference or frozen backbone changed after optimizer step')
        result=dict(passed=True,max_initial_logprob_difference=difference,initial_loss=loss.item(),expected_loss=math.log(2),
                    gradient_parameters=len(gradients),gradients_only_policy_lora=True,reference_and_backbone_unchanged=True,
                    probe_policy_changed=True,probe_update_restored=True)
    finally:
        with torch.no_grad():
            for n,p in policy.items():p.copy_(snapshot[n].to(p.device))
        model.zero_grad(set_to_none=True);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
        activate(model,'policy',True)
    return result
