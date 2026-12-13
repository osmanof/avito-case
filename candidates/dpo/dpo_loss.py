"""Exact sequence-level sigmoid DPO, including assistant EOS and excluding prompt/padding."""
import torch
from torch.nn import functional as F


def dpo_loss(policy,reference,beta=.1):
    if policy.shape!=reference.shape or policy.ndim!=2 or policy.shape[1]!=2:raise ValueError('Expected [pairs, chosen/rejected] logprobs')
    advantages=(policy[:,0]-policy[:,1])-(reference[:,0]-reference[:,1]).detach()
    return -F.logsigmoid(beta*advantages).mean()


def activate(model,adapter,train_policy):
    model.set_adapter(adapter)
    for name,p in model.named_parameters():p.requires_grad_(bool(train_policy and '.policy.' in name))
    model.train(train_policy)
    if any(p.requires_grad for name,p in model.named_parameters() if '.reference.' in name):raise AssertionError('Reference is not frozen')


def pair_batch(pairs,pad_id,device):
    features=[(p['prompt_input_ids'],p[key]) for p in pairs for key in ('chosen_input_ids','rejected_input_ids')]
    width=max(len(prompt)+len(answer)-1 for prompt,answer in features)
    keep=max(len(answer) for _,answer in features)
    ids=torch.full((len(features),width),pad_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids);labels=torch.full((len(features),keep),-100,dtype=torch.long,device=device)
    for i,(prompt,answer) in enumerate(features):
        tokens=prompt+answer[:-1]
        ids[i,-len(tokens):]=torch.tensor(tokens,device=device);mask[i,-len(tokens):]=1
        labels[i,-len(answer):]=torch.tensor(answer,device=device)
    return dict(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).masked_fill(mask==0,0),labels=labels,keep=keep)


def sequence_logps(model,batch):
    output=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],position_ids=batch['position_ids'],
                 logits_to_keep=batch['keep'],use_cache=False)
    logits=output.logits.float();labels=batch['labels']
    logps=-F.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='none').reshape(labels.shape)
    return logps.sum(-1).reshape(-1,2)
