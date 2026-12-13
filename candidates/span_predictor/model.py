"""Full-finetuned encoder with replaceable span scorer and document presence pooling."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel


class TokenSpanHead(nn.Module):
    def __init__(self, hidden_size, rank, max_span_length, dropout, fuse_projections=True):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.start = nn.Linear(hidden_size, 1)
        self.end = nn.Linear(hidden_size, 1)
        self.u = nn.Linear(hidden_size, rank)
        self.v = nn.Linear(hidden_size, rank)
        self.diagonal = nn.Parameter(torch.ones(rank))
        self.length_bias = nn.Embedding(max_span_length, 1)
        self.length_context = nn.Embedding(max_span_length, rank)
        self.context = nn.Linear(hidden_size, rank)
        nn.init.zeros_(self.length_bias.weight)
        nn.init.zeros_(self.length_context.weight)
        self.rank = rank
        self.fuse_projections = fuse_projections

    def forward(self, hidden, indices):
        h = self.dropout(hidden)
        # Project tokens once, then gather only valid pairs. Chunk rank products to bound memory.
        # Same parameters/state_dict; one projection replaces four small GEMMs.
        if self.fuse_projections:
            weight = torch.cat([self.start.weight, self.end.weight, self.u.weight, self.v.weight])
            bias = torch.cat([self.start.bias, self.end.bias, self.u.bias, self.v.bias])
            a, b, u, v = F.linear(h, weight, bias).split([1, 1, self.rank, self.rank], dim=-1)
            start, end = a.squeeze(-1), b.squeeze(-1)
        else:
            start, end = self.start(h).squeeze(-1), self.end(h).squeeze(-1)
            u, v = self.u(h), self.v(h)
        context = self.context(h[:, 0])
        # g's context term depends only on window and length, not on span position.
        length_terms = (context[:, None, :] * self.length_context.weight[None, :, :]).sum(-1) / math.sqrt(self.rank)
        length_terms = length_terms + self.length_bias.weight.squeeze(-1)[None, :]
        pieces = []
        for ix in indices.split(32768):
            w, i, j = ix.unbind(1)
            distance = j - i
            biaffine = (u[w, i] * self.diagonal * v[w, j]).sum(-1) / math.sqrt(self.rank)
            g = length_terms[w, distance]
            pieces.append(start[w, i] + end[w, j] + biaffine + g)
        return torch.cat(pieces).float() if pieces else hidden.new_empty((0,), dtype=torch.float32)


class SpanPredictor(nn.Module):
    def __init__(self, cfg, encoder=None, pretrained=True, encoder_config=None):
        super().__init__()
        self.cfg = cfg
        if encoder is None:
            if pretrained:
                config = AutoConfig.from_pretrained(cfg['model'], cache_dir=cfg['cache_dir'])
                config.pad_token_id = cfg['pad_token_id']
                encoder = AutoModel.from_pretrained(cfg['model'], config=config, cache_dir=cfg['cache_dir'],
                                                    attn_implementation='sdpa')
            else:
                enc_cfg = AutoConfig.for_model(**encoder_config)
                encoder = AutoModel.from_config(enc_cfg, attn_implementation='sdpa')
        self.encoder = encoder
        if cfg['gradient_checkpointing']:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        hidden = encoder.config.hidden_size
        self.span_head = TokenSpanHead(hidden, cfg['biaffine_rank'], cfg['max_span_length'], cfg['head_dropout'],
                                      fuse_projections=cfg.get('fuse_span_projections', False))
        self.window_attention = nn.Linear(hidden, 1)
        self.presence_head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(cfg['head_dropout']), nn.Linear(hidden, 1))
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(True)

    def forward(self, batch):
        device = next(self.parameters()).device
        ids, mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
        window_doc = batch['window_doc'].to(device)
        chunks = []
        for start in range(0, len(ids), self.cfg['window_batch_size']):
            stop = start + self.cfg['window_batch_size']
            chunks.append(self.encoder(input_ids=ids[start:stop], attention_mask=mask[start:stop]).last_hidden_state)
        hidden = torch.cat(chunks)
        cls = hidden[:, 0]
        attention = self.window_attention(cls).squeeze(-1).float()
        n_docs = len(batch['docs'])
        maxima = attention.new_full((n_docs,), -torch.inf)
        maxima.scatter_reduce_(0, window_doc, attention.detach(), reduce='amax', include_self=True)
        exp = (attention - maxima[window_doc]).exp()
        denominators = attention.new_zeros(n_docs).scatter_add_(0, window_doc, exp)
        weights = (exp / denominators[window_doc]).to(cls.dtype)
        pooled = cls.new_zeros((n_docs, cls.shape[-1]))
        pooled.index_add_(0, window_doc, weights[:, None] * cls)
        presence = self.presence_head(pooled).squeeze(-1).float()
        scores = self.span_head(hidden, batch['indices'].to(device))
        if self.cfg.get('debug_checks', False) and (not torch.isfinite(scores).all() or not torch.isfinite(presence).all()):
            raise FloatingPointError('Nonfinite model logits')
        return dict(presence_logits=presence, span_logits=scores)


def segment_logsumexp(values, groups, count, mask=None):
    """Stable differentiable segmented reduction; empty segments remain finite internally."""
    selected = values if mask is None else values.masked_fill(~mask, -torch.inf)
    maxima = values.new_full((count,), -torch.inf)
    maxima.scatter_reduce_(0, groups, selected.detach(), reduce='amax', include_self=True)
    maxima = torch.where(torch.isfinite(maxima), maxima, torch.zeros_like(maxima))
    terms = (selected - maxima[groups]).exp()
    # Long windows may have >100k candidates. FP64 accumulation avoids drift from
    # serial FP32 atomic additions; logits, exponentials and gradients remain FP32.
    sums = torch.zeros(count, dtype=torch.float64, device=values.device).scatter_add_(0, groups, terms.double())
    return maxima + sums.clamp_min(torch.finfo(sums.dtype).tiny).log().to(values.dtype)


def loss_fn(output, batch, cfg, *, tensor_metrics=False):
    presence = output['presence_logits']
    labels = batch['presence'].to(presence.device)
    pres_loss = F.binary_cross_entropy_with_logits(presence, labels, reduction='none')
    span_doc = batch['span_doc'].to(presence.device)
    gold = batch['gold'].to(presence.device)
    n_docs = len(batch['docs'])
    logits = output['span_logits']
    if batch.get('has_active_spans', True):
        all_logsum = segment_logsumexp(logits, span_doc, n_docs)
        gold_logsum = segment_logsumexp(logits, span_doc, n_docs, gold)
        active = batch['span_active'].to(presence.device)
        span_loss = torch.where(active, all_logsum - gold_logsum, torch.zeros_like(presence))
    else:
        # Match legacy AdamW semantics: no span supervision means grad=None,
        # so momentum and weight decay for this head are not advanced spuriously.
        span_loss = presence * 0
    weights = batch.get('loss_weights')
    if weights is None:
        weights = presence.new_tensor([cfg['vertical_weights'][d['vertical']] for d in batch['docs']])
    else:
        weights = weights.to(presence.device)
    loss = ((pres_loss + cfg['lambda_span'] * span_loss) * weights).mean()
    if cfg.get('debug_checks', False) and not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    details = dict(presence_loss=pres_loss.detach().mean(), span_loss=span_loss.detach().mean())
    if not tensor_metrics:
        details = {key: value.item() for key, value in details.items()}
    return loss, details
