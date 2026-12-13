import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel


class Verifier(nn.Module):
    def __init__(self, config, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(config['model_name'])
        if 'hidden_size' in config and self.encoder.config.hidden_size != config['hidden_size']:
            raise ValueError('Unexpected encoder hidden size')
        if getattr(self.encoder.config, 'is_decoder', False):
            raise ValueError('A bidirectional encoder is required')
        self.window_batch_size = config.get('window_batch_size', 4)
        self.checkpoint_windows = config.get('gradient_checkpointing', False)
        self.dropout = nn.Dropout(config['dropout'])
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)
        if config.get('gradient_checkpointing'):
            self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask, owners, n_candidates):
        def encode(ids, mask):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            return self.head(self.dropout(hidden)).squeeze(-1).float()
        parts = []
        for start in range(0, len(input_ids), self.window_batch_size):
            args = (input_ids[start:start+self.window_batch_size], attention_mask[start:start+self.window_batch_size])
            parts.append(checkpoint(encode, *args, use_reentrant=False) if self.training and self.checkpoint_windows else encode(*args))
        window_logits = torch.cat(parts)
        # Identical differentiable max pooling in training and inference.
        return torch.stack([window_logits[owners == i].max() for i in range(n_candidates)])


def loss_fn(logits, labels):
    return nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
