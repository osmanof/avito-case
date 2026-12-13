import torch
from torch import nn


class CandidateRouter(nn.Module):
    def __init__(self,input_dim,kind,settings):
        super().__init__(); self.kind=kind; h=settings['hidden_dim']; dropout=settings['dropout']
        if kind=='mlp':
            self.body=nn.Sequential(nn.Linear(input_dim,h),nn.GELU(),nn.Dropout(dropout),nn.Linear(h,settings['mlp_hidden2']),nn.GELU(),nn.Dropout(dropout),nn.Linear(settings['mlp_hidden2'],1))
        else:
            self.projection=nn.Linear(input_dim,h)
            layer=nn.TransformerEncoderLayer(d_model=h,nhead=settings['attention_heads'],dim_feedforward=settings['feedforward_dim'],dropout=dropout,batch_first=True,norm_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,num_layers=settings['transformer_layers'],enable_nested_tensor=False)
            self.head=nn.Linear(h,1)
    def forward(self,features,valid):
        if self.kind=='mlp': scores=self.body(features).squeeze(-1)
        else:
            encoded=self.encoder(self.projection(features),src_key_padding_mask=~valid)
            scores=self.head(encoded).squeeze(-1)
        return scores.masked_fill(~valid,-1e9)


def listwise_loss(scores,target):
    eligible=target>=0
    if not eligible.any(): return None
    return nn.functional.cross_entropy(scores[eligible],target[eligible])
