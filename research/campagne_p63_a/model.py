"""Petit Transformer de variables, initialisé intégralement de zéro."""
import torch
from torch import nn


class FTTransformer(nn.Module):
    def __init__(self,n_numeric,category_sizes,config,initial_bias):
        super().__init__(); d=config['dimension']
        self.numeric_weight=nn.Parameter(torch.empty(n_numeric,d))
        self.numeric_bias=nn.Parameter(torch.zeros(n_numeric,d))
        nn.init.normal_(self.numeric_weight,std=.02)
        self.categories=nn.ModuleList([nn.Embedding(n,d) for n in category_sizes])
        self.cls=nn.Parameter(torch.zeros(1,1,d)); nn.init.normal_(self.cls,std=.02)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=config['heads'],
            dim_feedforward=config['feedforward'],dropout=config['dropout'],
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=config['layers'],enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias,float(initial_bias))

    def forward(self,num,cat):
        tokens=num.unsqueeze(-1)*self.numeric_weight+self.numeric_bias
        categorical=torch.stack([layer(cat[:,j]) for j,layer in enumerate(self.categories)],dim=1)
        tokens=torch.cat([self.cls.expand(len(num),-1,-1),tokens,categorical],dim=1)
        return self.head(self.encoder(tokens)[:,0]).squeeze(-1)
