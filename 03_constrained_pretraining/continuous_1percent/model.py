"""Small decoder-only Transformer for the constrained-pretraining pilot.

Architecture: learned token/position embeddings, pre-LayerNorm residual blocks,
causal scaled dot-product attention, GELU MLPs, and a tied vocabulary projection.
All learned independent parameters, including LayerNorm gains, are
included by model.parameters(); the tied vocabulary matrix is counted once.
Linear layers and LayerNorm have no bias parameters, so every learned tensor
has a nonzero initialization norm for tensorwise relative constraints.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int = 256
    context_length: int = 128
    width: int = 128
    depth: int = 4
    heads: int = 4
    expansion: int = 4
    init_std: float = 0.02
    layer_norm_epsilon: float = 1e-5


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.width % cfg.heads == 0
        self.heads = cfg.heads
        self.head_size = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.proj = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_size).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_size).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_size).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(batch, length, width))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.width, cfg.expansion * cfg.width, bias=False)
        self.proj = nn.Linear(cfg.expansion * cfg.width, cfg.width, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate='tanh'))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.width, eps=cfg.layer_norm_epsilon, bias=False)
        self.attn = Attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.width, eps=cfg.layer_norm_epsilon, bias=False)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class TinyTransformer(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position_embedding = nn.Embedding(cfg.context_length, cfg.width)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(cfg.width, eps=cfg.layer_norm_epsilon, bias=False)
        self.apply(self._initialize)
        # GPT-style residual branch scaling, explicitly recorded in the recipe.
        residual_std = cfg.init_std / math.sqrt(2 * cfg.depth)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    def _initialize(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, targets=None):
        batch, length = tokens.shape
        if length > self.cfg.context_length:
            raise ValueError('Input exceeds configured context length')
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        h = self.final_norm(x)
        logits = F.linear(h, self.token_embedding.weight)
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1))

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def configuration(self):
        return asdict(self.cfg)
