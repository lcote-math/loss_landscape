"""Small, from-scratch causal byte transformers for the initialization study.

There is no dropout or stochastic layer. The only parameter drawn at random is
the initial state: all linear/embedding weights are Gaussian, biases are zero,
and LayerNorm scales are one. Embedding and readout share one Parameter object.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_model: int
    n_layers: int
    n_heads: int
    context_length: int = 128
    vocab_size: int = 256
    mlp_ratio: int = 4
    init_std: float = 0.02
    layer_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size != 256:
            raise ValueError("This experiment uses the fixed 256-byte vocabulary")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=True
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.out_proj(attended)


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.in_proj = nn.Linear(
            config.d_model, config.mlp_ratio * config.d_model, bias=True
        )
        self.out_proj = nn.Linear(
            config.mlp_ratio * config.d_model, config.d_model, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.gelu(self.in_proj(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class ByteTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.apply(self._initialize)
        # Scale the residual branch outputs at initialization.
        for block in self.blocks:
            nn.init.normal_(
                block.attn.out_proj.weight,
                mean=0.0,
                std=config.init_std / math.sqrt(2 * config.n_layers),
            )
            nn.init.normal_(
                block.mlp.out_proj.weight,
                mean=0.0,
                std=config.init_std / math.sqrt(2 * config.n_layers),
            )

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        if length > self.config.context_length:
            raise ValueError("Sequence exceeds the configured context length")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        # No separately registered readout parameter: tying is exact.
        return F.linear(x, self.token_embedding.weight)

    def loss(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self(tokens)
        return F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))


def parameter_summary(model: ByteTransformer) -> dict[str, Any]:
    count = 0
    squared_norm = 0.0
    matrix_squared_norm = 0.0
    digest = hashlib.sha256()
    tensors = []
    for name, parameter in model.named_parameters(remove_duplicate=True):
        detached = parameter.detach().cpu().contiguous()
        value = float(detached.double().square().sum())
        count += parameter.numel()
        squared_norm += value
        if parameter.ndim >= 2:
            matrix_squared_norm += value
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(str(tuple(parameter.shape)).encode("ascii") + b"\x00")
        digest.update(detached.numpy().tobytes())
        tensors.append({"name": name, "shape": list(parameter.shape), "count": parameter.numel(), "squared_norm": value})
    return {
        "count": count,
        "unique_tensor_count": len(tensors),
        "norm": math.sqrt(squared_norm),
        "squared_norm": squared_norm,
        "matrix_squared_norm": matrix_squared_norm,
        "parameter_sha256": digest.hexdigest(),
        "tensors": tensors,
    }


def snapshot(model: ByteTransformer) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters(remove_duplicate=True)}


def relative_displacement(
    model: ByteTransformer, initial: dict[str, torch.Tensor]
) -> dict[str, float]:
    update_sq = 0.0
    initial_sq = 0.0
    dot = 0.0
    final_sq = 0.0
    for name, parameter in model.named_parameters(remove_duplicate=True):
        old = initial[name].double()
        current = parameter.detach().double().cpu()
        update_sq += float((current - old).square().sum())
        initial_sq += float(old.square().sum())
        final_sq += float(current.square().sum())
        dot += float((current * old).sum())
    return {
        "absolute": math.sqrt(update_sq),
        "relative_to_own_initial_norm": math.sqrt(update_sq / initial_sq),
        "initial_norm": math.sqrt(initial_sq),
        "current_norm": math.sqrt(final_sq),
        "cosine_with_initial": dot / math.sqrt(initial_sq * final_sq),
    }


def model_from_checkpoint(path: str) -> tuple[ByteTransformer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ByteTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint
