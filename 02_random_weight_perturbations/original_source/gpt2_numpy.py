"""Read-only NumPy GPT-2 inference for a local FP32 safetensors checkpoint."""
import json
import struct
import sys
from pathlib import Path

import numpy as np



class GPT2:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            self.header = json.loads(stream.read(length))
        base = 8 + length
        self.p = {}
        for name, info in self.header.items():
            if name == '__metadata__' or name.endswith('.attn.bias') or name.endswith('.attn.masked_bias'):
                continue
            assert info['dtype'] == 'F32', (name, info['dtype'])
            self.p[name] = np.memmap(self.path, dtype='<f4', mode='r',
                                     offset=base + info['data_offsets'][0], shape=tuple(info['shape']))
        self.E = self.p['wte.weight']
        self.gamma = self.p['ln_f.weight']
        self.beta = self.p['ln_f.bias']

    @staticmethod
    def standardize(x):
        center = x - x.mean(axis=-1, keepdims=True)
        return center / np.sqrt(np.mean(center * center, axis=-1, keepdims=True) + np.float32(1e-5))

    def ln(self, x, key):
        return self.standardize(x) * self.p[key + '.weight'] + self.p[key + '.bias']

    def affine(self, x, key):
        return x @ self.p[key + '.weight'] + self.p[key + '.bias']

    def features(self, tokens):
        """Return normalized pre-affine final LayerNorm features for all positions."""
        tokens = np.asarray(tokens, dtype=np.int64)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        B, T = tokens.shape
        assert T <= 1024
        x = np.asarray(self.E[tokens] + self.p['wpe.weight'][np.arange(T)], dtype=np.float32)
        mask = np.triu(np.ones((T, T), dtype=bool), 1)
        for i in range(12):
            key = f'h.{i}'
            qkv = self.affine(self.ln(x, key + '.ln_1'), key + '.attn.c_attn')
            q, k, v = [a.reshape(B, T, 12, 64).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, axis=-1)]
            scores = (q @ k.swapaxes(-1, -2)) * np.float32(0.125)
            scores = np.where(mask, np.float32(-1e10), scores)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            context = (probs @ v).transpose(0, 2, 1, 3).reshape(B, T, 768)
            x = x + self.affine(context, key + '.attn.c_proj')
            y = self.affine(self.ln(x, key + '.ln_2'), key + '.mlp.c_fc')
            y = np.float32(0.5) * y * (np.float32(1.0) + np.tanh(np.float32(np.sqrt(2 / np.pi)) * (y + np.float32(0.044715) * y * y * y)))
            x = x + self.affine(y, key + '.mlp.c_proj')
        return self.standardize(x)

    def logits_from_features(self, f, gamma=None, beta=None):
        if gamma is None:
            gamma = self.gamma
        if beta is None:
            beta = self.beta
        return (f * gamma + beta) @ self.E.T

    def next_logits(self, tokens, gamma=None, beta=None):
        f = self.features(tokens)[:, -1, :]
        return self.logits_from_features(f, gamma=gamma, beta=beta)


def tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def cross_entropy(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    maximum = logits.max(axis=-1)
    return maximum + np.log(np.exp(logits - maximum[..., None]).sum(axis=-1)) - np.take_along_axis(logits, labels[..., None], axis=-1)[..., 0]
