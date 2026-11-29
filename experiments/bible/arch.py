"""The few places where the scripts depend on the model architecture.

Supported: GPT-NeoX (Pythia) and OLMo-2. Both have one key/value head per query head and a
linear output projection whose input is the concatenation of the heads' outputs z, so hooks on
that projection see z for every head.

  layers(model)       the transformer blocks
  out_proj(layer)     the attention output projection (input: z, [.., H * d_head])
  qkv(layer, H, hd)   W_Q, W_K, W_V [H, hd, d] and biases [H, hd] (zeros where the model has none)
  pre_norm(layer)     (gain, bias) of the norm the attention reads, or None (OLMo-2 normalises after)
  rotary_dims(model)  number of rotary dimensions per head
"""
from __future__ import annotations

import torch


def kind(model):
    t = model.config.model_type
    if t == "gpt_neox":
        return "neox"
    if t in ("olmo2", "olmo"):
        return "olmo"
    raise ValueError(f"unsupported architecture: {t}")


def layers(model):
    return model.gpt_neox.layers if kind(model) == "neox" else model.model.layers


def out_proj(layer):
    return layer.attention.dense if hasattr(layer, "attention") else layer.self_attn.o_proj


def qkv(layer, H, hd):
    if hasattr(layer, "attention"):
        att = layer.attention
        d = att.query_key_value.weight.shape[1]
        W = att.query_key_value.weight.detach().float().view(H, 3, hd, d)
        b = att.query_key_value.bias.detach().float().view(H, 3, hd)
        return [W[:, k] for k in range(3)], [b[:, k] for k in range(3)]
    att = layer.self_attn
    Ws, bs = [], []
    for p in (att.q_proj, att.k_proj, att.v_proj):
        W = p.weight.detach().float()
        if W.shape[0] != H * hd:
            raise ValueError("grouped key/value heads are not supported")
        Ws.append(W.view(H, hd, -1))
        bs.append(p.bias.detach().float().view(H, hd) if p.bias is not None else torch.zeros(H, hd))
    return Ws, bs


def pre_norm(layer):
    n = getattr(layer, "input_layernorm", None)
    if n is None:
        return None
    return n.weight.detach().float(), (n.bias.detach().float() if getattr(n, "bias", None) is not None
                                       else torch.zeros_like(n.weight, dtype=torch.float32))


def rotary_dims(model):
    if kind(model) == "neox":
        return int(layers(model)[0].attention.rotary_ndims)
    return model.config.hidden_size // model.config.num_attention_heads
