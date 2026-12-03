"""Reading bison-1 checkpoints: tensor names and the safetensors files they live in.

Shared by the engine (bison.engine) and the quantizer (bison.quant), so the quantizer does not import the engine.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

OVERRIDES_KEY = "baseten_modeling_overrides"
# (short name, key under `layers.<i>.`) of every tensor of a decoder layer, in the order a layer buffer holds them.
FIELDS = (("in_norm", "input_layernorm.weight"), ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
          ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"), ("q_norm", "self_attn.q_norm.weight"),
          ("k_norm", "self_attn.k_norm.weight"), ("post_attn_norm", "post_attention_layernorm.weight"),
          ("pre_ff_norm", "pre_feedforward_layernorm.weight"), ("gate", "mlp.gate_proj.weight"),
          ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight"),
          ("post_ff_norm", "post_feedforward_layernorm.weight"), ("scalar", "layer_scalar"))
VISION_FIELDS = tuple((name, key.replace("_proj.weight", "_proj.linear.weight")) for name, key in FIELDS[:-1])
VISION_PREFIX = "model.vision_tower."


class Shards:
    """Tensors of a (possibly sharded) safetensors checkpoint, by name."""

    def __init__(self, model_dir: str | Path):
        from safetensors import safe_open

        d = Path(model_dir)
        index = d / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
            self.files = {f: safe_open(str(d / f), framework="pt") for f in set(self.where.values())}
        elif (d / "model.safetensors").exists():
            f = safe_open(str(d / "model.safetensors"), framework="pt")
            self.files = {"model.safetensors": f}
            self.where = {k: "model.safetensors" for k in f.keys()}
        elif (d / "base.safetensors").exists():
            f = safe_open(str(d / "base.safetensors"), framework="pt")
            self.files = {"base.safetensors": f}
            self.where = {k: "base.safetensors" for k in f.keys()}
        else:
            raise FileNotFoundError(f"no safetensors files found in {d}")

    def has(self, name: str) -> bool:
        return name in self.where

    def get(self, name: str) -> torch.Tensor:
        return self.files[self.where[name]].get_tensor(name)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.files[self.where[name]].get_slice(name).get_shape())

    def rows(self, name: str, ids: list[int]) -> torch.Tensor:
        """A few rows of a matrix, without reading the rest of it."""
        table = self.files[self.where[name]].get_slice(name)
        return torch.cat([table[i: i + 1] for i in ids])


def decoder_prefix(shards: Shards) -> str:
    return next(p for p in ("model.language_model.", "model.") if shards.has(p + "norm.weight"))
