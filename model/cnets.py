# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch LLaMA model."""

import os
import math
from typing import List, Optional, Tuple, Union
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
import numpy as np

from .configs import EConfig

import custom_kernel
import xgboost as xgb


# Copied from transformers.models.bart.modeling_bart._make_causal_mask
def _make_causal_mask(
    input_length: int,
    past_key_values_length: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """
    Make causal mask used for bi-directional self-attention.
    """
    mask = torch.full(
        (input_length, input_length), torch.finfo(dtype).min, device=device
    )
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat(
            [
                torch.zeros(
                    input_length, past_key_values_length, dtype=dtype, device=device
                ),
                mask,
            ],
            dim=-1,
        )
    return mask


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaRotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


class LlamaLinearScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )
        t = t / self.scaling_factor

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )


class LlamaDynamicNTKScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings)
                - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(
            self.hidden_size * 2, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self._init_rope()

        self.top_k = config.top_k
        self.fused_attn = config.fused_attn

    def _init_rope(self):
        if self.config.rope_scaling is None:
            if hasattr(self.config, "rope_theta"):
                self.rotary_emb = LlamaRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    base=self.config.rope_theta,
                )
            else:
                self.rotary_emb = LlamaRotaryEmbedding(
                    self.head_dim, max_position_embeddings=self.max_position_embeddings
                )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        seq_length: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        kv_seq_len = key_states.shape[-2]  # (= seq_length.max())
        if past_key_value is not None:
            past_kv_len = past_key_value[2]  # [bsz,]
            kv_seq_len = (past_kv_len + seq_length).max()

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )

        if past_key_value is not None:
            if kv_seq_len > past_key_value[0].shape[2]:
                padding = torch.zeros(
                    (
                        bsz,
                        past_key_value[0].shape[1],
                        kv_seq_len - past_key_value[0].shape[2],
                        past_key_value[0].shape[3],
                    ),
                    dtype=past_key_value[0].dtype,
                    device=past_key_value[0].device,
                )
                past_key_value[0] = torch.cat((past_key_value[0], padding), dim=2)
                past_key_value[1] = torch.cat((past_key_value[1], padding), dim=2)
            for b in range(bsz):
                past_key_value[0][
                    b, :, past_kv_len[b] : past_kv_len[b] + seq_length[b], :
                ].copy_(key_states[b, :, : seq_length[b], :])
                past_key_value[1][
                    b, :, past_kv_len[b] : past_kv_len[b] + seq_length[b], :
                ].copy_(value_states[b, :, : seq_length[b], :])
            key_states = past_key_value[0][:, :, :kv_seq_len, :]
            value_states = past_key_value[1][:, :, :kv_seq_len, :]
            past_key_value[2] = past_kv_len + seq_length

        else:
            # Allocate KV cache
            key_states_cache = torch.zeros(
                (
                    bsz,
                    key_states.shape[1],
                    min(self.max_position_embeddings, 2048) + self.top_k,
                    key_states.shape[3],
                ),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            value_states_cache = torch.zeros(
                (
                    bsz,
                    value_states.shape[1],
                    min(self.max_position_embeddings, 2048) + self.top_k,
                    value_states.shape[3],
                ),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            for b in range(bsz):
                key_states_cache[b, :, : seq_length[b], :] = key_states[
                    b, :, : seq_length[b], :
                ]
                value_states_cache[b, :, : seq_length[b], :] = value_states[
                    b, :, : seq_length[b], :
                ]
            current_length = seq_length  # [bsz,]

            past_key_value = (
                [key_states_cache, value_states_cache, current_length]
                if use_cache
                else None
            )

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(
            query_states.dtype
        )  # [bsz, h, top_k, n]

        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(
                self.hidden_size // self.config.pretraining_tp, dim=2
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // self.config.pretraining_tp, dim=1
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(self.config.pretraining_tp)
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.config.pretraining_tp > 1:
            slice = self.intermediate_size // self.config.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [
                    F.linear(x, gate_proj_slices[i])
                    for i in range(self.config.pretraining_tp)
                ],
                dim=-1,
            )
            up_proj = torch.cat(
                [
                    F.linear(x, up_proj_slices[i])
                    for i in range(self.config.pretraining_tp)
                ],
                dim=-1,
            )

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LlamaDecoderLayeremb(nn.Module):
    def __init__(self, config, last=True):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config)
        self.mlp = LlamaMLP(config)
        self.last = last
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        seq_length: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        residual = hidden_states

        hidden_states = self.hidden_norm(hidden_states)
        input_emb = self.input_layernorm(input_emb)

        # [bsz, n, 8k]
        hidden_states = torch.cat((input_emb, hidden_states), dim=-1)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            seq_length=seq_length,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


class Model(nn.Module):
    def __init__(
        self,
        config,
        path=None,
        total_tokens=63,
        depth=5,
        top_k=8,
        model_name="llama-3.1-8b-instruct",
        gpu="blackwell",
        dynamic=False,
        temperature=1.0,
        max_kv_length=2048,
        xgboost=False,
        lin_regr=False,
        fused_attn=False,
    ):
        super().__init__()

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        config.fused_attn = fused_attn
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.lm_head = nn.Linear(
            config.hidden_size, config.draft_vocab_size, bias=False
        )

        # EAGLE-3 shares the token embedding of the target model
        from safetensors import safe_open
        import json

        try:
            with open(os.path.join(path, "model.safetensors.index.json"), "r") as f:
                index_json = json.loads(f.read())
                emb_path = index_json["weight_map"]["model.embed_tokens.weight"]
            with safe_open(
                os.path.join(path, emb_path), framework="pt", device="cpu"
            ) as f:
                tensor_slice = f.get_slice("model.embed_tokens.weight")
                vocab_size, hidden_dim = tensor_slice.get_shape()
                tensor = tensor_slice[:, :hidden_dim].float()
        except:
            with open(os.path.join(path, "pytorch_model.bin.index.json"), "r") as f:
                index_json = json.loads(f.read())
                emb_path = index_json["weight_map"]["model.embed_tokens.weight"]
            weights = torch.load(os.path.join(path, emb_path))
            tensor = weights["model.embed_tokens.weight"].float()
        self.embed_tokens.weight.data = tensor

        self.top_k = top_k
        config.top_k = top_k
        self.total_tokens = total_tokens - 1
        self.depth = depth

        self.midlayer = LlamaDecoderLayeremb(config)
        self.fc = nn.Linear(config.hidden_size * 3, config.hidden_size, bias=False)
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        d2t = torch.zeros((config.draft_vocab_size), dtype=torch.long)
        t2d = torch.zeros((config.vocab_size), dtype=torch.bool)
        self.register_buffer("d2t", d2t)
        self.register_buffer("t2d", t2d)

        self.logsoftmax = nn.LogSoftmax(dim=-1)
        for param in self.embed_tokens.parameters():
            param.requires_grad = False
        self.hidden_size = config.hidden_size
        self.num_seq = 0
        self.max_kv_length = max_kv_length

        self.model_name = model_name
        self.gpu = gpu
        self.dynamic = dynamic
        self.temperature = temperature

        self.xgboost = xgboost
        self.lin_regr = lin_regr

        # Stats
        self.stats_num_draft_runs = []
        self.bsz_prev = None

        if not self.dynamic:
            print(
                f"> Eagle: model={self.model_name} (draft=EAGLE-3) \t depth={self.depth} \t budget={self.total_tokens}"
            )
        elif self.xgboost:
            print(
                f"> Dynamic (XGBoost): model={self.model_name} (draft=EAGLE-3) \t GPU={self.gpu} \t T={self.temperature}"
            )
        elif self.lin_regr:
            print(
                f"> Dynamic (Lin regr.): model={self.model_name} (draft=EAGLE-3) \t GPU={self.gpu} \t T={self.temperature}"
            )

    def init_tree(self):
        self.tree_mask_init = torch.eye(
            self.top_k, device=self.embed_tokens.weight.device
        )[None, None]
        self.position_ids = torch.zeros(
            self.top_k, device=self.embed_tokens.weight.device, dtype=torch.long
        )
        self.tree_mask_init = self.tree_mask_init.to(self.embed_tokens.weight.device)

    def reset(self):
        self.tree_mask = None

    def init_cost_model_xgboost(self):
        self.scores_temp_list = None

        self.cost_model_base = xgb.XGBRegressor()
        self.cost_model_base.load_model(
            f"./cost_model/params/xgboost/{self.gpu}/{self.model_name}/xgboost.json"
        )
        self.cost_model_draft = xgb.XGBRegressor()
        self.cost_model_draft.load_model(
            f"./cost_model/params/xgboost/{self.gpu}/{self.model_name}_eagle3/xgboost.json"
        )

        self.num_budget_grid = 20
        self.max_budget = 100
        self.step = int(self.max_budget / self.num_budget_grid)  # ex) 5

        self.budget_idx_list = (
            torch.arange(self.num_budget_grid)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list_depth_0 = (
            torch.arange(self.step, self.step + self.top_k, self.step)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list = (
            torch.arange(self.step, self.max_budget + self.step, self.step)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list_np = np.arange(
            self.step, self.max_budget + self.step, self.step
        )

    def init_cost_model_lin_regr(self):
        self.scores_temp_list = None
        with open(
            f"./cost_model/params/lin_regr/{self.gpu}/{self.model_name}/lin_regr_param.txt",
            "r",
        ) as f:
            line = f.readline().strip().split(" ")
            self.theta_1_base, self.theta_2_base, self.theta_3_base = (
                float(line[0]),
                float(line[1]),
                float(line[2]),
            )
        with open(
            f"./cost_model/params/lin_regr/{self.gpu}/{self.model_name}_eagle3/lin_regr_param.txt",
            "r",
        ) as f:
            line = f.readline().strip().split(" ")
            self.theta_1_draft, self.theta_2_draft, self.theta_3_draft = (
                float(line[0]),
                float(line[1]),
                float(line[2]),
            )

        self.num_budget_grid = 20
        self.max_budget = 100
        self.step = int(self.max_budget / self.num_budget_grid)  # ex) 5

        self.budget_idx_list = (
            torch.arange(self.num_budget_grid)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list_depth_0 = (
            torch.arange(self.step, self.step + self.top_k, self.step)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list = (
            torch.arange(self.step, self.max_budget + self.step, self.step)
            .to(self.fc.weight.data.device)
            .to(torch.int32)
        )
        self.budget_list_np = np.arange(
            self.step, self.max_budget + self.step, self.step
        )

    def update_cost_model_xgboost(self, bsz, n_context, update_xgboost=False):
        if self.scores_temp_list is None or self.scores_temp_list.shape[0] != bsz:
            self.scores_temp_list = (
                torch.empty((bsz, self.top_k + self.depth * self.top_k**2))
                .to(self.fc.weight.data.device)
                .to(self.fc.weight.dtype)
            )
        if not update_xgboost:
            return
        torch.cuda.nvtx.range_push("XGBoost")
        N_b, N_c = np.array([bsz] * self.num_budget_grid), np.array(
            [n_context] * self.num_budget_grid
        )
        X_base = np.stack([N_b, N_c, bsz * self.budget_list_np], axis=1)
        X_draft = np.stack([np.array([bsz]), np.array([n_context])], axis=1)
        self.t_base = self.cost_model_base.predict(X_base)
        self.t_base = (
            torch.tensor(self.t_base)
            .to(self.fc.weight.data.device)
            .to(self.fc.weight.dtype)
        )
        self.t_draft = self.cost_model_draft.predict(X_draft)[0] + 0.3
        torch.cuda.nvtx.range_pop()

    def update_cost_model_lin_regr(self, bsz, n_context, update_lin_regr=False):
        if self.scores_temp_list is None or self.scores_temp_list.shape[0] != bsz:
            self.scores_temp_list = (
                torch.empty((bsz, self.top_k + self.depth * self.top_k**2))
                .to(self.fc.weight.data.device)
                .to(self.fc.weight.dtype)
            )
        if not update_lin_regr:
            return
        torch.cuda.nvtx.range_push("Lin Regr.")
        N_c, N_token = (
            np.array([bsz * n_context] * self.num_budget_grid),
            bsz * self.budget_list_np,
        )
        self.t_base = (
            self.theta_1_base * N_c + self.theta_2_base * N_token + self.theta_3_base
        )
        self.t_base = (
            torch.tensor(self.t_base)
            .to(self.fc.weight.data.device)
            .to(self.fc.weight.dtype)
        )
        self.t_draft = (
            self.theta_1_draft * (bsz * n_context)
            + self.theta_2_draft * (bsz * self.top_k)
            + self.theta_3_draft
            + 0.3
        )
        torch.cuda.nvtx.range_pop()

    def _prepare_decoder_attention_mask(
        self,
        bsz: int,
        seq_length: torch.Tensor,  # [bsz]; int
        inputs_embeds: torch.Tensor,  # [bsz, context_length.max()]
        past_key_values_length: torch.Tensor,  # [bsz,]; context length w/ verified + speculated tokens
        stable_past_key_values_length: torch.Tensor,  # [bsz,]; context length w/ only "verified" tokens
    ):
        # create causal mask
        # [bsz, seq_length.max(), past_key_values_length.max() + seq_length.max()]
        attention_mask = torch.full(
            (bsz, 1, seq_length.max(), (past_key_values_length + seq_length).max()),
            torch.finfo(torch.float32).min,
            device=inputs_embeds.device,
        )

        for b in range(bsz):
            attention_mask[
                b, 0, : seq_length[b], : seq_length[b] + past_key_values_length[b]
            ] = _make_causal_mask(
                seq_length[b],
                past_key_values_length[b],
                torch.float32,
                inputs_embeds.device,
            )

        # [MODIFIED] add tree mask
        if hasattr(self, "tree_mask") and self.tree_mask is not None:
            for b in range(bsz):
                tree_mask = self.tree_mask[b, 0, :, :]  # [topk, depth * topk]
                tree_context_length = tree_mask.shape[-1]
                attention_mask[
                    b,
                    0,
                    : seq_length[b],
                    stable_past_key_values_length[b] : stable_past_key_values_length[b]
                    + tree_context_length,
                ][tree_mask == 0] = torch.finfo(torch.float32).min

        return attention_mask

    def forward(
        self,
        hidden_states,
        input_ids,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        seq_length: Optional[torch.Tensor] = None,
        req_ids=None,
    ):
        batch_size = hidden_states.shape[0]
        if seq_length is None:
            seq_length = torch.sum(input_ids != self.padding_idx, dim=-1)
        seq_length = seq_length.to("cpu")
        seq_length_with_past = seq_length
        past_key_values_length = torch.zeros(
            (batch_size,), dtype=seq_length.dtype, device=seq_length.device
        )

        with torch.no_grad():
            inputs_embeds = self.embed_tokens(input_ids)

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][2]
            seq_length_with_past = seq_length_with_past + past_key_values_length

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.zeros(
                batch_size, seq_length.max(), dtype=torch.long, device=device
            )
            for b in range(batch_size):
                position_ids[b, : seq_length[b]] = torch.arange(
                    past_key_values_length[b],
                    seq_length[b] + past_key_values_length[b],
                    dtype=torch.long,
                    device=device,
                )

        if (
            hasattr(self, "stable_kv")
            and self.stable_kv is not None
            and (req_ids is None)
        ):
            stable_kv_len = self.stable_kv[0][2]
        elif req_ids is not None:
            stable_kv_len = self.stable_kv[0][2][req_ids]
        else:
            stable_kv_len = past_key_values_length

        attention_mask = self._prepare_decoder_attention_mask(
            batch_size,
            seq_length,
            inputs_embeds,
            past_key_values_length,
            stable_kv_len,
        )

        inputs_embeds = inputs_embeds.to(hidden_states.dtype)
        # First draft step only: fuse the 3 target hidden states; [bsz, n, 3*4k] -> [bsz, n, 4k]
        if hidden_states.shape[-1] != inputs_embeds.shape[-1]:
            hidden_states = self.fc(hidden_states)

        next_decoder_cache = () if use_cache else None

        past_key_value = past_key_values[0] if past_key_values is not None else None
        layer_outputs = self.midlayer(
            input_emb=inputs_embeds,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=True,
            seq_length=seq_length,
        )
        if use_cache:
            next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)
        hidden_states = layer_outputs[0]

        if use_cache:
            return hidden_states, next_decoder_cache

        return hidden_states

    def reset_kv(self):
        self.stable_kv = None

    def get_estimated_accept_length(
        self, scores_list: torch.Tensor, budget_list: torch.Tensor, max_budget: int
    ):
        # scores_list: [bsz, top_k + depth * topk^2]; 2D tensor (GPU)
        # budget_list: [5, 10, ..., 100] (GPU)
        # max_budget: 100
        sorted_scores_list = torch.topk(
            scores_list, k=max_budget, dim=-1, largest=True
        ).values  # [bsz, max_budget]

        # Sum of exp(log prob.) over the top-{budget} nodes, for each budget on the grid
        num_threads = 128
        estimated_accept_length = custom_kernel.exp_and_cumsum_batch(
            sorted_scores_list,
            budget_list,
            sorted_scores_list.shape[0],
            sorted_scores_list.shape[1],
            budget_list.shape[0],
            num_threads,
        )

        return estimated_accept_length

    def get_minimum_cost_config(
        self, estimated_accept_length, budget_list, tree_depth, correction_term=1
    ):
        # estimated_accept_length: [bsz, #. budget_grid]
        # budget_list: [#. budget_grid]
        bsz, num_budget_grid = estimated_accept_length.shape

        # Just averaging all
        estimated_accept_length_avg = torch.mean(
            estimated_accept_length, dim=0
        )  # [#. budget_grid]

        # Get minimum from cost model;
        #   cost = (t_base + tree_depth * correction_term * t_draft) / (estimated_accept_length + 1)
        num_threads = 128
        min_cost, min_cost_budget_idx, min_cost_budget = custom_kernel.get_min_cost(
            estimated_accept_length_avg,
            self.t_base[: budget_list.shape[0]],
            budget_list,
            num_budget_grid,
            tree_depth,
            correction_term,
            self.t_draft,
            num_threads,
        )

        return min_cost, min_cost_budget_idx, min_cost_budget

    @torch.no_grad()
    def topK_genrate(self, hidden_states, input_ids, max_depth=None, req_ids=None):
        """
        Input
            - hidden_states: [bsz, n_max, 4k]
            - input_ids: [bsz, n_max]
        """
        if self.dynamic:
            max_depth = (
                min(max_depth, self.depth) if max_depth is not None else self.depth
            )
        else:
            max_depth = self.depth

        # Input size
        bsz = input_ids.shape[0]
        b_idx = torch.arange(bsz)
        context_length = torch.sum(
            input_ids != self.padding_idx, dim=-1
        )  # [bsz,]; Context length, which includes the past tokens that are already processed
        sample_token = input_ids[b_idx, context_length - 1][
            :, None
        ]  # [bsz, 1]; Recent token, which will be the root node of token tree
        input_ids = input_ids[
            :, 1:
        ]  # remove first token to match the input condition of EAGLE model
        context_length = context_length - 1
        max_total_tokens = min(
            min(self.config.max_position_embeddings, 2048), self.max_kv_length
        ) - (
            context_length.max() + 1
        )  # Seq. len bound check

        # Tree tracking variables
        scores_list = []
        parents_list = []
        ss_token = []
        self.reset()  # Reset tree mask

        #############################################
        #   Initial run of draft model
        #############################################
        # Decoding
        if (
            hasattr(self, "stable_kv")
            and self.stable_kv is not None
            and (req_ids is None)
        ):
            self.decoding_idx += 1
            if self.num_seq > 1 and self.decoding_idx > 0:
                torch.cuda.nvtx.range_push("DraftModel")

            # Slice {input_ids} by using past_kv_len
            kv_len = self.stable_kv[0][2]  # [bsz,]
            context_length_cpu = context_length.to("cpu")
            input_ids_new = (
                torch.ones(
                    (bsz, (context_length_cpu - kv_len).max()),
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                * self.padding_idx
            )
            for b in range(bsz):
                input_ids_new[b, : context_length_cpu[b] - kv_len[b]] = input_ids[
                    b, kv_len[b] : context_length_cpu[b]
                ]
            input_ids = input_ids_new

            out_hidden, past_key_values = self(
                hidden_states,
                input_ids=input_ids,
                past_key_values=self.stable_kv,
                use_cache=True,
            )

        # Prefill
        else:
            self.num_seq += 1
            self.decoding_idx = 0

            # out_hidden: [bsz, n_max, 4k]
            # past_key_values: [1][3]; (K_cache, V_cache, cur_length)
            out_hidden, past_key_values = self(
                hidden_states, input_ids=input_ids, use_cache=True
            )

        if req_ids is None:
            self.stable_kv = []
            for l in range(len(past_key_values)):
                self.stable_kv.append(
                    [
                        past_key_values[l][0].clone(),
                        past_key_values[l][1].clone(),
                        past_key_values[l][2].clone(),
                    ]
                )
        else:
            prev_stable_kv = self.stable_kv
            self.stable_kv = []
            for l in range(len(past_key_values)):
                key_states = torch.cat(
                    (prev_stable_kv[l][0], past_key_values[l][0]), dim=0
                )
                value_states = torch.cat(
                    (prev_stable_kv[l][1], past_key_values[l][1]), dim=0
                )
                kv_len = torch.cat((prev_stable_kv[l][2], past_key_values[l][2]), dim=0)
                self.stable_kv.append([key_states, value_states, kv_len])
                del prev_stable_kv

        # LM Head
        seq_length = torch.sum(input_ids != self.padding_idx, dim=-1)  # [bsz,]
        last_hiddens = out_hidden[b_idx, seq_length - 1]  # [bsz, 4k]
        self.last_hiddens = last_hiddens
        last_headout = self.lm_head(self.norm(last_hiddens))  # [bsz, n_vocab_draft]

        if self.num_seq > 1 and self.decoding_idx > 0:
            torch.cuda.nvtx.range_pop()

        # Update the cost model only when the batch size changes
        n_context_max = (
            self.stable_kv[0][2].max().item()
            if req_ids is None
            else self.stable_kv[0][2][req_ids].max().item()
        )
        if (
            self.dynamic
            and self.xgboost
            and (self.bsz_prev is None or self.bsz_prev != bsz)
        ):
            self.update_cost_model_xgboost(bsz, n_context_max, update_xgboost=True)
        elif (
            self.dynamic
            and self.lin_regr
            and (self.bsz_prev is None or self.bsz_prev != bsz)
        ):
            self.update_cost_model_lin_regr(bsz, n_context_max, update_lin_regr=True)

        #############################################
        #   Initialize tree
        #############################################
        self.last_headout = last_headout
        last_p = self.logsoftmax(
            last_headout
        )  # log prob. for each req.; [bsz, n_vocab]
        last_p_temp = self.logsoftmax(last_headout / self.temperature)  # [bsz, n_vocab]

        topk_p, topk_indices = torch.topk(last_p, k=self.top_k, dim=-1)  # [bsz, topk]
        scores_temp, _ = torch.topk(last_p_temp, k=self.top_k, dim=-1)

        scores = topk_p  # [bsz, topk]

        scores_list.append(scores[:, None, :])  # [bsz, 1, topk]
        if self.dynamic:
            self.scores_temp_list[:, : self.top_k] = scores_temp  # [bsz, topk]
        parents_list.append(
            torch.zeros((bsz, 1), dtype=torch.long, device=scores.device)
        )  # [bsz, 1]

        if self.config.vocab_size != self.config.draft_vocab_size:
            ss_token.append(
                (topk_indices + self.d2t[topk_indices])[:, None, :]
            )  # [bsz, 1, topk]
            input_ids = topk_indices + self.d2t[topk_indices]  # [bsz, topk]
        else:
            ss_token.append(topk_indices[:, None, :])  # [bsz, 1, topk]
            input_ids = topk_indices  # [bsz, topk]

        input_hiddens = last_hiddens[:, None, :].repeat(
            1, self.top_k, 1
        )  # [bsz, 1, 4k] -> [bsz, topk, 4k]

        tree_mask = self.tree_mask_init.repeat(bsz, 1, 1, 1)  # [bsz, 1, topk, topk]
        topk_cs_indices = torch.arange(
            self.top_k, device=self.embed_tokens.weight.device
        )[None, :].repeat(
            bsz, 1
        )  # [bsz, topk]

        # Counter for #. of draft runs
        n_draft = 1

        # Initialize position ids; [bsz, topk]
        position_ids = context_length[:, None] + self.position_ids[None, :].repeat(
            bsz, 1
        )

        #########################################
        #   Initial cost check
        #       - Initialize {min_cost} and {total_tokens}
        #########################################
        if self.dynamic:
            # 1) Get estimated accept_length
            estimated_accept_length = self.get_estimated_accept_length(
                scores_list=self.scores_temp_list[:, : self.top_k],
                budget_list=self.budget_list_depth_0,
                max_budget=self.top_k,
            )
            # 2) Get min cost
            min_cost, min_cost_budget_idx, min_cost_budget = (
                self.get_minimum_cost_config(
                    estimated_accept_length,  # [bsz, #. budget grid]
                    self.budget_list_depth_0,  # [#. budget grid]
                    tree_depth=1,
                )
            )
            total_tokens = min_cost_budget

        # Tree search
        for i in range(max_depth):
            self.tree_mask = tree_mask

            if self.num_seq > 1 and self.decoding_idx > 0:
                torch.cuda.nvtx.range_push("DraftModel")

            #############################################
            #   Run draft model
            #############################################
            # out_hidden: [bsz, topk, 4k]
            out_hidden, past_key_values = self(
                input_hiddens,
                input_ids=input_ids,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=True,
                seq_length=torch.tensor([self.top_k] * bsz, device="cpu"),
                req_ids=req_ids,
            )

            # LM head & Log prob.
            last_headout = self.lm_head(
                self.norm(out_hidden)
            )  # [bsz, topk, n_vocab_draft]

            if self.num_seq > 1 and self.decoding_idx > 0:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("TreeOp")

            last_p = self.logsoftmax(last_headout)  # [bsz, topk, n_vocab]
            last_p_temp = self.logsoftmax(
                last_headout / self.temperature
            )  # [bsz, topk, n_vocab]

            position_ids += 1
            n_draft += 1

            #############################################
            #   Tree expansion
            #############################################
            bias1 = self.top_k if i > 0 else 0
            bias2 = max(0, i - 1)
            bias = 1 + (self.top_k**2) * bias2 + bias1
            parents = topk_cs_indices + bias
            parents_list.append(
                parents
            )  # [[0], [1, 2, ... , topk], [topk+1, ...]]; Node indices corresponding to "ss_token", which is a set of previous top-k tokens

            topk_p, topk_indices = torch.topk(
                last_p, self.top_k, dim=-1
            )  # top-k token id; [bsz, topk, topk]
            topk_p_temp, _ = torch.topk(
                last_p_temp, self.top_k, dim=-1
            )  # [bsz, topk, topk]

            cu_scores = (
                topk_p + scores[:, :, None]
            )  # [bsz, topk, topk] + [bsz, topk, 1]
            cu_scores_temp = (
                topk_p_temp + scores_temp[:, :, None]
            )  # [topk, topk] + [topk, 1]

            topk_cs_p, topk_cs_indices = torch.topk(
                cu_scores.view(bsz, -1), k=self.top_k, dim=-1
            )  # cumulative top-k node id; [bsz, topk]
            topk_cs_p_temp, t = torch.topk(
                cu_scores_temp.view(bsz, -1), k=self.top_k, dim=-1
            )

            scores = topk_cs_p
            scores_temp = topk_cs_p_temp

            # Update next iter's input
            out_ids = topk_cs_indices // self.top_k  # [bsz, topk]
            input_hiddens = out_hidden[
                b_idx.repeat_interleave(self.top_k), out_ids.view(-1)
            ].view(
                bsz, self.top_k, -1
            )  # [bsz, topk, 4k]

            input_ids = topk_indices.view(bsz, -1)[
                b_idx.repeat_interleave(self.top_k), topk_cs_indices.view(-1)
            ].view(
                bsz, self.top_k
            )  # [bsz, topk]

            if self.config.vocab_size != self.config.draft_vocab_size:
                ss_token.append(
                    (topk_indices + self.d2t[topk_indices])
                )  # [bsz, topk, topk]
                input_ids = input_ids + self.d2t[input_ids]  # [bsz, topk]
            else:
                ss_token.append(topk_indices)  # [bsz, topk, topk]

            scores_list.append(cu_scores)

            if self.dynamic:
                self.scores_temp_list[
                    :,
                    self.top_k
                    + i * (self.top_k**2) : self.top_k
                    + (i + 1) * (self.top_k**2),
                ] = cu_scores_temp.view(bsz, -1)

            # tree_mask: [bsz, 1, topk, (i+1)*topk] -> [bsz, 1, topk, (i+2)*topk]
            tree_mask = torch.cat(
                (
                    tree_mask[
                        b_idx.repeat_interleave(self.top_k), :, out_ids.view(-1)
                    ].view(bsz, 1, self.top_k, (i + 1) * self.top_k),
                    self.tree_mask_init.repeat(bsz, 1, 1, 1),
                ),
                dim=3,
            )
            if self.num_seq > 1 and self.decoding_idx > 0:
                torch.cuda.nvtx.range_pop()

            #########################################
            #   Cost check
            #########################################
            if self.dynamic:
                # Check at every depth, early-exit when cost starts increasing
                torch.cuda.nvtx.range_push("Estimator")

                estimated_accept_length = self.get_estimated_accept_length(
                    scores_list=self.scores_temp_list[
                        :, : self.top_k + (i + 1) * (self.top_k**2)
                    ],
                    budget_list=self.budget_list,
                    max_budget=self.max_budget,
                )
                # 2) Get min cost
                min_cost_temp, min_cost_budget_idx, min_cost_budget = (
                    self.get_minimum_cost_config(
                        estimated_accept_length,  # [bsz, #. budget grid]
                        self.budget_list,  # [#. budget grid]
                        tree_depth=i + 2,
                    )
                )

                torch.cuda.nvtx.range_pop()

                # Check termination condition
                if (i < max_depth - 1) and (min_cost_temp < min_cost):
                    min_cost = min_cost_temp
                else:
                    total_tokens = min_cost_budget
                    break

        # History of "log prob" and "token id" for all explored nodes
        scores_list = torch.cat(scores_list, dim=1).view(
            bsz, -1
        )  # log prob. for each node; [bsz, 1 + topk*depth, topk] -> [bsz, (1+topk*depth) * topk]
        ss_token_list = torch.cat(ss_token, dim=1).view(
            bsz, -1
        )  # token id for each node; [bsz, 1 + topk*depth, topk] -> [bsz, (1+topk*depth) * topk]

        # Select top-{total_tokens} for each request
        if self.dynamic:
            total_tokens = min(
                min(scores_list.shape[-1], total_tokens.item()), max_total_tokens.item()
            )
            draft_seq_length = torch.tensor([total_tokens] * bsz)
        else:
            total_tokens = min(
                self.total_tokens, max_total_tokens.item(), scores_list.shape[1]
            )
            draft_seq_length = torch.tensor([total_tokens] * bsz, dtype=torch.int32)

        top_scores_index = torch.topk(
            scores_list, k=total_tokens, dim=-1
        ).indices  # [bsz, total_tokens]
        top_scores_index = torch.sort(
            top_scores_index
        ).values  # Node id of selected tokens
        draft_tokens = ss_token_list[
            b_idx.repeat_interleave(total_tokens), top_scores_index.view(-1)
        ].view(
            bsz, total_tokens
        )  # [bsz, total_tokens]
        draft_tokens = torch.cat(
            (sample_token, draft_tokens), dim=1
        )  # cat([bsz, 1], [bsz, total_tokens]) => [bsz, total_tokens + 1]
        # parent node id for selected "top_scores_index"; 0 is sample node index
        draft_parents = (
            torch.cat(parents_list, dim=1)[
                b_idx.repeat_interleave(total_tokens),
                top_scores_index.view(-1) // self.top_k,
            ]
            .long()
            .view(bsz, total_tokens)
        )  # [bsz, total_tokens];

        mask_index = torch.searchsorted(
            top_scores_index, draft_parents - 1, right=False
        )  # [bsz, total_tokens]
        mask_index[draft_parents == 0] = -1

        mask_index = mask_index + 1
        mask_index_list = mask_index.tolist()
        # Update tree_mask by referring to the parent node idx
        tree_mask = (
            torch.eye(total_tokens + 1).bool()[None, None, :, :].repeat(bsz, 1, 1, 1)
        )  # [bsz, 1, total_tokens + 1, total_tokens + 1]
        tree_mask[:, :, :, 0] = True

        for b in range(bsz):
            for i in range(total_tokens):
                tree_mask[b, 0, i + 1].add_(tree_mask[b, 0, mask_index_list[b][i]])
        tree_position_ids = (
            torch.sum(tree_mask, dim=-1).squeeze(1) - 1
        )  # [bsz, total_tokens + 1]
        tree_mask = tree_mask.float()

        del parents_list, scores_list, ss_token, ss_token_list, draft_parents

        # retrieve indices
        retrieve_indices_list = []  # [bsz,]
        max_depth = (
            torch.max(tree_position_ids, dim=-1).values.to("cpu") + 1
        )  # [bsz,]; maximum depth among the selected nodes
        for b in range(bsz):
            noleaf_index = torch.unique(mask_index[b]).tolist()
            noleaf_num = len(noleaf_index) - 1
            leaf_num = total_tokens - noleaf_num

            retrieve_indices = (
                torch.zeros(leaf_num, max_depth[b].item(), dtype=torch.long) - 1
            )
            retrieve_indices = retrieve_indices.tolist()

            rid = 0
            position_ids_list = tree_position_ids[b].tolist()

            for i in range(total_tokens + 1):
                if i not in noleaf_index:
                    cid = i
                    depth = position_ids_list[i]
                    for j in reversed(range(depth + 1)):
                        retrieve_indices[rid][j] = cid
                        cid = mask_index_list[b][cid - 1]
                    rid += 1

            retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
            retrieve_indices_list.append(retrieve_indices)

        del (
            mask_index,
            mask_index_list,
            noleaf_index,
            noleaf_num,
            leaf_num,
            max_depth,
            rid,
        )
        tree_position_ids = tree_position_ids.to(hidden_states.device)

        draft_seq_length = draft_seq_length + 1  # includes "sample token"

        # Stats
        self.stats_num_draft_runs.append(n_draft)
        self.bsz_prev = bsz
        return (
            draft_tokens,
            retrieve_indices_list,
            tree_mask,
            tree_position_ids,
            draft_seq_length,
        )
