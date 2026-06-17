from typing import Optional, Tuple, Union
from collections import namedtuple
from einops import rearrange

import math
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel

CausalLMOutput = namedtuple("CausalLMOutput", ["logits"])


class MDDCConfig(PretrainedConfig):
    model_type = "mddc"

    def __init__(
        self,
        block_size: int = 2048,
        vocab_size: int = 32000,
        n_layer: int = 32,
        n_head: int = 32,
        dim: int = 2560,
        intermediate_size: int = None,
        n_local_heads: int = -1,
        head_dim: int = 64,
        rope_base: float = 10000,
        norm_eps: float = 1e-5,
        use_gradient_checkpointing: bool = False,
        is_training: bool = False,
        use_qk_norm: bool = False,
        pad_token_id: Optional[int] = None,
        use_parallel_residual: bool = True,
        use_linear_bias: bool = True,
        rotary_pct: float = 0.25,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        use_layer_cache: bool = True,
        dense: bool = True,
        dynamic_dense: bool = True,
        sepln: bool = True,
        dense_type: str = "qkvr",
        expand_last: bool = False,
        round64: bool = False,
        use_rope: bool = True,
        **kwargs,
    ):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.dim = dim
        self.intermediate_size = intermediate_size
        self.n_local_heads = n_local_heads
        self.head_dim = head_dim
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.is_training = is_training
        self.use_qk_norm = use_qk_norm
        self.use_parallel_residual = use_parallel_residual
        self.use_linear_bias = use_linear_bias
        self.rotary_pct = rotary_pct
        self.use_layer_cache = use_layer_cache
        self.dense = dense
        self.dynamic_dense = dynamic_dense
        self.sepln = sepln
        self.dense_type = dense_type
        self.expand_last = expand_last
        self.round64 = round64
        self.use_rope = use_rope

        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.dim
        self.head_dim = self.dim // self.n_head

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


def precompute_freqs_cis(seq_len: int, n_elem: int, base: int = 10000, dtype: torch.dtype = torch.float16) -> Tensor:
    freqs = 1.0 / (
        base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem)
    )
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor, mode="half") -> Tensor:
    if mode == "half":
        xshaped = x.float().reshape(*x.shape[:-1], 2, -1).transpose(-1, -2)
    elif mode == "alternative":
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    else:
        raise ValueError(f"Unknown rotary mode: {mode}, expected 'half' or 'alternative'")
    freqs_cis = freqs_cis.view(-1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )
    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)


class RMSnormNoscale(nn.Module):
    def __init__(self, epsilon=1e-6, dim=-1):
        super().__init__()
        self.dim = dim
        self.epsilon = epsilon

    def forward(self, inputs):
        var = inputs.pow(2).mean(dim=self.dim, keepdim=True)
        normed_inputs = inputs * torch.rsqrt(var + self.epsilon)
        return normed_inputs


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class FeedForward(nn.Module):
    def __init__(
        self, config: MDDCConfig, lidx, round128=True, scale_with_layer=True
    ) -> None:
        super().__init__()
        hid_dim = config.intermediate_size
        if scale_with_layer and config.n_layer > 1:
            hid_dim = hid_dim * (lidx / (config.n_layer - 1) + 0.5)
        if round128:
            hid_dim = round(hid_dim / 128) * 128
        self.w1 = nn.Linear(config.dim, hid_dim, bias=config.use_linear_bias)
        self.w2 = nn.Linear(hid_dim, config.dim, bias=config.use_linear_bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.gelu(self.w1(x)))


class KVCache(nn.Module):
    def __init__(
        self, max_batch_size, max_seq_length, n_heads, head_dim, dtype=torch.float16
    ):
        super().__init__()
        self.seq_length = max_seq_length
        cache_shape = (max_batch_size, n_heads, self.seq_length, head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(self, input_pos, k_val, v_val):
        assert input_pos.shape[0] == k_val.shape[2]
        k_out = self.k_cache
        v_out = self.v_cache
        k_out[:, :, input_pos] = k_val
        v_out[:, :, input_pos] = v_val
        return k_out, v_out


class LayerCache(nn.Module):
    def __init__(self, max_batch_size, num_layers, model_dim, dtype=torch.float16):
        super().__init__()
        cache_shape = (num_layers + 1, max_batch_size, 1, model_dim)  # LBTD
        self.register_buffer("layer_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(self, x, lidx):
        self.layer_cache[lidx] = x
        return self.layer_cache[: lidx + 1]


class Attention(nn.Module):
    def __init__(self, config: MDDCConfig, lidx):
        super().__init__()
        assert config.dim % config.n_head == 0

        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        self.config = config
        if self.config.dense_type == "l" or not self.config.dense:
            self.wqkv = nn.Linear(config.dim, total_head_dim, bias=True)
        elif self.config.dense_type == "qkvr":
            self.wq = nn.Linear(config.dim, config.n_head * config.head_dim, bias=True)
            self.wk = nn.Linear(
                config.dim, config.n_local_heads * config.head_dim, bias=True
            )
            self.wv = nn.Linear(
                config.dim, config.n_local_heads * config.head_dim, bias=True
            )

        self.wo = nn.Linear(config.dim, config.dim, bias=True)
        self.lidx = lidx
        self.kv_cache = None

        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.scale_factor = 1 / math.sqrt(self.head_dim)
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim
        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.norm_eps)

        self.use_rope = config.use_rope
        self.rotary_ndims = int(self.head_dim * config.rotary_pct)

        self._register_load_state_dict_pre_hook(self.load_hook)

    def load_hook(self, state_dict, prefix, *args):
        if prefix + "wq.weight" in state_dict and (
            self.config.dense_type == "l" or not self.config.dense
        ):
            wq = state_dict.pop(prefix + "wq.weight")
            wk = state_dict.pop(prefix + "wk.weight")
            wv = state_dict.pop(prefix + "wv.weight")
            state_dict[prefix + "wqkv.weight"] = torch.cat([wq, wk, wv])

    def forward(
        self,
        x: Union[Tuple[Tensor], Tensor],
        freqs_cis: Tensor,
        mask: Tensor,
        input_pos: Optional[Tensor] = None,
    ) -> Tensor:
        if self.lidx == 0 or self.config.dense_type == "l" or not self.config.dense:
            bsz, seqlen, _ = x.shape
        else:
            C, (bsz, seqlen, _) = len(x), x[0].shape
        kv_size = self.n_local_heads * self.head_dim

        if self.config.dense_type == "l" or not self.config.dense:
            q, k, v = self.wqkv(x).split([self.dim, kv_size, kv_size], dim=-1)
            q = q.view(bsz, seqlen, self.n_head, self.head_dim)
            k = k.view(bsz, seqlen, self.n_local_heads, self.head_dim)
            v = v.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        elif self.config.dense_type == "qkvr":
            if self.lidx == 0:
                xq, xk, xv = x, x, x
            else:
                xq, xk, xv = x[0], x[1], x[2]
            q = self.wq(xq).view(bsz, seqlen, self.n_head, self.head_dim)
            k = self.wk(xk).view(bsz, seqlen, self.n_local_heads, self.head_dim)
            v = self.wv(xv).view(bsz, seqlen, self.n_local_heads, self.head_dim)

        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_rope:
            if self.rotary_ndims == self.head_dim:
                q = apply_rotary_emb(q, freqs_cis)
                k = apply_rotary_emb(k, freqs_cis)
            else:
                q_rot = q[..., : self.rotary_ndims]
                q_pass = q[..., self.rotary_ndims :]
                k_rot = k[..., : self.rotary_ndims]
                k_pass = k[..., self.rotary_ndims :]
                q_rot = apply_rotary_emb(q_rot, freqs_cis, mode="half")
                k_rot = apply_rotary_emb(k_rot, freqs_cis, mode="half")
                q = torch.cat((q_rot, q_pass), dim=-1)
                k = torch.cat((k_rot, k_pass), dim=-1)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if self.kv_cache is not None:
            if seqlen == 1:
                k, v = self.kv_cache.update(input_pos, k, v)
            else:
                _, _ = self.kv_cache.update(input_pos, k, v)

        k_mask = mask[:, :, :, : k.shape[-2]]
        logits = q @ k.transpose(-2, -1) * self.scale_factor
        min_value = torch.finfo(torch.float16).min
        logits = torch.where(k_mask, logits, min_value)
        probs = logits.softmax(-1)
        y = probs @ v
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        y = self.wo(y)
        return y


class MultiwayDynamicDenseBlock(nn.Module):
    def __init__(self, config: MDDCConfig, lidx: int, last_layer=False) -> None:
        super().__init__()
        self.norm = RMSnormNoscale(epsilon=config.norm_eps)
        self.eps = config.norm_eps
        self.C = len(config.dense_type) if not last_layer else 1
        self.lidx = lidx
        l = lidx + 2
        hid_dim, out_dim = l * self.C, l * self.C
        if last_layer and config.expand_last:
            hid_dim *= 4
        if config.round64:
            hid_dim = (hid_dim // 64 + 1) * 64
        self.w1 = nn.Linear(config.dim, hid_dim, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(hid_dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        dw = self.w2(self.act(self.w1(x)))  # BTD->BTL
        dw = rearrange(dw, "B T (C L) -> C B T L", C=self.C)
        return dw

    def layer_mix(self, hids, dw) -> Tensor:
        x = tuple(
            [
                sum(dw[cidx, :, :, j, None] * hids[j] for j in range(self.lidx + 2))
                for cidx in range(self.C)
            ]
        )
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: MDDCConfig, lidx) -> None:
        super().__init__()
        self.lidx = lidx
        self.config = config
        self.attention = Attention(config, lidx)
        self.feed_forward = FeedForward(config, lidx)
        self.ffn_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.use_parallel_residual = config.use_parallel_residual

        if self.config.sepln and self.lidx > 0:
            self.attention_norms = torch.nn.ModuleList(
                [nn.LayerNorm(config.dim, eps=config.norm_eps) for _ in range(3)]
            )
        else:
            self.attention_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)

    def forward(
        self,
        x: Union[Tuple[Tensor], Tensor],
        input_pos: Tensor,
        freqs_cis: Tensor,
        mask: Tensor,
    ) -> Tensor:
        if self.config.dense_type == "l" or self.lidx == 0 or not self.config.dense:
            res = x
            normed_x = self.attention_norm(x)
        elif self.config.dense_type == "qkvr":
            res = x[-1]
            if not self.config.sepln:
                normed_x = self.attention_norm(x[:3])
            else:
                normed_x = tuple(
                    [norm_fn(_x) for norm_fn, _x in zip(self.attention_norms, x[:3])]
                )
        h = res + self.attention(normed_x, freqs_cis, mask, input_pos)
        out = h + self.feed_forward(
            self.ffn_norm(res if self.use_parallel_residual else h)
        )
        return out


class MDDC(PreTrainedModel):
    config_class = MDDCConfig

    def __init__(self, config: MDDCConfig) -> None:
        super().__init__(config)
        self.config = config
        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        self.is_training = config.is_training

        self.layers = nn.ModuleList(
            TransformerBlock(config, lidx) for lidx in range(config.n_layer)
        )
        self.norm = nn.LayerNorm(config.dim, eps=config.norm_eps)

        C = len(self.config.dense_type)
        self.dense_bs = nn.ParameterList(
            [
                nn.Parameter(
                    data=torch.randn(C if lidx != config.n_layer - 1 else 1, lidx + 2)
                )
                for lidx in range(config.n_layer)
            ]
        )

        self.layer_cache = None
        self.use_layer_cache = (
            False if self.is_training else self.config.use_layer_cache
        )

        self.dynamic = self.config.dynamic_dense
        self.dense = self.config.dense
        if self.dynamic:
            self.dynamic_dense = nn.ModuleList(
                [
                    MultiwayDynamicDenseBlock(
                        config, lidx, last_layer=lidx == config.n_layer - 1
                    )
                    for lidx in range(config.n_layer)
                ]
            )

        self.rotary_ndims = int(config.head_dim * config.rotary_pct)
        self.freqs_cis: Optional[Tensor] = None
        self.mask_cache: Optional[Tensor] = None
        self.max_batch_size = -1
        self.max_seq_length = -1

    def setup_caches(self, max_batch_size, max_seq_length, dtype=torch.float16):
        if (
            self.max_seq_length >= max_seq_length
            and self.max_batch_size >= max_batch_size
        ):
            return
        head_dim = self.config.dim // self.config.n_head
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size

        if not self.config.is_training:
            if self.use_layer_cache:
                self.layer_cache = LayerCache(
                    max_batch_size, self.config.n_layer, self.config.dim, dtype=dtype
                )
            for b in self.layers:
                b.attention.kv_cache = KVCache(
                    max_batch_size,
                    max_seq_length,
                    self.config.n_local_heads,
                    head_dim,
                    dtype=dtype,
                )

        self.freqs_cis = precompute_freqs_cis(
            self.config.block_size, self.rotary_ndims, self.config.rope_base
        ).to(self.device)

    def forward(
        self,
        idx: Tensor,
        mask: Optional[Tensor] = None,
        input_pos: Optional[Tensor] = None,
        return_tensor=True,
    ) -> Tensor:
        if input_pos is None:
            input_pos = torch.arange(idx.shape[1], device=idx.device, dtype=torch.int)

        self.freqs_cis = self.freqs_cis.to(idx.device)
        freqs_cis = self.freqs_cis[input_pos]

        if mask is None:
            mask = torch.ones(idx.shape[0], 1, idx.shape[1], idx.shape[1], device=idx.device, dtype=torch.bool)
        mask = mask.bool()
        if mask.dim() == 3 and mask.shape[1] == 1:
            batch_size, _, seq_len = mask.shape
            mask = mask.view(batch_size, 1, 1, seq_len)

        x = idx
        _, seqlen, _ = x.shape

        use_layer_cache = self.use_layer_cache and seqlen == 1
        if use_layer_cache:
            self.layer_cache.update(x, 0)
        else:
            hiddens = torch.zeros(self.config.n_layer + 1, *x.shape, device=x.device)
            hiddens[0] = x

        for i, layer in enumerate(self.layers):
            if self.use_gradient_checkpointing:
                x = checkpoint(layer, x, input_pos, freqs_cis, mask)
            else:
                x = layer(x, input_pos, freqs_cis, mask)

            if use_layer_cache:
                _hidden = self.layer_cache.update(x, i + 1)
            else:
                hiddens[i + 1] = x
                _hidden = hiddens[:i + 2]

            if self.dynamic and self.dense:
                dw = self.dynamic_dense[i](x)
                dw = dw + self.dense_bs[i][:, None, None, :]
                if seqlen > 1:
                    x = torch.einsum("LBTD, CBTL -> CBTD", _hidden, dw)
                else:
                    x = self.dynamic_dense[i].layer_mix(_hidden, dw)

        if (
            self.config.dense_type == "qkvr"
            and self.config.dense
            and self.config.dynamic_dense
        ):
            x = x[0]
        x = self.norm(x)
        logits = x
        if return_tensor:
            return logits
        else:
            return CausalLMOutput(logits=logits)
