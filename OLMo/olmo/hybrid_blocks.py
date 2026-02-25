import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable
from einops import rearrange, repeat
import math

from .model import LayerNorm, Dropout, Activation
from .config import ModelConfig

# ===================== Inference Parameters =====================
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from fla.layers.gated_deltanet import GatedDeltaNet
from fla.layers.gla import GatedLinearAttention
from fla.layers.gated_deltaproduct import GatedDeltaProduct
from fla.models.utils import Cache
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from mamba_ssm.ops.triton.selective_state_update import selective_state_update

from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d.causal_conv1d_varlen import causal_conv1d_varlen_states

# Distributed imports for Mamba2
from mamba_ssm.distributed.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from mamba_ssm.distributed.distributed_utils import all_reduce, reduce_scatter

class InferenceParams:
    def __init__(self, max_seqlen: int, max_batch_size: int):
        self.seqlen_offset = 0
        self.key_value_memory_dict = {}
        self.max_batch_size = max_batch_size
    
    def size(self):
        return torch.Size([self.max_batch_size])
    
    def unsqueeze(self, dim):
        new_params = InferenceParams(0, 0)  # max_seqlen and max_batch_size not used after init
        new_params.seqlen_offset = self.seqlen_offset
        new_params.key_value_memory_dict = self.key_value_memory_dict.copy()
        # Copy all cached adapters
        for attr_name in dir(self):
            if attr_name.startswith('_gdn_adapter_') or attr_name.startswith('_mesa_adapter_'):
                setattr(new_params, attr_name, getattr(self, attr_name))
        return new_params
    
    def expand(self, batch_size, beam_size, *last_dims):
        new_params = InferenceParams(0, 0)  # max_seqlen and max_batch_size not used after init
        new_params.seqlen_offset = self.seqlen_offset
        new_params.key_value_memory_dict = self.key_value_memory_dict.copy()
        # Copy all cached adapters
        for attr_name in dir(self):
            if attr_name.startswith('_gdn_adapter_') or attr_name.startswith('_mesa_adapter_'):
                setattr(new_params, attr_name, getattr(self, attr_name))
        return new_params
    
    def reshape(self, batch_size_times_beam_size, *last_dims):
        new_params = InferenceParams(0, 0)  # max_seqlen and max_batch_size not used after init
        new_params.seqlen_offset = self.seqlen_offset
        new_params.key_value_memory_dict = self.key_value_memory_dict.copy()
        # Copy all cached adapters
        for attr_name in dir(self):
            if attr_name.startswith('_gdn_adapter_') or attr_name.startswith('_mesa_adapter_'):
                setattr(new_params, attr_name, getattr(self, attr_name))
        return new_params
    
    def gather(self, dim, index):
        new_params = InferenceParams(0, 0)  # max_seqlen and max_batch_size not used after init
        new_params.seqlen_offset = self.seqlen_offset
        new_params.key_value_memory_dict = self.key_value_memory_dict.copy()
        # Copy all cached adapters
        for attr_name in dir(self):
            if attr_name.startswith('_gdn_adapter_') or attr_name.startswith('_mesa_adapter_'):
                setattr(new_params, attr_name, getattr(self, attr_name))
        return new_params

# ===================== Mamba Implementation =====================
# Taken from https://github.com/jxiw/M1/blob/main/mamba/hybrid_mamba_layer.py

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_inner,
        d_xb,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        repeat_kv_before_conv=True,
        conv_bias=True,
        proj_x_bias=False,
        proj_z_bias=False,
        out_proj_bias=False,
        use_fast_path=True,
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_xb = d_xb
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = d_inner if d_inner is not None else int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.repeat_kv_before_conv = repeat_kv_before_conv

        if self.repeat_kv_before_conv:
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
        else:
            self.conv1d = nn.Conv1d(
                in_channels=self.d_xb,
                out_channels=self.d_xb,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_xb,
                padding=d_conv - 1,
                **factory_kwargs,
            )

        self.activation = "silu"
        self.act = nn.SiLU()

        self.num_xb_head = self.d_xb // self.d_state
        self.num_C_head = self.d_inner // self.d_state
        self.repeat_group = self.num_C_head // self.num_xb_head

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_xb + 2 * self.d_inner + self.dt_rank, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        self.dt_proj.bias._no_reinit = True

        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=out_proj_bias, **factory_kwargs)

    def forward(self, hidden_states, inference_params=None, attention_mask=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        batch, seqlen, dim = hidden_states.shape

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out
        
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        zxbcdt = self.in_proj(hidden_states)
        z, x, B, C, dt = torch.split(
            zxbcdt, [self.d_inner, self.d_xb, self.d_xb, self.d_inner, self.dt_rank], dim=-1
        )

        x = rearrange(x, "b l d -> b d l")
        z = rearrange(z, "b l d -> b d l")

        B = rearrange(B, "b l (n_group dstate) -> b n_group l dstate", dstate=self.d_state)
        B = repeat_kv(B, self.repeat_group)  # B, n_group, L, H
        B = rearrange(B, "b n_group l dstate -> b n_group dstate l").contiguous()
        C = rearrange(C, "b l (n_group dstate) -> b n_group dstate l", dstate=self.d_state).contiguous()

        dt = self.dt_proj(dt)  # B, L, d_inner
        dt = rearrange(dt, "b l d -> b d l")  # B, d_inner, L

        if self.repeat_kv_before_conv:
            # b d l
            x = rearrange(x, "b (n_group dstate) l -> b n_group l dstate", dstate=self.d_state)
            x = repeat_kv(x, self.repeat_group)
            x = rearrange(x, "b n_group l dstate -> b (n_group dstate) l")

        # Compute short convolution
        if conv_state is not None:
            # If we just take x[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
            # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
            # Update state (B D W)
            conv_state.copy_(F.pad(x, (self.d_conv - x.shape[-1], 0)))
        if causal_conv1d_fn is None:
            x = self.act(self.conv1d(x)[..., :seqlen])
        else:
            assert self.activation in ["silu", "swish"]
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                bias=self.conv1d.bias,
                activation=self.activation,
            )

        if not self.repeat_kv_before_conv:
            x = rearrange(x, "b (n_group dstate) l -> b n_group l dstate", dstate=self.d_state)
            x = repeat_kv(x, self.repeat_group)
            x = rearrange(x, "b n_group l dstate -> b (n_group dstate) l")

        assert self.activation in ["silu", "swish"]
        y = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=ssm_state is not None,
        )
        if ssm_state is not None:
            y, last_state = y
            ssm_state.copy_(rearrange(last_state, "b (h d) n -> b h d n", h=self.num_C_head))
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)

        return out

    def step(self, hidden_states, conv_state, ssm_state, attention_mask=None):
        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time for now"

        hidden_states_input = hidden_states.squeeze(1)

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        zxbcdt = self.in_proj(hidden_states_input)
        z, x, B, C, dt = torch.split(
            zxbcdt, [self.d_inner, self.d_xb, self.d_xb, self.d_inner, self.dt_rank], dim=-1
        )

        B = rearrange(B, "b (n_group dstate) -> b n_group dstate", dstate=self.d_state)
        B = torch.repeat_interleave(B, dim=1, repeats=self.repeat_group)
        C = rearrange(C, "b (n_group dstate) -> b n_group dstate", dstate=self.d_state).contiguous()

        dt = self.dt_proj(dt)   # B, d_inner

        if self.repeat_kv_before_conv:
            x = rearrange(x, "b (n_group dstate) -> b n_group dstate", dstate=self.d_state)
            x = torch.repeat_interleave(x, dim=1, repeats=self.repeat_group)
            x = rearrange(x, "b n_group dstate -> b (n_group dstate)")

        # Conv step
        if causal_conv1d_update is None:
            # Update state (B D W)
            conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
            conv_state[:, :, -1] = x
            x = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)  # (B D)
            if self.conv1d.bias is not None:
                x = x + self.conv1d.bias
            x = self.act(x).to(dtype=dtype)
        else:
            x = causal_conv1d_update(
                x,
                conv_state,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.activation,
            )

        if not self.repeat_kv_before_conv:
            x = rearrange(x, "b (n_group dstate) -> b n_group dstate", dstate=self.d_state)
            x = torch.repeat_interleave(x, dim=1, repeats=self.repeat_group)
            x = rearrange(x, "b n_group dstate -> b (n_group dstate)")

        x = rearrange(x, "b (h d) -> b h d", h=self.num_C_head)
        dt = rearrange(dt, "b (h d) -> b h d", h=self.num_C_head)
        A = rearrange(A, "(h d) n -> h d n", h=self.num_C_head)
        D = rearrange(self.D, "(h d) -> h d", h=self.num_C_head)
        z = rearrange(z, "b (h d) -> b h d", h=self.num_C_head)
        dt_bias = rearrange(self.dt_proj.bias, "(h d) -> h d", h=self.num_C_head)

        # SSM step
        assert selective_state_update is not None
        y = selective_state_update(
            ssm_state, x, dt, A, B, C, D, z=z, dt_bias=dt_bias, dt_softplus=True
        )

        y = rearrange(y, "b h d -> b (h d)")
        out = self.out_proj(y)
        
        return out.unsqueeze(1), conv_state, ssm_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        if self.repeat_kv_before_conv:
            conv_state = torch.zeros(batch_size, self.d_inner, self.d_conv, device=device, dtype=conv_dtype)
        else:
            conv_state = torch.zeros(batch_size, self.d_xb, self.d_conv, device=device, dtype=conv_dtype)
        ssm_dtype = self.dt_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size, self.num_C_head, self.d_inner // self.num_C_head, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            batch_shape = (batch_size,)
            if self.repeat_kv_before_conv:
                conv_state = torch.zeros(
                    batch_size,
                    self.d_inner,
                    self.d_conv,
                    device=self.conv1d.weight.device,
                    dtype=self.conv1d.weight.dtype,
                )
            else:
                conv_state = torch.zeros(
                    batch_size,
                    self.d_xb,
                    self.d_conv,
                    device=self.conv1d.weight.device,
                    dtype=self.conv1d.weight.dtype,
                )
            ssm_state = torch.zeros(
                batch_size,
                self.num_C_head,
                self.d_inner // self.num_C_head,
                self.d_state,
                device=self.dt_proj.weight.device,
                dtype=self.dt_proj.weight.dtype,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]
            if initialize_states:
                conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state

class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,  # If not None, we only apply SSM on this many dimensions, the rest uses gated MLP
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        # Fused kernel and sharding options
        chunk_size=256,
        use_mem_eff_path=True,
        layer_idx=None,  # Absorb kwarg for general module
        process_group=None,
        sequence_parallel=True,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.process_group = process_group
        self.sequence_parallel = sequence_parallel
        self.world_size = 1 if process_group is None else process_group.size()
        self.local_rank = 0 if process_group is None else process_group.rank()
        self.d_inner = (self.expand * self.d_model) // self.world_size
        assert self.d_inner * self.world_size == self.expand * self.d_model
        self.headdim = headdim
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm // self.world_size
        assert ngroups % self.world_size == 0
        self.ngroups = ngroups // self.world_size
        assert self.d_ssm % self.headdim == 0
        self.nheads = self.d_ssm // self.headdim
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.dt_limit = dt_limit
        self.activation = "silu"
        self.chunk_size = chunk_size
        self.use_mem_eff_path = use_mem_eff_path
        self.layer_idx = layer_idx

        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        if self.process_group is None:
            self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)
        else:
            self.in_proj = ColumnParallelLinear(self.d_model, d_in_proj * self.world_size, bias=bias,
                                                process_group=self.process_group, sequence_parallel=self.sequence_parallel,
                                                **factory_kwargs)

        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        self.act = nn.SiLU()

        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=dtype)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_ssm if self.D_has_hdim else self.nheads, device=device))
        self.D._no_weight_decay = True

        if self.rmsnorm:
            assert RMSNormGated is not None
            self.norm = RMSNormGated(self.d_ssm, eps=1e-5, norm_before_gate=self.norm_before_gate,
                                     group_size=self.d_ssm // ngroups, **factory_kwargs)

        if self.process_group is None:
            self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        else:
            self.out_proj = RowParallelLinear(self.d_inner * self.world_size, self.d_model, bias=bias,
                                              process_group=self.process_group, sequence_parallel=self.sequence_parallel,
                                              **factory_kwargs)

    def forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        """
        u: (batch, seqlen, hidden_dim) if seqlen=None.
            If seqlen is not None, u is (batch * seqlen, hidden_dim). This is so that when we
            split u during sequence parallel, we split the batch * seqlen dimension
            (in case batch is small).
        Returns: same shape as u
        """
        seqlen_og = seqlen
        if seqlen is None:
            batch, seqlen, dim = u.shape
        else:
            batch_seqlen, dim = u.shape
            batch = batch_seqlen // seqlen

        conv_state, ssm_state = None, None
        if inference_params is not None:
            inference_batch = cu_seqlens.shape[0] - 1 if cu_seqlens is not None else batch
            conv_state, ssm_state = self._get_states_from_cache(inference_params, inference_batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(u, conv_state, ssm_state)
                return out

        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj) or (B * L, d_in_proj)
        if seqlen_og is not None:
            zxbcdt = rearrange(zxbcdt, "(b l) d -> b l d", l=seqlen)
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        A = -torch.exp(self.A_log.float())  # (nheads) or (d_inner, d_state)
        dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)
        if self.use_mem_eff_path and inference_params is None:
            out = mamba_split_conv1d_scan_combined(
                zxbcdt,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.dt_bias,
                A,
                D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
                chunk_size=self.chunk_size,
                seq_idx=seq_idx,
                activation=self.activation,
                rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
                rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
                outproj_weight=self.out_proj.weight,
                outproj_bias=self.out_proj.bias,
                headdim=None if self.D_has_hdim else self.headdim,
                ngroups=self.ngroups,
                norm_before_gate=self.norm_before_gate,
                **dt_limit_kwargs,
            )
            if seqlen_og is not None:
                out = rearrange(out, "b l d -> (b l) d")
            if self.process_group is not None:
                reduce_fn = reduce_scatter if self.sequence_parallel else all_reduce
                out = reduce_fn(out, self.process_group)
        else:
            d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
            z0, x0, z, xBC, dt = torch.split(
                zxbcdt,
                [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
                dim=-1
            )
            if conv_state is not None:
                if cu_seqlens is None:
                    # If we just take xBC[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
                    # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
                    xBC_t = rearrange(xBC, "b l d -> b d l")
                    conv_state.copy_(F.pad(xBC_t, (self.d_conv - xBC_t.shape[-1], 0)))  # Update state (B D W)
                else:
                    assert causal_conv1d_varlen_states is not None, "varlen inference requires causal_conv1d package"
                    assert batch == 1, "varlen inference only supports batch dimension 1"
                    conv_varlen_states = causal_conv1d_varlen_states(
                        xBC.squeeze(0), cu_seqlens, state_len=conv_state.shape[-1]
                    )
                    conv_state.copy_(conv_varlen_states)
            assert self.activation in ["silu", "swish"]
            if causal_conv1d_fn is None or self.activation not in ["silu", "swish"]:
                assert seq_idx is None, "varlen conv1d requires the causal_conv1d package"
                xBC = self.act(
                    self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :-(self.d_conv - 1)]
                )  # (B, L, self.d_ssm + 2 * ngroups * d_state)
            else:
                xBC = causal_conv1d_fn(
                    xBC.transpose(1, 2),
                    rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=seq_idx,
                ).transpose(1, 2)
            x, B, C = torch.split(xBC, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
            y = mamba_chunk_scan_combined(
                rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
                dt,
                A,
                rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
                rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
                chunk_size=self.chunk_size,
                D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
                z=rearrange(z, "b l (h p) -> b l h p", p=self.headdim) if not self.rmsnorm else None,
                dt_bias=self.dt_bias,
                dt_softplus=True,
                seq_idx=seq_idx,
                cu_seqlens=cu_seqlens,
                **dt_limit_kwargs,
                return_final_states=ssm_state is not None,
                return_varlen_states=cu_seqlens is not None and inference_params is not None,
            )
            if ssm_state is not None:
                y, last_state, *rest = y
                if cu_seqlens is None:
                    ssm_state.copy_(last_state)
                else:
                    varlen_states = rest[0]
                    ssm_state.copy_(varlen_states)
            y = rearrange(y, "b l h p -> b l (h p)")
            if self.rmsnorm:
                y = self.norm(y, z)
            if d_mlp > 0:
                y = torch.cat([F.silu(z0) * x0, y], dim=-1)
            if seqlen_og is not None:
                y = rearrange(y, "b l d -> (b l) d")
            out = self.out_proj(y)
        return out

    def step(self, hidden_states, conv_state, ssm_state):
        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time for now"
        zxbcdt = self.in_proj(hidden_states.squeeze(1))  # (B 2D)
        d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        z0, x0, z, xBC, dt = torch.split(
            zxbcdt,
            [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1
        )

        # Conv step
        if causal_conv1d_update is None:
            conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))  # Update state (B D W)
            conv_state[:, :, -1] = xBC
            xBC = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)  # (B D)
            if self.conv1d.bias is not None:
                xBC = xBC + self.conv1d.bias
            xBC = self.act(xBC).to(dtype=dtype)
        else:
            xBC = causal_conv1d_update(
                xBC,
                conv_state,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.activation,
            )

        x, B, C = torch.split(xBC, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        A = -torch.exp(self.A_log.float())  # (nheads,)

        # SSM step
        if selective_state_update is None:
            assert self.ngroups == 1, "Only support ngroups=1 for this inference code path"
            # Discretize A and B
            dt = F.softplus(dt + self.dt_bias.to(dtype=dt.dtype))  # (batch, nheads)
            dA = torch.exp(dt * A)  # (batch, nheads)
            x = rearrange(x, "b (h p) -> b h p", p=self.headdim)
            dBx = torch.einsum("bh,bn,bhp->bhpn", dt, B, x)
            ssm_state.copy_(ssm_state * rearrange(dA, "b h -> b h 1 1") + dBx)
            y = torch.einsum("bhpn,bn->bhp", ssm_state.to(dtype), C)
            y = y + rearrange(self.D.to(dtype), "h -> h 1") * x
            y = rearrange(y, "b h p -> b (h p)")
            if not self.rmsnorm:
                y = y * self.act(z)  # (B D)
        else:
            A = repeat(A, "h -> h p n", p=self.headdim, n=self.d_state).to(dtype=torch.float32)
            dt = repeat(dt, "b h -> b h p", p=self.headdim)
            dt_bias = repeat(self.dt_bias, "h -> h p", p=self.headdim)
            D = repeat(self.D, "h -> h p", p=self.headdim)
            B = rearrange(B, "b (g n) -> b g n", g=self.ngroups)
            C = rearrange(C, "b (g n) -> b g n", g=self.ngroups)
            x_reshaped = rearrange(x, "b (h p) -> b h p", p=self.headdim)
            if not self.rmsnorm:
                z = rearrange(z, "b (h p) -> b h p", p=self.headdim)
            y = selective_state_update(
                ssm_state, x_reshaped, dt, A, B, C, D, z=z if not self.rmsnorm else None,
                dt_bias=dt_bias, dt_softplus=True
            )
            y = rearrange(y, "b h p -> b (h p)")
        if self.rmsnorm:
            y = self.norm(y, z)
        if d_mlp > 0:
            y = torch.cat([F.silu(z0) * x0, y], dim=-1)
        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.d_conv, self.conv1d.weight.shape[0], device=device, dtype=conv_dtype
        ).transpose(1, 2)
        ssm_dtype = self.in_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            batch_shape = (batch_size,)
            conv_state = torch.zeros(
                batch_size,
                self.d_conv,
                self.conv1d.weight.shape[0],
                device=self.conv1d.weight.device,
                dtype=self.conv1d.weight.dtype,
            ).transpose(1, 2)
            ssm_state = torch.zeros(
                batch_size,
                self.nheads,
                self.headdim,
                self.d_state,
                device=self.in_proj.weight.device,
                dtype=self.in_proj.weight.dtype,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]
            # TODO: What if batch size changes between generation, and we reuse the same states?
            if initialize_states:
                conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state

class OLMoMambaBlock(nn.Module):
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.hidden_size = int(
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        
        # Calculate d_inner first, ensuring it's always an integer
        d_inner = getattr(config.mamba, 'd_inner', None)
        if d_inner is None:
            d_inner = int(config.mamba.expand * config.d_model)
        
        # Calculate d_xb, with a default based on d_inner
        d_xb = getattr(config.mamba, 'd_xb', None)
        if d_xb is None:
            d_xb = d_inner // config.mamba.expand
        
        self.mamba = Mamba(
            d_model=config.d_model,
            d_inner=d_inner,
            d_xb=d_xb,
            d_state=config.mamba.d_state,
            d_conv=config.mamba.d_conv,
            expand=config.mamba.expand,
            dt_rank=config.mamba.dt_rank,
            layer_idx=layer_id,
            device=config.init_device,
            dtype=torch.float32,
        )
        
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0
        
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size), config.d_model, bias=config.include_bias, device=config.init_device
        )
        
        self.dropout = Dropout(config.residual_dropout)
        
        self._activation_checkpoint_fn = None

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def reset_parameters(self):
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        
        # Initialize FF projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (self.config.d_model ** 0.5)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        init_normal(self.ff_proj, std, cutoff_factor)
        init_normal(self.ff_out, std, cutoff_factor)

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache for Mamba layer."""
        # Create inference params container
        inference_params = InferenceParams(max_seqlen, batch_size)
        
        # Allocate mamba cache
        mamba_cache = self.mamba.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
        
        # Store the cache in the format expected by the mamba layer
        inference_params.key_value_memory_dict[self.layer_id] = mamba_cache
        
        # Return inference params directly - this will be handled by the model's cache flattening
        return inference_params

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        
        # Handle inference params for caching
        inference_params = None
        if use_cache and layer_past is not None:
            # layer_past should be the InferenceParams object
            inference_params = layer_past
            
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        if self._activation_checkpoint_fn is not None:
            mamba_out = self._activation_checkpoint_fn(self.mamba, h, inference_params=inference_params)
        else:
            mamba_out = self.mamba(h, inference_params=inference_params)

        if isinstance(mamba_out, tuple):
            mamba_out = mamba_out[0]

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                mamba_out = self._activation_checkpoint_fn(self.attn_norm, mamba_out)
            else:
                mamba_out = self.attn_norm(mamba_out)

        x = x + self.dropout(mamba_out)

        og_x = x

        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.ff_proj(x)

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = self.ff_out(x)

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.dropout(x)
        x = og_x + x

        # Return cache in the expected format
        present = inference_params if use_cache else None
        return x, present

class OLMoMamba2Block(nn.Module):
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.hidden_size = int(
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        
        self.mamba2 = Mamba2(
            d_model=config.d_model,
            d_state=getattr(config.mamba2, 'd_state', 128),
            d_conv=getattr(config.mamba2, 'd_conv', 4),
            expand=getattr(config.mamba2, 'expand', 2),
            headdim=getattr(config.mamba2, 'headdim', 64),
            d_ssm=getattr(config.mamba2, 'd_ssm', None),
            ngroups=getattr(config.mamba2, 'ngroups', 1),
            A_init_range=getattr(config.mamba2, 'A_init_range', (1, 16)),
            D_has_hdim=getattr(config.mamba2, 'D_has_hdim', False),
            rmsnorm=getattr(config.mamba2, 'rmsnorm', True),
            norm_before_gate=getattr(config.mamba2, 'norm_before_gate', False),
            dt_min=getattr(config.mamba2, 'dt_min', 0.001),
            dt_max=getattr(config.mamba2, 'dt_max', 0.1),
            dt_init_floor=getattr(config.mamba2, 'dt_init_floor', 1e-4),
            dt_limit=getattr(config.mamba2, 'dt_limit', (0.0, float("inf"))),
            conv_init=getattr(config.mamba2, 'conv_init', None),
            chunk_size=getattr(config.mamba2, 'chunk_size', 256),
            use_mem_eff_path=getattr(config.mamba2, 'use_mem_eff_path', True),
            layer_idx=layer_id,
            device=config.init_device,
            dtype=torch.float32,
        )
        
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0
        
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size), config.d_model, bias=config.include_bias, device=config.init_device
        )
        
        self.dropout = Dropout(config.residual_dropout)
        
        self._activation_checkpoint_fn = None

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def reset_parameters(self):
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        
        # Initialize FF projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (self.config.d_model ** 0.5)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        init_normal(self.ff_proj, std, cutoff_factor)
        init_normal(self.ff_out, std, cutoff_factor)

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache for Mamba2 layer."""
        # Create inference params container
        inference_params = InferenceParams(max_seqlen, batch_size)
        
        # Allocate mamba2 cache
        mamba2_cache = self.mamba2.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
        
        # Store the cache in the format expected by the mamba2 layer
        inference_params.key_value_memory_dict[self.layer_id] = mamba2_cache
        
        # Return inference params directly - this will be handled by the model's cache flattening
        return inference_params

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        
        # Handle inference params for caching
        inference_params = None
        if use_cache and layer_past is not None:
            # layer_past should be the InferenceParams object
            inference_params = layer_past
            
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        if self._activation_checkpoint_fn is not None:
            mamba2_out = self._activation_checkpoint_fn(self.mamba2, h, seqlen=max_doc_len, cu_seqlens=cu_doc_lens, inference_params=inference_params)
        else:
            mamba2_out = self.mamba2(h, seqlen=max_doc_len, cu_seqlens=cu_doc_lens, inference_params=inference_params)

        if isinstance(mamba2_out, tuple):
            mamba2_out = mamba2_out[0]

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                mamba2_out = self._activation_checkpoint_fn(self.attn_norm, mamba2_out)
            else:
                mamba2_out = self.attn_norm(mamba2_out)

        x = x + self.dropout(mamba2_out)

        og_x = x

        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.ff_proj(x)

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = self.ff_out(x)

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.dropout(x)
        x = og_x + x

        # Return cache in the expected format
        present = inference_params if use_cache else None
        return x, present

class OLMoGDNBlock(nn.Module):
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        
        # Create GDN directly instead of using GDNDecoderLayer wrapper
        head_dim = config.d_model // config.n_heads
        
        self.gdn = GatedDeltaNet(
            hidden_size=config.d_model,
            expand_v=config.gdn.expand_v,
            expand_k=config.gdn.expand_k,
            head_dim=head_dim,
            num_heads=config.n_heads,
            num_kv_heads=config.effective_n_kv_heads,
            use_gate=config.gdn.use_gate,
            use_constant_beta=config.gdn.use_constant_beta,
            use_constant_delta=config.gdn.use_constant_delta,
            disable_beta=config.gdn.disable_beta,
            disable_decay=config.gdn.disable_decay,
            use_short_conv=config.gdn.use_short_conv,
            conv_size=config.gdn.conv_size,
            conv_bias=config.gdn.conv_bias,
            layer_idx=layer_id,
            norm_eps=config.layer_norm_eps,
            use_qk_norm=config.gdn.use_qk_norm,
            mode="chunk",
        )
        
        # Layer norms
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        # MLP layers
        self.hidden_size = int(
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0
        
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size), config.d_model, bias=config.include_bias, device=config.init_device
        )
        
        self.dropout = Dropout(config.residual_dropout)
        self._activation_checkpoint_fn = None

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def reset_parameters(self):
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        
        # Initialize FF projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (self.config.d_model ** 0.5)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        init_normal(self.ff_proj, std, cutoff_factor)
        init_normal(self.ff_out, std, cutoff_factor)


    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        params = InferenceParams(max_seqlen, batch_size)
        
        # Initialize cache with proper structure for GatedDeltaNet
        cache = Cache(seen_tokens=0)
        
        # GatedDeltaNet expects cache[layer_idx] to return a valid state dict
        # Pre-populate cache.states up to our layer_idx with None entries
        for i in range(self.layer_id + 1):
            if i == self.layer_id:
                # Initialize our layer's state structure
                cache.update(
                    recurrent_state=None,
                    conv_state=None,
                    layer_idx=i,
                    offset=0
                )
            else:
                # Placeholder entries for other layers
                cache.states.append(None)
                
        params.key_value_memory_dict[self.layer_id] = cache
        return params

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[InferenceParams] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # Get GDN cache for this layer
        gdn_cache = None
        if use_cache and layer_past is not None:
            gdn_cache = layer_past.key_value_memory_dict.get(self.layer_id)

        # Attention computation
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        # GDN forward pass
        if self._activation_checkpoint_fn is not None:
            gdn_out, _, updated_cache = self._activation_checkpoint_fn(
                self.gdn, h, past_key_values=gdn_cache, use_cache=use_cache
            )
        else:
            gdn_out, _, updated_cache = self.gdn(h, past_key_values=gdn_cache, use_cache=use_cache)
            
        # Update cache
        if use_cache and layer_past is not None and updated_cache is not None:
            layer_past.key_value_memory_dict[self.layer_id] = updated_cache

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                gdn_out = self._activation_checkpoint_fn(self.attn_norm, gdn_out)
            else:
                gdn_out = self.attn_norm(gdn_out)

        x = x + self.dropout(gdn_out)

        # MLP computation
        og_x = x

        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.ff_proj(x)

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = self.ff_out(x)

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.dropout(x)
        x = og_x + x

        present = layer_past if use_cache else None
        return x, present

class OLMoGLABlock(nn.Module):
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        
        # Create GLA directly from flash-linear-attention
        self.gla = GatedLinearAttention(
            mode="chunk",
            hidden_size=config.d_model,
            expand_k=config.gla.expand_k,
            expand_v=config.gla.expand_v,
            num_heads=config.n_heads,
            num_kv_heads=config.effective_n_kv_heads,
            feature_map=config.gla.feature_map,
            use_short_conv=config.gla.use_short_conv,
            conv_size=config.gla.conv_size,
            conv_bias=config.gla.conv_bias,
            use_output_gate=config.gla.use_output_gate,
            gate_fn=config.gla.gate_fn,
            elementwise_affine=True,
            norm_eps=config.layer_norm_eps,
            gate_logit_normalizer=config.gla.gate_logit_normalizer,
            gate_low_rank_dim=config.gla.gate_low_rank_dim,
            clamp_min=config.gla.clamp_min,
            fuse_norm=config.gla.fuse_norm,
            layer_idx=layer_id,
        )
        
        # Layer norms
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        # MLP layers
        self.hidden_size = int(
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0
        
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size), config.d_model, bias=config.include_bias, device=config.init_device
        )
        
        self.dropout = Dropout(config.residual_dropout)
        self._activation_checkpoint_fn = None

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def reset_parameters(self):
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        
        # Initialize FF projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (self.config.d_model ** 0.5)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        init_normal(self.ff_proj, std, cutoff_factor)
        init_normal(self.ff_out, std, cutoff_factor)

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        params = InferenceParams(max_seqlen, batch_size)
        cache = Cache(seen_tokens=0)
        cache.states.extend([None] * self.layer_id)
        cache.update(recurrent_state=None, conv_state=None, layer_idx=self.layer_id, offset=0)
        params.key_value_memory_dict[self.layer_id] = cache
        return params

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[InferenceParams] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # Get GLA cache for this layer
        gla_cache = None
        if use_cache and layer_past is not None:
            gla_cache = layer_past.key_value_memory_dict.get(self.layer_id)

        # Attention computation
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        # GLA forward pass
        if self._activation_checkpoint_fn is not None:
            gla_out, _, updated_cache = self._activation_checkpoint_fn(
                self.gla, h, past_key_values=gla_cache, use_cache=use_cache
            )
        else:
            gla_out, _, updated_cache = self.gla(h, past_key_values=gla_cache, use_cache=use_cache)
            
        # Update cache
        if use_cache and layer_past is not None and updated_cache is not None:
            layer_past.key_value_memory_dict[self.layer_id] = updated_cache

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                gla_out = self._activation_checkpoint_fn(self.attn_norm, gla_out)
            else:
                gla_out = self.attn_norm(gla_out)

        x = x + self.dropout(gla_out)

        # MLP computation
        og_x = x

        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.ff_proj(x)

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = self.ff_out(x)

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.dropout(x)
        x = og_x + x

        present = layer_past if use_cache else None
        return x, present

class OLMoGDPBlock(nn.Module):
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        
        head_dim = config.d_model // config.n_heads

        # Create GLA directly from flash-linear-attention
        self.gdp = GatedDeltaProduct(
            mode="chunk",
            hidden_size=config.d_model,
            expand_v=config.gdp.expand_v,
            head_dim=head_dim,
            num_heads=config.n_heads,
            num_v_heads=config.effective_n_kv_heads,
            use_short_conv=config.gdp.use_short_conv,
            conv_size=config.gdp.conv_size,
            conv_bias=config.gdp.conv_bias,
            norm_eps=config.layer_norm_eps,
            use_forget_gate=config.gdp.use_forget_gate,
            allow_neg_eigval=config.gdp.allow_neg_eigval,
            num_householder=config.gdp.num_householder,
            layer_idx=layer_id,
        )
        
        # Layer norms
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        # MLP layers
        self.hidden_size = int(
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0
        
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size), config.d_model, bias=config.include_bias, device=config.init_device
        )
        
        self.dropout = Dropout(config.residual_dropout)
        self._activation_checkpoint_fn = None

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def reset_parameters(self):
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        
        # Initialize FF projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (self.config.d_model ** 0.5)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        init_normal(self.ff_proj, std, cutoff_factor)
        init_normal(self.ff_out, std, cutoff_factor)

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        params = InferenceParams(max_seqlen, batch_size)
        
        cache = Cache(seen_tokens=0)
        
        for i in range(self.layer_id + 1):
            if i == self.layer_id:
                cache.update(
                    recurrent_state=None,
                    conv_state=None,
                    layer_idx=i,
                    offset=0
                )
            else:
                cache.states.append(None)
                
        params.key_value_memory_dict[self.layer_id] = cache
        return params

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[InferenceParams] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # Get GDP cache for this layer
        gdp_cache = None
        if use_cache and layer_past is not None:
            gdp_cache = layer_past.key_value_memory_dict.get(self.layer_id)

        # Attention computation
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        # GDP forward pass
        if self._activation_checkpoint_fn is not None:
            gdp_out, _, updated_cache = self._activation_checkpoint_fn(
                self.gdp, h, past_key_values=gdp_cache, use_cache=use_cache
            )
        else:
            gdp_out, _, updated_cache = self.gdp(h, past_key_values=gdp_cache, use_cache=use_cache)
            
        # Update cache
        if use_cache and layer_past is not None and updated_cache is not None:
            layer_past.key_value_memory_dict[self.layer_id] = updated_cache

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                gdp_out = self._activation_checkpoint_fn(self.attn_norm, gdp_out)
            else:
                gdp_out = self.attn_norm(gdp_out)

        x = x + self.dropout(gdp_out)

        # MLP computation
        og_x = x

        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.ff_proj(x)

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = self.ff_out(x)

        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(self.ff_norm, x)
            else:
                x = self.ff_norm(x)

        x = self.dropout(x)
        x = og_x + x

        present = layer_past if use_cache else None
        return x, present

class OLMoSlidingWindowBlock(nn.Module):
    """OLMo block with sliding window attention. Inherits structure from OLMoBlock but adds sliding window support."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.hidden_size = (
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        self.__cache = cache
        assert config.d_model % config.n_heads == 0

        self._activation_checkpoint_fn: Optional[Callable] = None
        
        # Dropout
        self.dropout = Dropout(config.residual_dropout)

        # Layer norms (same as OLMoBlock)
        from .model import LayerNormBase
        self.k_norm: Optional[LayerNormBase] = None
        self.q_norm: Optional[LayerNormBase] = None
        if config.attention_layer_norm:
            assert config.effective_n_kv_heads is not None
            self.k_norm = LayerNormBase.build(
                config,
                size=(config.d_model // config.n_heads) * config.effective_n_kv_heads,
                elementwise_affine=config.attention_layer_norm_with_affine,
            )
            self.q_norm = LayerNormBase.build(config, elementwise_affine=config.attention_layer_norm_with_affine)

        # Block layer norms
        self.attn_norm = LayerNorm.build(config)
        self.ff_norm = LayerNorm.build(config)

        if config.clip_qkv is not None:
            assert config.clip_qkv > 0

        # Activation function
        self.act = Activation.build(config)
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0

        # Projections (same as OLMoBlock)
        self.att_proj = nn.Linear(
            config.d_model, config.d_model + 2 * config.effective_n_kv_heads * (config.d_model // config.n_heads),
            bias=config.include_bias, device=config.init_device
        )
        self.attn_out = nn.Linear(
            config.d_model, config.d_model, bias=config.include_bias, device=config.init_device
        )
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size),
            config.d_model,
            bias=config.include_bias,
            device=config.init_device,
        )
        self.ff_out._is_residual = True

        # Rotary embeddings (same as OLMoBlock)
        if self.config.rope:
            from .model import RotaryEmbedding
            self.rotary_emb = RotaryEmbedding(config, self.__cache)

        # Flash attention setup (same as OLMoBlock)
        self.flash_attn_func = None
        self.flash_attn_varlen_func = None
        if config.flash_attention:
            try:
                from flash_attn import flash_attn_func, flash_attn_varlen_func
                self.flash_attn_func = flash_attn_func
                self.flash_attn_varlen_func = flash_attn_varlen_func
            except ModuleNotFoundError:
                pass

    def reset_parameters(self):
        if self.k_norm is not None:
            self.k_norm.reset_parameters()
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()

        # Same logic as OLMoBlock
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / (math.sqrt(2 * self.config.d_model * (self.layer_id + 1)))
            cutoff_factor = self.config.init_cutoff_factor or 3.0

        from .model import init_normal
        init_normal(self.attn_out, std=std, init_cutoff_factor=cutoff_factor)
        init_normal(self.ff_out, std=std, init_cutoff_factor=cutoff_factor)

    def set_activation_checkpointing(self, strategy, checkpoint_func=None):
        from .model import activation_checkpoint_function
        self._activation_checkpoint_fn = activation_checkpoint_function(self.config) if checkpoint_func is None else checkpoint_func

    def _cast_attn_bias(self, bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Same as OLMoBlock._cast_attn_bias"""
        target_dtype = dtype if bias.dtype != dtype else None
        if target_dtype is not None:
            if target_dtype in (torch.float16, torch.bfloat16):
                bias = torch.where(bias != float("-inf"), bias, torch.finfo(target_dtype).min)
            bias = bias.to(dtype=target_dtype)
        return bias

    def _scaled_dot_product_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sliding window version of OLMoBlock._scaled_dot_product_attention"""
        
        window_size = self.config.sliding_window.window_size

        if max_doc_len is not None and cu_doc_lens is not None:
            assert self.flash_attn_varlen_func is not None, "flash-attn is required for document masking"
            assert attn_mask is None, "attn-mask is currently not supported with document masking"
            B, T, D = q.size(0), q.size(2), q.size(3)
            r = self.flash_attn_varlen_func(
                q.transpose(1, 2).view(B * T, -1, D),
                k.transpose(1, 2).view(B * T, -1, D),
                v.transpose(1, 2).view(B * T, -1, D),
                cu_doc_lens,
                cu_doc_lens,
                max_doc_len,
                max_doc_len,
                dropout_p=dropout_p,
                causal=is_causal,
                window_size=(window_size, window_size),
            )
            return r.view(B, T, -1, D).transpose(1, 2)

        elif self.flash_attn_func is not None and attn_mask is None:
            r = self.flash_attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), 
                dropout_p=dropout_p, 
                causal=is_causal,
                window_size=(window_size, window_size),
            )
            return r.transpose(1, 2)
        
        else:
            # Handle GQA (same as OLMoBlock)
            assert k.size(1) == v.size(1)
            num_kv_heads = k.size(1)
            num_q_heads = q.size(1)
            if num_q_heads != num_kv_heads:
                assert num_q_heads % num_kv_heads == 0
                k = k.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)
                v = v.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)

            # Create sliding window mask
            seq_len_q, seq_len_k = q.size(-2), k.size(-2)
            q_indices = torch.arange(seq_len_q, device=q.device).view(-1, 1)
            k_indices = torch.arange(seq_len_k, device=q.device).view(1, -1)
            sliding_mask = (q_indices - k_indices) <= window_size
            
            if is_causal and attn_mask is None:
                causal_mask = torch.triu(torch.ones(seq_len_q, seq_len_k, device=q.device), diagonal=1) == 0
                mask = sliding_mask & causal_mask
                attn_mask = torch.where(mask, 0.0, float('-inf')).to(q.dtype)
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
                is_causal = False
            elif attn_mask is not None:
                sliding_bias = torch.where(sliding_mask, 0.0, float('-inf')).to(q.dtype)
                sliding_bias = sliding_bias.unsqueeze(0).unsqueeze(0)
                attn_mask = attn_mask + sliding_bias

            return F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
            )

    def attention(self, q, k, v, attention_bias=None, layer_past=None, use_cache=False, max_doc_len=None, cu_doc_lens=None):
        """Same as OLMoBlock.attention but uses sliding window _scaled_dot_product_attention"""
        B, T, C = q.size()
        dtype = k.dtype

        # Layer norm (same as OLMoBlock)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q).to(dtype=dtype)
            k = self.k_norm(k).to(dtype=dtype)

        # Reshape (same as OLMoBlock)
        q = q.view(B, T, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
        k = k.view(B, T, self.config.effective_n_kv_heads, C // self.config.n_heads).transpose(1, 2)
        v = v.view(B, T, self.config.effective_n_kv_heads, C // self.config.n_heads).transpose(1, 2)

        # Cache handling (same as OLMoBlock)
        if layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat((past_key, k), dim=-2)
            v = torch.cat((past_value, v), dim=-2)

        present = (k, v) if use_cache else None
        query_len, key_len = q.shape[-2], k.shape[-2]

        # Rotary embeddings (same as OLMoBlock)
        if self.config.rope:
            q, k = self.rotary_emb(q, k)

        # Attention bias handling (same as OLMoBlock)
        if attention_bias is not None:
            attention_bias = self._cast_attn_bias(
                attention_bias[:, :, key_len - query_len : key_len, :key_len], dtype
            )

        # Apply sliding window attention
        att = self._scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_bias,
            dropout_p=0.0 if not self.training else self.config.attention_dropout,
            is_causal=attention_bias is None,
            max_doc_len=max_doc_len,
            cu_doc_lens=cu_doc_lens,
        )

        # Output projection (same as OLMoBlock)
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        return self.attn_out(att), present

    def forward(self, x, attention_bias=None, layer_past=None, use_cache=False, max_doc_len=None, cu_doc_lens=None):
        """Same structure as OLMoSequentialBlock.forward"""
        
        # Attention
        if not self.config.norm_after:
            h = self.attn_norm(x)
        else:
            h = x

        # QKV projection
        qkv = self.att_proj(h)
        if self.config.n_heads == self.config.effective_n_kv_heads:
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            head_dim = self.config.d_model // self.config.n_heads
            kv_dim = self.config.effective_n_kv_heads * head_dim
            q = qkv[..., :self.config.d_model]
            k = qkv[..., self.config.d_model:self.config.d_model + kv_dim]  
            v = qkv[..., self.config.d_model + kv_dim:]

        # Apply attention
        attn_out, present = self.attention(q, k, v, attention_bias, layer_past, use_cache, max_doc_len, cu_doc_lens)
        
        if self.config.norm_after:
            attn_out = self.attn_norm(attn_out)
        
        x = x + self.dropout(attn_out)

        # Feed forward
        og_x = x
        if not self.config.norm_after:
            x = self.ff_norm(x)
        x = self.ff_proj(x)
        x = self.act(x)
        x = self.ff_out(x)
        if self.config.norm_after:
            x = self.ff_norm(x)
        x = og_x + self.dropout(x)

        return x, present
