import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from einops import rearrange, repeat
import math

from .model import LayerNorm, Dropout, Activation, OLMoBlock
from .config import ModelConfig
from .hybrid_blocks import Mamba, InferenceParams

from fla.layers.gated_deltanet import GatedDeltaNet
from fla.layers.gla import GatedLinearAttention
from fla.layers.mesa_net import MesaNet
from fla.models.utils import Cache

# ===================== Parallel Hybrid Blocks =====================

class OLMoParallelHybridBaseBlock(OLMoBlock):
    """Base class for OLMo blocks that combine attention with alternative mechanisms in parallel."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache, alternative_type: str):
        # Initialize as OLMoBlock to get standard attention functionality
        super().__init__(layer_id, config, cache)
        self.alternative_type = alternative_type
        
        # Get hybrid config based on alternative type
        hybrid_config = getattr(config, alternative_type).parallel_hybrid
        if hybrid_config is None or not hybrid_config.enabled:
            raise ValueError(f"ParallelHybridBlock at layer {layer_id} requires parallel_hybrid config to be enabled")
        
        self.num_attn_heads = hybrid_config.num_attn_heads
        assert self.num_attn_heads <= config.n_heads, f"num_attn_heads ({self.num_attn_heads}) must be <= n_heads ({config.n_heads})"
        
        # Calculate dimension splits based on num_attn_heads
        self.head_dim = config.d_model // config.n_heads
        self.attn_dim = self.num_attn_heads * self.head_dim
        self.alt_dim = config.d_model - self.attn_dim

        # Layer norms (match Sequential block behavior)
        self.attn_norm = LayerNorm.build(config, size=config.d_model)
        self.ff_norm = LayerNorm.build(config, size=config.d_model)
        
        # Attention input projection matching standard transformer (q, k, v)
        self.fused_dims = (
            config.d_model,
            (config.effective_n_kv_heads or config.n_heads) * self.head_dim,
            (config.effective_n_kv_heads or config.n_heads) * self.head_dim,
        )
        self.att_proj = nn.Linear(
            config.d_model, sum(self.fused_dims), bias=config.include_bias, device=config.init_device
        )
        
        # Feed-forward input projection
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        )
        
        # Calculate KV heads to maintain same ratio as original (for indexing)
        kv_head_ratio = config.effective_n_kv_heads / config.n_heads
        self.num_kv_heads = max(1, int(self.num_attn_heads * kv_head_ratio))
        
        # Alternative component input/output projections
        if self.alt_dim > 0:
            self.alt_input_proj = nn.Linear(config.d_model, self.alt_dim, bias=False, device=config.init_device)
            self.alt_output_proj = nn.Linear(self.alt_dim, self.alt_dim, bias=False, device=config.init_device)
        
        # Combination layer to merge attention and alternative outputs
        self.combination_proj = nn.Linear(self.attn_dim + self.alt_dim, config.d_model, bias=config.include_bias, device=config.init_device)

    def reset_parameters(self):
        # Call parent reset_parameters for inherited components
        super().reset_parameters()
        
        # Initialize our custom projections
        if self.config.init_fn.name == "normal":
            std = self.config.init_std
            cutoff_factor = self.config.init_cutoff_factor
        else:
            std = 1 / math.sqrt(self.config.d_model)
            cutoff_factor = self.config.init_cutoff_factor or 3.0
            
        from .model import init_normal
        # Initialize attention and FF projections
        init_normal(self.att_proj, std, cutoff_factor)
        init_normal(self.ff_proj, std, cutoff_factor)
        # Initialize alternative projections  
        if self.alt_dim > 0:
            init_normal(self.alt_input_proj, std, cutoff_factor)
            init_normal(self.alt_output_proj, std, cutoff_factor)
        # Initialize combination projection
        init_normal(self.combination_proj, std, cutoff_factor)

    def _attention_forward(self, x, attention_bias=None, inference_params=None):
        """Forward pass for attention component using inherited OLMoBlock attention"""
        if self.num_attn_heads == 0:
            return None, None
        
        # Get QKV matching standard transformer shapes
        qkv = self.att_proj(x)  # (B, L, d_model + 2 * (n_kv_h * head_dim))
        q, k, v = qkv.split(self.fused_dims, dim=-1)

        # Zero out query heads beyond the configured attention heads
        if self.num_attn_heads < self.config.n_heads:
            B, L, C = q.size()
            q_heads = q.view(B, L, self.config.n_heads, self.head_dim)
            q_heads[:, :, self.num_attn_heads :, :] = 0
            q = q_heads.view(B, L, C)
        
        # Extract attention cache tuple if inference_params is provided
        layer_past = None
        if inference_params is not None:
            layer_past = inference_params.key_value_memory_dict.get(f"attn_{self.layer_id}")
        
        attn_out, attn_cache = self.attention(q, k, v, attention_bias, layer_past, use_cache=inference_params is not None)
        
        # Store updated attention cache back to inference_params if needed
        if inference_params is not None and attn_cache is not None:
            inference_params.key_value_memory_dict[f"attn_{self.layer_id}"] = attn_cache
        
        # Keep only the first attn_dim features for the attention branch
        attn_out_truncated = attn_out[:, :, : self.attn_dim]
        return attn_out_truncated, attn_cache

    def _alternative_forward(self, x, inference_params=None):
        """Forward pass for alternative component - to be overridden by subclasses"""
        raise NotImplementedError("Subclasses must implement _alternative_forward")

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache - to be overridden by subclasses"""
        raise NotImplementedError("Subclasses must implement allocate_inference_cache")

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        max_doc_len: Optional[int] = None,
        cu_doc_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        
        # Normalize cache to a shared InferenceParams object
        inference_params: Optional[InferenceParams] = None
        if use_cache:
            if isinstance(layer_past, InferenceParams):
                inference_params = layer_past
            else:
                inference_params = InferenceParams(0, x.size(0))
                if layer_past is not None:
                    # Store incoming attention tuple under the attention key
                    inference_params.key_value_memory_dict[f"attn_{self.layer_id}"] = layer_past
        
        # Pre-attention norm
        if not self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                h = self._activation_checkpoint_fn(self.attn_norm, x)
            else:
                h = self.attn_norm(x)
        else:
            h = x

        # Run both components in parallel
        attn_output, attn_cache = self._attention_forward(h, attention_bias, inference_params)
        alt_output = self._alternative_forward(h, inference_params)
        
        # Combine outputs
        if attn_output is None:
            # Only alternative mechanism
            attn_output = torch.zeros(alt_output.shape[0], alt_output.shape[1], self.attn_dim, 
                                    device=alt_output.device, dtype=alt_output.dtype)
        elif alt_output is None:
            # Only attention
            alt_output = torch.zeros(attn_output.shape[0], attn_output.shape[1], self.alt_dim,
                                   device=attn_output.device, dtype=attn_output.dtype)
        
        # Concatenate and project to output dimension
        combined = torch.cat([attn_output, alt_output], dim=-1)
        combined_output = self.combination_proj(combined)

        # Post-attention norm
        if self.config.norm_after:
            if self._activation_checkpoint_fn is not None:
                combined_output = self._activation_checkpoint_fn(self.attn_norm, combined_output)
            else:
                combined_output = self.attn_norm(combined_output)

        x = x + self.dropout(combined_output)

        # MLP computation (inherited from OLMoBlock)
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

        # Return the InferenceParams so both attention and alternative caches persist
        present = inference_params if use_cache else None
        return x, present


class OLMoParallelMambaBlock(OLMoParallelHybridBaseBlock):
    """Parallel hybrid block with Mamba as the alternative mechanism."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__(layer_id, config, cache, "mamba")
        
        # Create Mamba component if needed
        if self.alt_dim > 0:
            # Calculate Mamba dimensions
            d_inner = getattr(config.mamba, 'd_inner', None)
            if d_inner is None:
                d_inner = int(config.mamba.expand * self.alt_dim)
            d_xb = getattr(config.mamba, 'd_xb', None)
            if d_xb is None:
                d_xb = d_inner // config.mamba.expand
            
            self.mamba = Mamba(
                d_model=self.alt_dim,
                d_inner=d_inner,
                d_xb=d_xb,
                d_state=config.mamba.d_state,
                d_conv=config.mamba.d_conv,
                expand=config.mamba.expand,
                layer_idx=layer_id,
                device=config.init_device,
                dtype=torch.float32,
            )

    def _alternative_forward(self, x, inference_params=None):
        """Forward pass for Mamba component"""
        if self.alt_dim == 0:
            return None
        
        # Project to alternative dimension
        x_alt = self.alt_input_proj(x)  # (B, L, alt_dim)
        
        # Ensure mamba cache exists in the shared inference params
        if inference_params is not None and self.layer_id not in inference_params.key_value_memory_dict:
            mamba_cache = self.mamba.allocate_inference_cache(x.size(0), x.size(1))
            inference_params.key_value_memory_dict[self.layer_id] = mamba_cache
        
        # Mamba forward
        mamba_out = self.mamba(x_alt, inference_params=inference_params)
        if isinstance(mamba_out, tuple):
            output = mamba_out[0]
        else:
            output = mamba_out
        
        # Project output
        output = self.alt_output_proj(output)
        return output

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache - returns tuple for compatibility with OLMoBlock"""
        if self.num_attn_heads > 0:
            # Return standard attention cache tuple
            device = next(self.parameters()).device
            dtype = dtype or next(self.parameters()).dtype
            
            # Initialize empty KV cache with expected shape (B, n_kv_h, 0, head_dim)
            k_cache = torch.zeros(batch_size, self.num_kv_heads, 0, self.head_dim, dtype=dtype, device=device)
            v_cache = torch.zeros(batch_size, self.num_kv_heads, 0, self.head_dim, dtype=dtype, device=device)
            return (k_cache, v_cache)
        else:
            # No attention component, return None
            return None


class OLMoParallelGLABlock(OLMoParallelHybridBaseBlock):
    """Parallel hybrid block with GLA as the alternative mechanism."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__(layer_id, config, cache, "gla")
        
        # Create GLA component if needed
        if self.alt_dim > 0:
            # Calculate alternative mechanism heads (remaining heads not used by attention)
            alt_heads = config.n_heads - self.num_attn_heads
            alt_kv_heads = config.effective_n_kv_heads - self.num_kv_heads
            
            self.gla = GatedLinearAttention(
                mode="chunk",
                hidden_size=self.alt_dim,
                expand_k=config.gla.expand_k,
                expand_v=config.gla.expand_v,
                num_heads=max(1, alt_heads),
                num_kv_heads=max(1, alt_kv_heads),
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

    def _alternative_forward(self, x, inference_params=None):
        """Forward pass for GLA component"""
        if self.alt_dim == 0:
            return None
        
        # Project to alternative dimension
        x_alt = self.alt_input_proj(x)  # (B, L, alt_dim)
        
        # Get/create GLA cache
        alt_cache = None
        if inference_params is not None:
            if self.layer_id not in inference_params.key_value_memory_dict:
                # Initialize GLA cache
                fla_cache = Cache(seen_tokens=0)
                for i in range(self.layer_id + 1):
                    if i == self.layer_id:
                        fla_cache.update(
                            recurrent_state=None,
                            conv_state=None,
                            layer_idx=i,
                            offset=0
                        )
                    else:
                        fla_cache.states.append(None)
                inference_params.key_value_memory_dict[self.layer_id] = fla_cache
            alt_cache = inference_params.key_value_memory_dict[self.layer_id]
        
        # GLA forward
        output, _, updated_cache = self.gla(x_alt, past_key_values=alt_cache, use_cache=inference_params is not None)
        
        # Update cache
        if inference_params is not None and updated_cache is not None:
            inference_params.key_value_memory_dict[self.layer_id] = updated_cache
        
        # Project output
        output = self.alt_output_proj(output)
        return output

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache - returns tuple for compatibility with OLMoBlock"""
        if self.num_attn_heads > 0:
            # Return standard attention cache tuple
            device = next(self.parameters()).device
            dtype = dtype or next(self.parameters()).dtype
            
            # Initialize empty KV cache
            k_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            v_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            return (k_cache, v_cache)
        else:
            # No attention component, return None
            return None


class OLMoParallelGDNBlock(OLMoParallelHybridBaseBlock):
    """Parallel hybrid block with GDN as the alternative mechanism."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__(layer_id, config, cache, "gdn")
        
        # Create GDN component if needed
        if self.alt_dim > 0:
            # Calculate alternative mechanism heads (remaining heads not used by attention)
            alt_heads = config.n_heads - self.num_attn_heads
            alt_kv_heads = config.effective_n_kv_heads - self.num_kv_heads
            
            self.gdn = GatedDeltaNet(
                hidden_size=self.alt_dim,
                expand_v=config.gdn.expand_v,
                expand_k=config.gdn.expand_k,
                head_dim=self.alt_dim // max(1, alt_heads),
                num_heads=max(1, alt_heads),
                num_kv_heads=max(1, alt_kv_heads),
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

    def _alternative_forward(self, x, inference_params=None):
        """Forward pass for GDN component"""
        if self.alt_dim == 0:
            return None
        
        # Project to alternative dimension
        x_alt = self.alt_input_proj(x)  # (B, L, alt_dim)
        
        # Get/create GDN cache
        alt_cache = None
        if inference_params is not None:
            if self.layer_id not in inference_params.key_value_memory_dict:
                # Initialize GDN cache
                fla_cache = Cache(seen_tokens=0)
                for i in range(self.layer_id + 1):
                    if i == self.layer_id:
                        fla_cache.update(
                            recurrent_state=None,
                            conv_state=None,
                            layer_idx=i,
                            offset=0
                        )
                    else:
                        fla_cache.states.append(None)
                inference_params.key_value_memory_dict[self.layer_id] = fla_cache
            alt_cache = inference_params.key_value_memory_dict[self.layer_id]
        
        # GDN forward
        output, _, updated_cache = self.gdn(x_alt, past_key_values=alt_cache, use_cache=inference_params is not None)
        
        # Update cache
        if inference_params is not None and updated_cache is not None:
            inference_params.key_value_memory_dict[self.layer_id] = updated_cache
        
        # Project output
        output = self.alt_output_proj(output)
        return output

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache - returns tuple for compatibility with OLMoBlock"""
        if self.num_attn_heads > 0:
            # Return standard attention cache tuple
            device = next(self.parameters()).device
            dtype = dtype or next(self.parameters()).dtype
            
            # Initialize empty KV cache
            k_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            v_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            return (k_cache, v_cache)
        else:
            # No attention component, return None
            return None


class OLMoParallelMesaBlock(OLMoParallelHybridBaseBlock):
    """Parallel hybrid block with Mesa as the alternative mechanism."""
    
    def __init__(self, layer_id: int, config: ModelConfig, cache):
        super().__init__(layer_id, config, cache, "mesa")
        
        # Create Mesa component if needed
        if self.alt_dim > 0:
            # Calculate alternative mechanism heads (remaining heads not used by attention)
            alt_heads = config.n_heads - self.num_attn_heads
            alt_kv_heads = config.effective_n_kv_heads - self.num_kv_heads
            
            self.mesa = MesaNet(
                hidden_size=self.alt_dim,
                num_heads=max(1, alt_heads),
                num_kv_heads=max(1, alt_kv_heads),
                head_dim=self.alt_dim // max(1, alt_heads),
                use_gate=config.mesa.use_gate,
                use_short_conv=config.mesa.use_short_conv,
                conv_size=config.mesa.conv_size,
                conv_bias=config.mesa.conv_bias,
                layer_idx=layer_id,
                lambda_lower_bound=config.mesa.lambda_lower_bound,
                max_cg_step_training=config.mesa.max_cg_step_training,
                max_cg_step_decoding=config.mesa.max_cg_step_decoding,
            )

    def _alternative_forward(self, x, inference_params=None):
        """Forward pass for Mesa component"""
        if self.alt_dim == 0:
            return None
        
        # Project to alternative dimension
        x_alt = self.alt_input_proj(x)  # (B, L, alt_dim)
        
        # Get/create Mesa cache
        alt_cache = None
        if inference_params is not None:
            if self.layer_id not in inference_params.key_value_memory_dict:
                # Initialize Mesa cache
                fla_cache = Cache(seen_tokens=0)
                for i in range(self.layer_id + 1):
                    if i == self.layer_id:
                        fla_cache.update(
                            recurrent_state=None,
                            conv_state=None,
                            layer_idx=i,
                            offset=0
                        )
                    else:
                        fla_cache.states.append(None)
                inference_params.key_value_memory_dict[self.layer_id] = fla_cache
            alt_cache = inference_params.key_value_memory_dict[self.layer_id]
        
        # Mesa forward
        output, _, updated_cache = self.mesa(x_alt, past_key_values=alt_cache, use_cache=inference_params is not None)
        
        # Update cache
        if inference_params is not None and updated_cache is not None:
            inference_params.key_value_memory_dict[self.layer_id] = updated_cache
        
        # Project output
        output = self.alt_output_proj(output)
        return output

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        """Allocate inference cache - returns tuple for compatibility with OLMoBlock"""
        if self.num_attn_heads > 0:
            # Return standard attention cache tuple
            device = next(self.parameters()).device
            dtype = dtype or next(self.parameters()).dtype
            
            # Initialize empty KV cache
            k_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            v_cache = torch.zeros(batch_size, 0, self.num_kv_heads, self.head_dim, dtype=dtype, device=device)
            return (k_cache, v_cache)
        else:
            # No attention component, return None
            return None