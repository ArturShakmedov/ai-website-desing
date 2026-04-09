"""
TurboQuant Implementation: Memory-Efficient Quantization for Vision-to-Code Models

This module implements the TurboQuant algorithm, a custom quantization method designed 
for efficient training on limited VRAM (RTX 3060 Laptop with 6GB VRAM).

Key Features:
- Straight-Through Estimator (STE) for gradient flow preservation
- Polar rotation for improved quantization accuracy
- Compressed KV-cache for attention mechanisms
- Memory-optimized operations
- Support for bfloat16 and float16
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Optional, Tuple, Union
import math


class QuantizeFunction(Function):
    """
    Custom autograd function implementing Straight-Through Estimator (STE).
    
    In forward pass: quantize and dequantize the tensor.
    In backward pass: pass gradients unchanged (identity).
    """
    
    @staticmethod
    def forward(ctx, x, scale, zero_point, quant_min, quant_max, dtype):
        # Quantize
        x_scaled = x / scale + zero_point
        x_quantized = torch.clamp(x_scaled, quant_min, quant_max).round()
        # Dequantize
        x_dequantized = (x_quantized - zero_point) * scale
        ctx.dtype = dtype
        return x_dequantized

    @staticmethod
    def backward(ctx, grad_output):
        # STE: pass gradient unchanged
        return grad_output, None, None, None, None, None


class PolarRotation(nn.Module):
    """
    Polar Rotation layer using fixed orthogonal matrices (Hadamard matrices) 
    to transform weights before quantization to preserve information.
    """
    
    def __init__(self, dim: int, rotation_type: str = "hadamard"):
        super().__init__()
        self.dim = dim
        self.rotation_type = rotation_type
        
        # Create rotation matrix (orthogonal)
        if rotation_type == "hadamard":
            # Use Sylvester's construction for Hadamard matrices (only powers of 2)
            if not (dim > 0 and (dim & (dim - 1)) == 0):  # Check if power of 2
                # Pad to next power of 2
                next_pow2 = 1
                while next_pow2 < dim:
                    next_pow2 *= 2
                effective_dim = next_pow2
            else:
                effective_dim = dim
            
            # Generate Hadamard matrix
            H = self._generate_hadamard(effective_dim)
            # Trim to actual dimension
            self.register_buffer("rotation_matrix", H[:dim, :dim])
        else:
            # Random orthogonal matrix
            Q, _ = torch.qr(torch.randn(dim, dim))
            self.register_buffer("rotation_matrix", Q)

    def _generate_hadamard(self, n: int):
        """Generate Hadamard matrix of size n x n (n must be power of 2)."""
        if n == 1:
            return torch.tensor([[1.0]])
        
        # Use Sylvester's construction
        H = torch.tensor([[1.0, 1.0], [1.0, -1.0]])  # Base Hadamard matrix
        while H.shape[0] < n:
            H = torch.cat([
                torch.cat([H, H], dim=1),
                torch.cat([H, -H], dim=1)
            ], dim=0)
        return H.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply rotation transformation.
        Input x shape: [..., dim] - rotation applied to last dimension
        """
        # Reshape to apply rotation to last dimension
        original_shape = x.shape
        x = x.view(-1, original_shape[-1])  # [N, dim]
        
        # Apply rotation
        rotated = torch.matmul(x, self.rotation_matrix)  # [N, dim]
        
        # Restore original shape
        return rotated.view(*original_shape)


class TurboQuantizer(nn.Module):
    """
    Core quantization module for TurboQuant algorithm with polar rotation.
    
    Implements dynamic quantization with STE and polar rotation for improved accuracy.
    """
    
    def __init__(self, bits: int = 8, symmetric: bool = True, per_channel: bool = False, 
                 use_polar_rotation: bool = True, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.bits = bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.use_polar_rotation = use_polar_rotation
        self.dtype = dtype
        self.quant_min = -(2 ** (bits - 1)) if symmetric else 0
        self.quant_max = (2 ** (bits - 1) - 1) if symmetric else (2 ** bits - 1)
        
        if use_polar_rotation:
            # Apply polar rotation to improve quantization accuracy
            self.polar_rotation = PolarRotation(dim=min(256, self.quant_max - self.quant_min + 1))

    def quantize(self, x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
        """Quantize tensor using provided scale and zero_point."""
        x_scaled = x / scale + zero_point
        x_quantized = torch.clamp(x_scaled, self.quant_min, self.quant_max).round()
        return x_quantized

    def dequantize(self, x_quantized: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
        """Dequantize tensor using scale and zero_point."""
        return (x_quantized - zero_point) * scale

    def calculate_qparams(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calculate quantization parameters (scale and zero_point)."""
        if self.per_channel:
            if x.dim() == 2:
                # For 2D tensors, quantize along the last dimension
                min_val = x.min(dim=1, keepdim=True)[0].detach()
                max_val = x.max(dim=1, keepdim=True)[0].detach()
            else:
                # For ND tensors, quantize along the last dimension
                min_val = x.min(dim=-1, keepdim=True)[0].detach()
                max_val = x.max(dim=-1, keepdim=True)[0].detach()
        else:
            # Per-tensor quantization
            min_val = x.min().detach()
            max_val = x.max().detach()

        # Calculate scale and zero_point
        if self.symmetric:
            # Symmetric quantization around zero
            abs_max = torch.maximum(torch.abs(min_val), torch.abs(max_val))
            scale = abs_max / self.quant_max
            zero_point = torch.zeros_like(scale)
        else:
            # Asymmetric quantization
            scale = (max_val - min_val) / float(self.quant_max - self.quant_min)
            zero_point = -torch.round(min_val / scale).clamp(self.quant_min, self.quant_max)
        
        # Avoid division by zero
        scale = torch.clamp(scale, min=1e-8)
        
        return scale, zero_point

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with quantization using STE."""
        # Calculate quantization parameters
        scale, zero_point = self.calculate_qparams(x)
        
        # Apply polar rotation if enabled
        if self.use_polar_rotation:
            x_rotated = self.polar_rotation(x)
        else:
            x_rotated = x
        
        # Apply quantization with STE
        x_quantized = self.quantize(x_rotated, scale, zero_point)
        x_dequantized = self.dequantize(x_quantized, scale, zero_point)
        
        # Apply inverse rotation if enabled (to get back to original space)
        if self.use_polar_rotation:
            # For Hadamard matrices, inverse is transpose divided by scale
            x_out = torch.matmul(x_dequantized, self.polar_rotation.rotation_matrix.t()) / self.polar_rotation.rotation_matrix.size(0)
        else:
            x_out = x_dequantized
            
        return x_out


class TurboLinear(nn.Module):
    """
    TurboQuant Linear layer with STE and polar rotation.
    
    This layer implements memory-optimized linear transformation with quantized weights 
    that preserve gradient flow for training.
    """
    
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        bias: bool = True, 
        bits: int = 8,
        quantize_weights: bool = True,
        quantize_activations: bool = False,
        use_ste: bool = True,
        use_polar_rotation: bool = True,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.quantize_weights = quantize_weights
        self.quantize_activations = quantize_activations
        self.use_ste = use_ste
        self.use_polar_rotation = use_polar_rotation
        self.dtype = dtype
        
        # Store original weights (full precision) for gradient computation
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=dtype) * 
            math.sqrt(2.0 / in_features)
        )
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.register_parameter('bias', None)
            
        # Initialize quantizer
        if quantize_weights:
            self.weight_quantizer = TurboQuantizer(
                bits=bits, 
                symmetric=True, 
                per_channel=False,
                use_polar_rotation=use_polar_rotation,
                dtype=dtype
            )
        if quantize_activations:
            self.activation_quantizer = TurboQuantizer(
                bits=bits, 
                symmetric=True, 
                per_channel=False,
                use_polar_rotation=use_polar_rotation,
                dtype=dtype
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with quantized weights using STE for gradient preservation.
        """
        # Quantize weights for forward computation if enabled
        if self.quantize_weights:
            # Use the quantizer with STE to maintain gradients
            quantized_weight = self.weight_quantizer(self.weight)
            output = F.linear(x, quantized_weight.to(x.dtype), self.bias)
        else:
            # Use original weights (during inference or when not quantizing)
            output = F.linear(x, self.weight.to(x.dtype), self.bias)
            
        # Quantize activations if enabled
        if self.quantize_activations:
            output = self.activation_quantizer(output)
            
        return output
    
    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, ' \
               f'bias={self.bias is not None}, bits={self.bits}, dtype={self.dtype}'


class CompressedKVCache(nn.Module):
    """
    Compressed Key-Value cache that stores quantized K/V tensors and expands them only during attention.
    """
    
    def __init__(self, embed_dim: int, num_heads: int, max_seq_len: int = 512, bits: int = 8, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.max_seq_len = max_seq_len
        self.bits = bits
        self.dtype = dtype
        
        # Quantizer for K and V
        self.k_quantizer = TurboQuantizer(bits=bits//2, symmetric=True, per_channel=False, dtype=dtype)
        self.v_quantizer = TurboQuantizer(bits=bits//2, symmetric=True, per_channel=False, dtype=dtype)
        
        # Storage for compressed KV cache - using integer types for memory efficiency
        cache_dtype = torch.int8 if bits <= 8 else torch.int16
        self.register_buffer('compressed_k_cache', torch.zeros(1, max_seq_len, num_heads, self.head_dim, dtype=cache_dtype))
        self.register_buffer('compressed_v_cache', torch.zeros(1, max_seq_len, num_heads, self.head_dim, dtype=cache_dtype))
        
        # Store scale and zero-point for dequantization
        self.register_buffer('k_scale', torch.ones(1, 1, num_heads, self.head_dim, dtype=torch.float32))
        self.register_buffer('v_scale', torch.ones(1, 1, num_heads, self.head_dim, dtype=torch.float32))
        self.register_buffer('k_zero_point', torch.zeros(1, 1, num_heads, self.head_dim, dtype=torch.float32))
        self.register_buffer('v_zero_point', torch.zeros(1, 1, num_heads, self.head_dim, dtype=torch.float32))
        
        self.cache_position = 0
        self.cache_filled = False
    
    def update_cache(self, k: torch.Tensor, v: torch.Tensor):
        """
        Update the compressed cache with new K and V values.
        k, v shape: [batch_size, seq_len, num_heads, head_dim]
        """
        batch_size, seq_len, num_heads, head_dim = k.shape
        new_seq_start = self.cache_position
        new_seq_end = self.cache_position + seq_len
        
        # Calculate quantization params for k and v
        k_scale, k_zero_point = self.k_quantizer.calculate_qparams(k)
        v_scale, v_zero_point = self.v_quantizer.calculate_qparams(v)
        
        # Quantize k and v
        k_quantized = self.k_quantizer.quantize(k, k_scale, k_zero_point)
        v_quantized = self.v_quantizer.quantize(v, v_scale, v_zero_point)
        
        # Store in cache (convert to integer for memory efficiency)
        self.compressed_k_cache[:, new_seq_start:new_seq_end, :, :] = k_quantized.to(self.compressed_k_cache.dtype)
        self.compressed_v_cache[:, new_seq_start:new_seq_end, :, :] = v_quantized.to(self.compressed_v_cache.dtype)
        
        # Store the scale and zero_point for dequantization
        self.k_scale = k_scale
        self.v_scale = v_scale
        self.k_zero_point = k_zero_point
        self.v_zero_point = v_zero_point
        
        self.cache_position = new_seq_end
        self.cache_filled = True
    
    def expand_cache(self, end_pos: Optional[int] = None):
        """
        Expand the compressed cache back to full precision.
        Returns K and V tensors at full precision for attention computation.
        """
        if not self.cache_filled:
            return None, None
            
        if end_pos is None:
            end_pos = self.cache_position
            
        # Dequantize the cached values
        k_compressed = self.compressed_k_cache[:, :end_pos, :, :].to(torch.float32)
        v_compressed = self.compressed_v_cache[:, :end_pos, :, :].to(torch.float32)
        
        # Apply dequantization
        k = self.k_quantizer.dequantize(k_compressed, self.k_scale, self.k_zero_point)
        v = self.v_quantizer.dequantize(v_compressed, self.v_scale, self.v_zero_point)
        
        return k, v

    def reset_cache(self):
        """Reset the cache for a new sequence."""
        self.cache_position = 0
        self.cache_filled = False


class TurboAttention(nn.Module):
    """
    Memory-optimized Multi-head Attention with compressed KV-cache.
    
    Implements attention mechanism with compressed KV-cache storage to reduce memory consumption.
    K and V are stored in 8-bit format and expanded only during attention computation.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        bits: int = 8,
        kv_compress: bool = True,
        flash_attention: bool = True,
        max_seq_len: int = 512,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.kv_compress = kv_compress
        self.flash_attention = flash_attention
        self.bits = bits
        self.dtype = dtype
        
        # Linear projections
        self.q_proj = TurboLinear(embed_dim, embed_dim, bias=bias, bits=bits, quantize_activations=False, dtype=dtype)
        self.k_proj = TurboLinear(embed_dim, embed_dim, bias=bias, bits=bits, quantize_activations=False, dtype=dtype)
        self.v_proj = TurboLinear(embed_dim, embed_dim, bias=bias, bits=bits, quantize_activations=False, dtype=dtype)
        self.out_proj = TurboLinear(embed_dim, embed_dim, bias=bias, bits=bits, quantize_activations=False, dtype=dtype)
        
        # Compressed KV cache
        if kv_compress:
            self.kv_cache = CompressedKVCache(embed_dim, num_heads, max_seq_len, bits, dtype)
        
        self.dropout_p = dropout if dropout > 0.0 else 0.0

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with compressed KV-cache optimization.
        
        K and V tensors are stored in 8-bit compressed format and expanded only during attention computation.
        """
        B, T, C = query.shape
        H, D = self.num_heads, self.head_dim
        
        # Project queries, keys, values
        q = self.q_proj(query).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(key).view(B, T, H, D).transpose(1, 2)    # (B, H, T, D)
        v = self.v_proj(value).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        
        if self.kv_compress and use_cache:
            # Update compressed cache
            self.kv_cache.update_cache(k, v)
            # Retrieve decompressed K and V from cache
            k_expanded, v_expanded = self.kv_cache.expand_cache()
            if k_expanded is not None and v_expanded is not None:
                k, v = k_expanded, v_expanded
        elif self.kv_compress:  # Direct quantization if not using cache
            # Quantize K and V tensors directly
            k = self.kv_cache.k_quantizer(k)
            v = self.kv_cache.v_quantizer(v)
        
        # Compute attention scores
        if self.flash_attention and hasattr(F, 'scaled_dot_product_attention'):
            # Use PyTorch's optimized scaled dot-product attention
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False
            )
        else:
            # Manual attention computation for older PyTorch versions
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
            
            if attn_mask is not None:
                attn_weights += attn_mask
            
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.dropout_p, training=self.training)
            
            attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        output = self.out_proj(attn_output)
        
        if need_weights:
            # Return averaged attention weights across heads
            if average_attn_weights:
                attn_weights = attn_weights.mean(dim=1) if 'attn_weights' in locals() else None
            return output, attn_weights
        else:
            return output, None


class TurboLayerNorm(nn.Module):
    """
    Memory-efficient Layer Normalization supporting multiple data types.
    
    Implements layer normalization that can operate in lower precision dtypes.
    """
    
    def __init__(self, normalized_shape: Union[int, Tuple[int, ...]], eps: float = 1e-5, 
                 elementwise_affine: bool = True, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.dtype = dtype
        
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(normalized_shape, dtype=dtype))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply layer norm with parameters in appropriate dtype
        weight = self.weight.to(x.dtype) if self.weight is not None else None
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        
        return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)
    
    def extra_repr(self) -> str:
        return f'normalized_shape={self.normalized_shape}, eps={self.eps}, ' \
               f'elementwise_affine={self.elementwise_affine}, dtype={self.dtype}'