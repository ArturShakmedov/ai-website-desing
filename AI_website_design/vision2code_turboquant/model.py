"""
Vision-to-Code Transformer Model with TurboQuant Architecture

This module implements the complete Vision-to-Code model with:
- Vision Transformer Encoder with TurboQuant optimization
- Transformer Decoder with cross-attention
- Memory-efficient components for 6GB VRAM compatibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

from .turboquant import TurboLinear, TurboAttention, TurboLayerNorm


class PatchEmbedding(nn.Module):
    """Convert image patches to embeddings with TurboQuant optimization."""
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        bits: int = 8,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        
        # Use TurboLinear for embedding projection
        self.projection = TurboLinear(
            in_features=in_channels * patch_size * patch_size,
            out_features=embed_dim,
            bits=bits,
            dtype=dtype
        )
        
        # Learnable class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim, dtype=dtype))
        
        # Positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim, dtype=dtype))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size}*{self.img_size})."
        
        # Split image into patches
        x = x.view(B, C, H // self.patch_size, self.patch_size, W // self.patch_size, self.patch_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(B, self.num_patches, -1)
        
        # Project to embedding dimension
        x = self.projection(x)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Add positional embeddings
        x = x + self.pos_embed
        
        return x


class TurboTransformerBlock(nn.Module):
    """Transformer block with TurboQuant optimization."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        bits: int = 8,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.norm1 = TurboLayerNorm(embed_dim, dtype=dtype)
        self.attn = TurboAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bits=bits,
            dtype=dtype
        )
        self.norm2 = TurboLayerNorm(embed_dim, dtype=dtype)
        
        # MLP with quantized layers
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            TurboLinear(embed_dim, mlp_hidden_dim, bits=bits, dtype=dtype),
            nn.GELU(),
            nn.Dropout(dropout),
            TurboLinear(mlp_hidden_dim, embed_dim, bits=bits, dtype=dtype),
            nn.Dropout(dropout)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention block
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = x + attn_out
        x = self.norm1(x)
        
        # Feed-forward block
        mlp_out = self.mlp(x)
        x = x + mlp_out
        x = self.norm2(x)
        
        return x


class VisionEncoder(nn.Module):
    """Vision Transformer encoder with TurboQuant optimization."""
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        bits: int = 8,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim, bits, dtype)
        self.num_patches = self.patch_embed.num_patches
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TurboTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, bits, dtype)
            for _ in range(depth)
        ])
        
        self.norm = TurboLayerNorm(embed_dim, dtype=dtype)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, TurboLinear):
            # Xavier initialization for linear layers
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Parameter):
            torch.nn.init.normal_(m, std=0.02)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Embed patches
        x = self.patch_embed(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final normalization
        x = self.norm(x)
        
        # Return all patches (excluding class token)
        return x[:, 1:, :]  # Remove class token for cross-attention


class CodeDecoder(nn.Module):
    """Decoder for generating code tokens with cross-attention to vision features."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        bits: int = 8,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim, dtype=dtype))
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Decoder blocks with cross-attention
        self.blocks = nn.ModuleList()
        for i in range(depth):
            # Self-attention
            self.blocks.append(nn.ModuleDict({
                'self_attn_norm': TurboLayerNorm(embed_dim, dtype=dtype),
                'self_attn': TurboAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    bits=bits,
                    dtype=dtype
                ),
                'cross_attn_norm': TurboLayerNorm(embed_dim, dtype=dtype),
                'cross_attn': TurboAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    bits=bits,
                    dtype=dtype
                ),
                'mlp_norm': TurboLayerNorm(embed_dim, dtype=dtype),
                'mlp': nn.Sequential(
                    TurboLinear(embed_dim, int(embed_dim * mlp_ratio), bits=bits, dtype=dtype),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    TurboLinear(int(embed_dim * mlp_ratio), embed_dim, bits=bits, dtype=dtype),
                    nn.Dropout(dropout)
                )
            }))
        
        # Final layer norm and output projection
        self.norm = TurboLayerNorm(embed_dim, dtype=dtype)
        self.output_projection = TurboLinear(embed_dim, vocab_size, bits=bits, bias=False, dtype=dtype)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, TurboLinear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Parameter) and len(m.shape) > 1:
            torch.nn.init.normal_(m, std=0.02)
            
    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Embed tokens and add positional encoding
        seq_len = tgt.size(1)
        x = self.token_embedding(tgt) + self.pos_embedding[:, :seq_len, :]
        x = self.dropout(x)
        
        # Apply decoder blocks
        for block_dict in self.blocks:
            # Self-attention block
            self_attn_out, _ = block_dict['self_attn'](
                x, x, x, attn_mask=tgt_mask
            )
            x = x + self_attn_out
            x = block_dict['self_attn_norm'](x)
            
            # Cross-attention block with encoded vision features
            cross_attn_out, _ = block_dict['cross_attn'](
                x, memory, memory, attn_mask=memory_mask
            )
            x = x + cross_attn_out
            x = block_dict['cross_attn_norm'](x)
            
            # MLP block
            mlp_out = block_dict['mlp'](x)
            x = x + mlp_out
            x = block_dict['mlp_norm'](x)
        
        # Final normalization and output projection
        x = self.norm(x)
        output = self.output_projection(x)
        
        return output


class ImageToCodeTransformer(nn.Module):
    """Complete Vision-to-Code Transformer model."""
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        encoder_embed_dim: int = 768,
        decoder_embed_dim: int = 768,
        encoder_depth: int = 12,
        decoder_depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        vocab_size: int = 10000,  # Size of code tokenizer vocabulary
        max_seq_len: int = 512,
        bits: int = 8,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        
        # Vision encoder
        self.encoder = VisionEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            bits=bits,
            dtype=dtype
        )
        
        # Code decoder
        self.decoder = CodeDecoder(
            vocab_size=vocab_size,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            max_seq_len=max_seq_len,
            bits=bits,
            dtype=dtype
        )
        
        # Projection layer if encoder and decoder dims don't match
        if encoder_embed_dim != decoder_embed_dim:
            self.memory_projection = TurboLinear(
                encoder_embed_dim, decoder_embed_dim, bits=bits, dtype=dtype
            )
        else:
            self.memory_projection = nn.Identity()
        
    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Encode images
        memory = self.encoder(images)
        
        # Project memory to decoder dimensions if needed
        memory = self.memory_projection(memory)
        
        if targets is not None:
            # Training: compute loss with targets
            logits = self.decoder(targets, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            return logits
        else:
            # Inference: need to generate tokens autoregressively
            raise NotImplementedError("Autoregressive generation not implemented yet. "
                                    "Use teacher-forcing training mode.")
    
    def generate(
        self,
        images: torch.Tensor,
        max_length: int = 512,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """Autoregressive generation of code tokens."""
        device = images.device
        
        # Encode image
        memory = self.encoder(images)
        memory = self.memory_projection(memory)
        
        # Start with SOS token (assuming 0 is SOS)
        batch_size = images.size(0)
        tgt = torch.full((batch_size, 1), 0, dtype=torch.long, device=device)
        
        for _ in range(max_length - 1):
            # Generate next token probabilities
            logits = self.decoder(tgt, memory)
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply sampling strategies
            if top_k is not None:
                # Top-k sampling
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            elif top_p is not None:
                # Nucleus sampling
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                # Scatter sorted tensors back to original indexing
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # Stop if EOS token is generated (assuming 1 is EOS)
            if (next_token == 1).all():
                break
        
        return tgt