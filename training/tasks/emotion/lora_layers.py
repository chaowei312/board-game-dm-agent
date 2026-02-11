"""
Low-Rank Adaptation (LoRA) layers for emotion detection.

LoRA adds trainable low-rank decomposition matrices to frozen base models,
enabling efficient fine-tuning with minimal parameters.

Reference: Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation layer.
    
    Implements: output = base_output + (B @ A @ x) * scaling
    
    Where A and B are low-rank matrices:
    - A: [in_features, rank]
    - B: [rank, out_features]
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        rank: Rank of low-rank decomposition (lower = fewer params)
        alpha: Scaling factor (default: 2 * rank)
        dropout: Dropout probability on LoRA path
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # Low-rank matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize: A with Kaiming, B with zeros
        # This ensures LoRA starts as identity (no effect)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute LoRA delta (to be added to base output).
        
        Args:
            x: Input tensor [batch, ..., in_features]
        
        Returns:
            Delta tensor [batch, ..., out_features]
        """
        # Low-rank path: x -> A -> dropout -> B -> scale
        return self.lora_B(self.dropout(self.lora_A(x))) * self.scaling
    
    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}, alpha={self.alpha}"


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    
    Combines a frozen base linear layer with trainable LoRA.
    
    Args:
        base_layer: Original nn.Linear to adapt
        rank: LoRA rank
        alpha: LoRA scaling factor
        dropout: LoRA dropout
    """
    
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.base_layer = base_layer
        self.lora = LoRALayer(
            in_features=base_layer.in_features,
            out_features=base_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        
        # Freeze base layer
        for param in self.base_layer.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with base + LoRA."""
        base_out = self.base_layer(x)
        lora_out = self.lora(x)
        return base_out + lora_out


class ResolutionAdapter(nn.Module):
    """
    Resolution-specific adapter for multi-resolution emotion detection.
    
    Each resolution (transient, mid, stable) gets its own adapter
    with specialized LoRA + projection head.
    
    Args:
        hidden_size: Input embedding dimension
        output_dim: Output dimension (typically 8 for emotions)
        rank: LoRA rank
        alpha: LoRA alpha
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        output_dim: int = 8,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # LoRA adaptation
        self.lora = LoRALayer(
            in_features=hidden_size,
            out_features=hidden_size,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_dim),
        )
    
    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embedding: [batch, hidden_size] pooled embedding
        
        Returns:
            logits: [batch, output_dim] emotion logits
        """
        adapted = embedding + self.lora(embedding)
        logits = self.head(adapted)
        return logits


class GatedResolutionFusion(nn.Module):
    """
    Learnable gating for fusing multi-resolution outputs.
    
    Instead of simple averaging, learns per-emotion importance
    weights for each resolution.
    
    Args:
        num_resolutions: Number of temporal resolutions
        num_emotions: Number of emotion classes
        temperature: Softmax temperature (lower = sharper weights)
    """
    
    def __init__(
        self,
        num_resolutions: int = 3,
        num_emotions: int = 8,
        temperature: float = 1.0,
    ):
        super().__init__()
        
        self.num_resolutions = num_resolutions
        self.num_emotions = num_emotions
        self.temperature = temperature
        
        # Learnable weights: [num_resolutions, num_emotions]
        # Initialize uniformly
        self.weights = nn.Parameter(
            torch.ones(num_resolutions, num_emotions) / num_resolutions
        )
    
    def forward(
        self, 
        resolution_outputs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse multi-resolution outputs with learned weights.
        
        Args:
            resolution_outputs: [num_resolutions, batch, num_emotions]
        
        Returns:
            fused: [batch, num_emotions]
        """
        # Softmax weights per emotion dimension
        weights = F.softmax(self.weights / self.temperature, dim=0)  # [R, E]
        
        # Weighted sum: weights[r, e] * outputs[r, b, e]
        # Expand weights: [R, 1, E]
        weights = weights.unsqueeze(1)
        
        # Element-wise multiply and sum over resolutions
        fused = (resolution_outputs * weights).sum(dim=0)  # [batch, E]
        
        return fused
    
    def get_resolution_importance(self) -> torch.Tensor:
        """Get normalized resolution weights for interpretability."""
        with torch.no_grad():
            return F.softmax(self.weights / self.temperature, dim=0)

