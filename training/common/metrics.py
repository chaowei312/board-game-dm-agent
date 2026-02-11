"""Evaluation metrics for training tasks."""

from typing import Dict, List
import numpy as np
import torch


class EmotionMetrics:
    """Metrics for emotion prediction evaluation."""
    
    EMOTION_NAMES = [
        "happy", "angry", "sad", "afraid",
        "disgusted", "melancholic", "surprised", "calm"
    ]
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.predictions = []
        self.targets = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ):
        """
        Update metrics with batch predictions.
        
        Args:
            predictions: [batch, 8] predicted emotion vectors
            targets: [batch, 8] target emotion vectors
        """
        self.predictions.append(predictions.detach().cpu().numpy())
        self.targets.append(targets.detach().cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """Compute all metrics."""
        preds = np.concatenate(self.predictions, axis=0)
        targs = np.concatenate(self.targets, axis=0)
        
        metrics = {}
        
        # MSE loss
        metrics["mse"] = float(np.mean((preds - targs) ** 2))
        
        # MAE loss
        metrics["mae"] = float(np.mean(np.abs(preds - targs)))
        
        # Cosine similarity
        dot = np.sum(preds * targs, axis=1)
        norm_pred = np.linalg.norm(preds, axis=1)
        norm_targ = np.linalg.norm(targs, axis=1)
        cosine = dot / (norm_pred * norm_targ + 1e-8)
        metrics["cosine_sim"] = float(np.mean(cosine))
        
        # Top-1 accuracy (dominant emotion)
        pred_dominant = np.argmax(preds, axis=1)
        targ_dominant = np.argmax(targs, axis=1)
        metrics["top1_accuracy"] = float(np.mean(pred_dominant == targ_dominant))
        
        # Per-emotion MAE
        for i, name in enumerate(self.EMOTION_NAMES):
            metrics[f"mae_{name}"] = float(np.mean(np.abs(preds[:, i] - targs[:, i])))
        
        return metrics
    
    @staticmethod
    def mse_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """MSE loss for emotion vectors."""
        return torch.mean((predictions - targets) ** 2)
    
    @staticmethod
    def cosine_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """1 - cosine similarity loss."""
        dot = torch.sum(predictions * targets, dim=1)
        norm_pred = torch.norm(predictions, dim=1)
        norm_targ = torch.norm(targets, dim=1)
        cosine = dot / (norm_pred * norm_targ + 1e-8)
        return 1 - torch.mean(cosine)
    
    @staticmethod
    def kl_divergence(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """KL divergence loss (treating as distributions)."""
        predictions = predictions + 1e-8
        targets = targets + 1e-8
        return torch.mean(torch.sum(targets * torch.log(targets / predictions), dim=1))

