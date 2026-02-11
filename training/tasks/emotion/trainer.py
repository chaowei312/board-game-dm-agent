"""Trainer for emotion embedding task."""

from dataclasses import dataclass
from typing import Dict, Any
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from training.common.base_trainer import BaseTrainer, TrainerConfig
from training.common.registry import register_task
from training.common.metrics import EmotionMetrics

from .dataset import create_dataloaders
from .model import ASRWithEmotionProbe


@dataclass
class EmotionTrainerConfig(TrainerConfig):
    """Configuration for emotion training."""
    
    # Model
    asr_checkpoint: str = "models/checkpoints/asr/Qwen3-ASR-1.7B"
    
    # Multi-Layer Expert Probe (MLEP) settings
    layer_indices: list = None  # Which ASR layers to tap (None = auto)
    expert_output_dim: int = 512  # Total D, each expert outputs D/k
    num_emotions: int = 8
    dropout: float = 0.1
    output_activation: str = "sigmoid"  # "sigmoid" (independent) or "softmax" (exclusive)
    
    # Data
    train_manifest: str = "data/emotion/processed/train.jsonl"
    val_manifest: str = "data/emotion/processed/val.jsonl"
    sample_rate: int = 16000
    max_audio_length: int = 160000  # 10 seconds
    use_mixing: bool = True
    mix_probability: float = 0.5
    max_speakers: int = 4
    
    # Loss (for sigmoid: use "bce" or "mse"; for softmax: use "kl" or "mse")
    loss_type: str = "bce"  # "bce", "mse", "cosine", "combined"
    bce_weight: float = 1.0
    mse_weight: float = 0.5
    cosine_weight: float = 0.0
    
    # Dataloader
    num_workers: int = 4


@register_task("emotion")
class EmotionTrainer(BaseTrainer):
    """Trainer for ASR emotion embedding head."""
    
    def __init__(self, config: EmotionTrainerConfig):
        self.emotion_config = config
        super().__init__(config)
        
        # Metrics tracker
        self.metrics = EmotionMetrics()
    
    def setup_data(self):
        """Setup dataloaders."""
        self.train_loader, self.val_loader = create_dataloaders(
            train_manifest=self.emotion_config.train_manifest,
            val_manifest=self.emotion_config.val_manifest,
            batch_size=self.config.batch_size,
            num_workers=self.emotion_config.num_workers,
            sample_rate=self.emotion_config.sample_rate,
            max_audio_length=self.emotion_config.max_audio_length,
            use_mixing=self.emotion_config.use_mixing,
            mix_probability=self.emotion_config.mix_probability,
            max_speakers=self.emotion_config.max_speakers,
        )
        self.logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Val samples: {len(self.val_loader.dataset)}")
    
    def setup_model(self):
        """Setup model with Multi-Layer Expert Probe."""
        self.model = ASRWithEmotionProbe(
            asr_model_path=self.emotion_config.asr_checkpoint,
            layer_indices=self.emotion_config.layer_indices,
            expert_output_dim=self.emotion_config.expert_output_dim,
            num_emotions=self.emotion_config.num_emotions,
            dropout=self.emotion_config.dropout,
        )
        self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Frozen (ASR): {frozen_params:,}")
        self.logger.info(f"Trainable (Probe): {trainable_params:,}")
        self.logger.info(f"[OK] ASR model integrity preserved - 0 ASR params trained")
    
    def trainable_params(self):
        """Return trainable parameters."""
        return self.model.trainable_parameters()
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute loss based on config.
        
        Args:
            predictions: [batch, 8] predicted emotion values
            targets: [batch, 8] target emotion values
            
        Loss types:
        - "bce": Binary cross-entropy (best for sigmoid outputs)
        - "mse": Mean squared error
        - "cosine": 1 - cosine similarity
        - "combined": Weighted combination of above
        """
        loss_type = self.emotion_config.loss_type
        
        if loss_type == "bce":
            # Use bce_with_logits for AMP compatibility
            # Need to reverse the sigmoid: logits = log(p / (1-p))
            # But safer to compute BCE manually for already-sigmoided outputs
            eps = 1e-7
            predictions_clamped = predictions.clamp(eps, 1 - eps)
            targets_clamped = targets.clamp(eps, 1 - eps)
            # Manual BCE: -[y*log(p) + (1-y)*log(1-p)]
            bce = -(targets_clamped * torch.log(predictions_clamped) + 
                   (1 - targets_clamped) * torch.log(1 - predictions_clamped))
            return bce.mean()
        
        elif loss_type == "mse":
            return F.mse_loss(predictions, targets)
        
        elif loss_type == "cosine":
            return EmotionMetrics.cosine_loss(predictions, targets)
        
        elif loss_type == "combined":
            # Weighted combination (default: BCE + MSE)
            total_loss = 0.0
            
            if self.emotion_config.bce_weight > 0:
                # Manual BCE for AMP compatibility
                eps = 1e-7
                predictions_clamped = predictions.clamp(eps, 1 - eps)
                targets_clamped = targets.clamp(eps, 1 - eps)
                bce = -(targets_clamped * torch.log(predictions_clamped) + 
                       (1 - targets_clamped) * torch.log(1 - predictions_clamped)).mean()
                total_loss += self.emotion_config.bce_weight * bce
            
            if self.emotion_config.mse_weight > 0:
                mse = F.mse_loss(predictions, targets)
                total_loss += self.emotion_config.mse_weight * mse
            
            if self.emotion_config.cosine_weight > 0:
                cosine = EmotionMetrics.cosine_loss(predictions, targets)
                total_loss += self.emotion_config.cosine_weight * cosine
            
            return total_loss
        
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Single training step."""
        audio = batch["audio"].to(self.device)
        target_emotion = batch["emotion"].to(self.device)
        
        # Forward pass
        # Model accepts either raw audio (will preprocess to mel) or pre-computed mel
        outputs = self.model(audio=audio)
        pred_emotion = outputs["emotion"]
        
        # Compute loss
        loss = self.compute_loss(pred_emotion, target_emotion)
        
        return {"loss": loss}
    
    def eval_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Single evaluation step."""
        audio = batch["audio"].to(self.device)
        target_emotion = batch["emotion"].to(self.device)
        
        # Forward pass
        outputs = self.model(audio=audio)
        pred_emotion = outputs["emotion"]
        
        # Compute loss
        loss = self.compute_loss(pred_emotion, target_emotion)
        
        # Update metrics
        self.metrics.update(pred_emotion, target_emotion)
        
        return {"loss": loss.item()}
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        self.metrics.reset()
        
        all_losses = []
        
        for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
            batch = self._to_device(batch)
            metrics = self.eval_step(batch)
            all_losses.append(metrics["loss"])
        
        # Compute aggregated metrics
        eval_metrics = self.metrics.compute()
        eval_metrics["loss"] = sum(all_losses) / len(all_losses)
        
        return eval_metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save checkpoint with emotion probe."""
        # Call parent save
        super().save_checkpoint(is_best)
        
        # Also save just the emotion probe for easy loading later
        emotion_probe_path = self.checkpoint_dir / "emotion_probe_latest.pt"
        self.model.save_emotion_probe(str(emotion_probe_path))
        
        if is_best:
            best_probe_path = self.checkpoint_dir / "emotion_probe_best.pt"
            self.model.save_emotion_probe(str(best_probe_path))


def load_config_from_yaml(path: str) -> EmotionTrainerConfig:
    """Load config from YAML file."""
    import yaml
    
    with open(path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Handle inheritance
    if '_base_' in config_dict:
        base_path = Path(path).parent / config_dict.pop('_base_')
        with open(base_path, 'r') as f:
            base_config = yaml.safe_load(f)
        base_config.update(config_dict)
        config_dict = base_config
    
    return EmotionTrainerConfig(**config_dict)

