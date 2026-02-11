#!/usr/bin/env python3
"""
Training script for Multi-Resolution LoRA Emotion Detection.

Usage:
    python training/tasks/emotion/train_multirez.py --config training/configs/emotion/multirez.yaml
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import yaml
import json
import random
import numpy as np
import soundfile as sf
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import csv
from datetime import datetime


# ESD emotion to our 8-dim mapping
ESD_TO_8DIM = {
    "angry": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "happy": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "sad": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "surprise": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    "neutral": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
}

EMOTION_NAMES = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]


class ESDDataset(Dataset):
    """
    ESD (Emotional Speech Dataset) loader with synthetic mixing support.
    
    Args:
        root: Path to ESD root directory
        speakers: List of speaker IDs to include
        sample_rate: Target sample rate
        max_duration_s: Maximum audio duration
        synthetic_mix: Whether to create synthetic mixed samples
        mix_probability: Probability of mixing two samples
        mix_ratio_range: Range for mixing ratio [min, max]
    """
    
    def __init__(
        self,
        root: str,
        speakers: List[str],
        sample_rate: int = 16000,
        max_duration_s: float = 10.0,
        synthetic_mix: bool = False,
        mix_probability: float = 0.5,
        mix_ratio_range: Tuple[float, float] = (0.3, 0.7),
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration_s * sample_rate)
        self.synthetic_mix = synthetic_mix
        self.mix_probability = mix_probability
        self.mix_ratio_range = mix_ratio_range
        
        # Collect all samples
        self.samples = []
        self.samples_by_emotion = {e: [] for e in ESD_TO_8DIM.keys()}
        
        for speaker in speakers:
            speaker_dir = self.root / speaker
            if not speaker_dir.exists():
                print(f"Warning: Speaker {speaker} not found")
                continue
            
            for emotion_dir in speaker_dir.iterdir():
                if not emotion_dir.is_dir():
                    continue
                
                emotion = emotion_dir.name.lower()
                if emotion not in ESD_TO_8DIM:
                    continue
                
                for wav_file in emotion_dir.glob("*.wav"):
                    sample = {
                        "path": str(wav_file),
                        "emotion": emotion,
                        "speaker": speaker,
                        "label": ESD_TO_8DIM[emotion],
                    }
                    self.samples.append(sample)
                    self.samples_by_emotion[emotion].append(sample)
        
        print(f"Loaded {len(self.samples)} samples from {len(speakers)} speakers")
        for emotion, samples in self.samples_by_emotion.items():
            print(f"  {emotion}: {len(samples)}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_audio(self, path: str) -> np.ndarray:
        """Load and normalize audio."""
        audio, sr = sf.read(path)
        
        # Resample if needed
        if sr != self.sample_rate:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * self.sample_rate / sr))
        
        # Truncate or pad
        if len(audio) > self.max_samples:
            audio = audio[:self.max_samples]
        elif len(audio) < self.max_samples:
            audio = np.pad(audio, (0, self.max_samples - len(audio)))
        
        # Normalize
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95
        
        return audio.astype(np.float32)
    
    def _mix_samples(
        self,
        audio1: np.ndarray,
        label1: List[float],
        audio2: np.ndarray,
        label2: List[float],
        ratio: float,
    ) -> Tuple[np.ndarray, List[float]]:
        """Mix two audio samples with given ratio."""
        # Align lengths
        min_len = min(len(audio1), len(audio2))
        audio1 = audio1[:min_len]
        audio2 = audio2[:min_len]
        
        # Mix audio
        mixed_audio = audio1 * ratio + audio2 * (1 - ratio)
        
        # Mix labels (soft labels)
        mixed_label = [
            l1 * ratio + l2 * (1 - ratio)
            for l1, l2 in zip(label1, label2)
        ]
        
        # Normalize audio
        max_val = np.abs(mixed_audio).max()
        if max_val > 0:
            mixed_audio = mixed_audio / max_val * 0.95
        
        return mixed_audio, mixed_label
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        audio = self._load_audio(sample["path"])
        label = sample["label"].copy()
        is_mixed = False
        
        # Optionally mix with another sample
        if self.synthetic_mix and random.random() < self.mix_probability:
            # Get a sample with different emotion
            other_emotions = [e for e in self.samples_by_emotion.keys() if e != sample["emotion"]]
            if other_emotions:
                other_emotion = random.choice(other_emotions)
                other_sample = random.choice(self.samples_by_emotion[other_emotion])
                other_audio = self._load_audio(other_sample["path"])
                
                ratio = random.uniform(*self.mix_ratio_range)
                audio, label = self._mix_samples(
                    audio, label,
                    other_audio, other_sample["label"],
                    ratio,
                )
                is_mixed = True
        
        return {
            "audio": torch.tensor(audio, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.float32),
            "emotion": sample["emotion"],
            "is_mixed": is_mixed,
        }


class MultiResolutionTrainer:
    """
    Trainer for Multi-Resolution LoRA Emotion Model.
    
    Handles:
    - Data loading with synthetic mixing
    - Multi-resolution forward pass
    - BCE loss with auxiliary supervision
    - Checkpointing and early stopping
    """
    
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Create model
        from .multirez_model import MultiResolutionEmotionModelV2, ResolutionConfig
        
        resolutions = [
            ResolutionConfig(**res_cfg)
            for res_cfg in self.config["model"]["resolutions"]
        ]
        
        self.model = MultiResolutionEmotionModelV2(
            base_model_name=self.config["model"]["base_model"],
            hidden_size=self.config["model"]["hidden_size"],
            num_emotions=self.config["model"]["num_emotions"],
            resolutions=resolutions,
            device=str(self.device),
        ).to(self.device)
        
        # Count parameters
        trainable_params = sum(p.numel() for p in self.model.get_trainable_params())
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.get_trainable_params(),
            lr=self.config["training"]["lr"],
            weight_decay=self.config["training"]["weight_decay"],
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config["training"]["epochs"],
        )
        
        # Data loaders
        self.train_loader = self._create_dataloader("train")
        self.val_loader = self._create_dataloader("val")
        
        # Logging
        self.log_dir = Path(self.config["logging"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.loss_csv = self.log_dir / "loss_curve.csv"
        with open(self.loss_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "step", "train_loss", "val_loss", "val_accuracy", "lr"])
        
        # Best model tracking
        self.best_accuracy = 0.0
        self.epochs_no_improve = 0
    
    def _create_dataloader(self, split: str) -> DataLoader:
        """Create data loader for split."""
        data_cfg = self.config["data"]
        
        if split == "train":
            speakers = data_cfg["train_speakers"]
            synthetic_mix = data_cfg.get("synthetic_mix", False)
        else:
            speakers = data_cfg["val_speakers"]
            synthetic_mix = False
        
        dataset = ESDDataset(
            root=data_cfg["root"],
            speakers=speakers,
            sample_rate=data_cfg["sample_rate"],
            max_duration_s=data_cfg.get("max_duration_s", 10.0),
            synthetic_mix=synthetic_mix,
            mix_probability=data_cfg.get("mix_probability", 0.5),
            mix_ratio_range=tuple(data_cfg.get("mix_ratio_range", [0.3, 0.7])),
        )
        
        return DataLoader(
            dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=(split == "train"),
            num_workers=0,  # Windows compatibility
            pin_memory=True,
        )
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        per_resolution: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-resolution loss.
        
        Args:
            predictions: [batch, 8] final predictions
            targets: [batch, 8] ground truth labels
            per_resolution: Optional dict of per-resolution outputs
        
        Returns:
            total_loss: Scalar loss
            loss_dict: Dict of individual losses for logging
        """
        # Primary BCE loss
        main_loss = F.binary_cross_entropy(predictions, targets)
        
        loss_dict = {"main": main_loss.item()}
        total_loss = main_loss
        
        # Auxiliary losses for each resolution
        if per_resolution:
            aux_weight = self.config["training"].get("aux_loss_weight", 0.2)
            aux_loss = 0.0
            
            for name, res_pred in per_resolution.items():
                res_loss = F.binary_cross_entropy(
                    torch.sigmoid(res_pred), targets
                )
                aux_loss += res_loss
            
            aux_loss = aux_loss / len(per_resolution) * aux_weight
            total_loss += aux_loss
            loss_dict["aux"] = aux_loss.item()
            
            # Diversity regularization
            div_weight = self.config["training"].get("diversity_loss_weight", 0.05)
            stacked = torch.stack(list(per_resolution.values()), dim=0)
            diversity_loss = -torch.var(torch.sigmoid(stacked), dim=0).mean() * div_weight
            total_loss += diversity_loss
            loss_dict["diversity"] = diversity_loss.item()
        
        return total_loss, loss_dict
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Forward
            predictions, per_resolution = self.model(audio, return_per_resolution=True)
            
            # Loss
            loss, loss_dict = self.compute_loss(predictions, labels, per_resolution)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.get_trainable_params(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        avg_loss = total_loss / max(num_batches, 1)
        return {"train_loss": avg_loss}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        num_batches = 0
        
        per_emotion_correct = torch.zeros(8)
        per_emotion_total = torch.zeros(8)
        
        for batch in self.val_loader:
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device)
            
            predictions, _ = self.model(audio)
            
            loss, _ = self.compute_loss(predictions, labels)
            total_loss += loss.item()
            num_batches += 1
            
            # Threshold predictions
            pred_binary = (predictions > 0.5).float()
            label_binary = (labels > 0.5).float()
            
            # Per-sample accuracy (all emotions match)
            correct_per_sample = (pred_binary == label_binary).all(dim=1).float()
            total_correct += correct_per_sample.sum().item()
            total_samples += len(labels)
            
            # Per-emotion accuracy
            correct_per_emotion = (pred_binary == label_binary).float()
            per_emotion_correct += correct_per_emotion.sum(dim=0).cpu()
            per_emotion_total += len(labels)
        
        accuracy = total_correct / max(total_samples, 1)
        avg_loss = total_loss / max(num_batches, 1)
        per_emotion_acc = (per_emotion_correct / per_emotion_total).tolist()
        
        return {
            "val_loss": avg_loss,
            "val_accuracy": accuracy,
            "per_emotion_accuracy": per_emotion_acc,
        }
    
    def train(self):
        """Full training loop."""
        print(f"\nStarting training for {self.config['training']['epochs']} epochs")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print()
        
        global_step = 0
        
        for epoch in range(self.config["training"]["epochs"]):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Step scheduler
            self.scheduler.step()
            lr = self.scheduler.get_last_lr()[0]
            
            # Log
            print(f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.4f}, "
                  f"val_loss={val_metrics['val_loss']:.4f}, "
                  f"val_acc={val_metrics['val_accuracy']:.4f}")
            
            with open(self.loss_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, global_step,
                    train_metrics["train_loss"],
                    val_metrics["val_loss"],
                    val_metrics["val_accuracy"],
                    lr,
                ])
            
            global_step += len(self.train_loader)
            
            # Save best
            if val_metrics["val_accuracy"] > self.best_accuracy:
                self.best_accuracy = val_metrics["val_accuracy"]
                self.save_checkpoint("best_multirez.pt")
                self.epochs_no_improve = 0
                print(f"  New best! Accuracy: {self.best_accuracy:.4f}")
            else:
                self.epochs_no_improve += 1
            
            # Early stopping
            patience = self.config["training"].get("patience", 5)
            if self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break
            
            # Save periodic
            save_every = self.config["training"].get("save_every", 5)
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch{epoch+1}.pt")
        
        print(f"\nTraining complete! Best accuracy: {self.best_accuracy:.4f}")
        return self.best_accuracy
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config["training"]["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        path = checkpoint_dir / name
        
        # Only save trainable params
        state_dict = {}
        for name_param, param in self.model.named_parameters():
            if param.requires_grad:
                state_dict[name_param] = param
        
        torch.save({
            "model_state": state_dict,
            "optimizer_state": self.optimizer.state_dict(),
            "best_accuracy": self.best_accuracy,
            "config": self.config,
        }, path)
        
        print(f"Saved checkpoint: {path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Multi-Resolution Emotion Model")
    parser.add_argument("--config", type=str, default="training/configs/emotion/multirez.yaml")
    args = parser.parse_args()
    
    trainer = MultiResolutionTrainer(args.config)
    trainer.train()


if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    main()

