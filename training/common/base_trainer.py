"""Base trainer class for all training tasks."""

import os
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainerConfig:
    """Base configuration for all trainers."""
    experiment_name: str
    output_dir: str
    
    # Training
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Early Stopping
    patience: int = 0  # 0 = disabled, N = stop after N evals without improvement
    min_delta: float = 1e-4  # Minimum improvement to count as progress
    
    # Checkpointing
    save_every: int = 1000
    eval_every: int = 500
    keep_last: int = 3
    
    # Device
    device: str = "cuda"
    mixed_precision: bool = True
    
    # Logging
    log_every: int = 100
    use_wandb: bool = False
    wandb_project: str = "board_game_dm"
    
    # Seed
    seed: int = 42


class BaseTrainer(ABC):
    """
    Abstract base trainer class.
    
    All task-specific trainers should inherit from this and implement:
    - setup_data()
    - setup_model()
    - train_step()
    - eval_step()
    """
    
    def __init__(self, config: TrainerConfig):
        self.config = config
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = float('inf')
        self.patience_counter = 0  # For early stopping
        self.should_stop = False  # Early stopping flag
        
        # Setup
        self._setup_seed()
        self._setup_output_dir()
        self._setup_logging()
        self._setup_device()
        
        # To be implemented by subclasses
        self.setup_data()
        self.setup_model()
        self._setup_optimizer()
        
    def _setup_seed(self):
        """Set random seeds for reproducibility."""
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
    
    def _setup_output_dir(self):
        """Create output directory."""
        self.output_dir = Path(self.config.output_dir) / self.config.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
    def _setup_logging(self):
        """Setup logging."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.output_dir / "train.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Save config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(vars(self.config), f, indent=2)
        
        # Setup loss curve CSV logging
        self.loss_csv_path = self.output_dir / "loss_curve.csv"
        with open(self.loss_csv_path, "w") as f:
            f.write("step,train_loss,val_loss,learning_rate\n")
        
        self.train_loss_history = []
        self.val_loss_history = []
    
    def _setup_device(self):
        """Setup compute device."""
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")
        
        if self.config.mixed_precision and self.device.type == "cuda":
            # Use new API to avoid deprecation warning
            self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.scaler = None
    
    def _setup_optimizer(self):
        """Setup optimizer and scheduler."""
        import math
        
        self.optimizer = torch.optim.AdamW(
            self.trainable_params(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Linear warmup + cosine decay
        total_steps = len(self.train_loader) * self.config.epochs
        warmup_steps = min(self.config.warmup_steps, total_steps - 1)  # Prevent division by zero
        
        def lr_lambda(step):
            if step < warmup_steps:
                return (step + 1) / (warmup_steps + 1)  # Avoid 0 at step 0
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    @abstractmethod
    def setup_data(self) -> None:
        """Setup datasets and dataloaders. Must set self.train_loader and self.val_loader."""
        pass
    
    @abstractmethod
    def setup_model(self) -> None:
        """Setup model. Must set self.model."""
        pass
    
    @abstractmethod
    def trainable_params(self):
        """Return iterator of trainable parameters."""
        pass
    
    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: Dictionary containing batch data
            
        Returns:
            Dictionary of loss values
        """
        pass
    
    @abstractmethod
    def eval_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single evaluation step.
        
        Args:
            batch: Dictionary containing batch data
            
        Returns:
            Dictionary of metric values
        """
        pass
    
    def train(self):
        """Main training loop."""
        self.logger.info(f"Starting training for {self.config.epochs} epochs")
        if self.config.patience > 0:
            self.logger.info(f"Early stopping enabled: patience={self.config.patience}")
        
        for epoch in range(self.config.epochs):
            self.current_epoch = epoch
            self.train_epoch()
            
            # Check early stopping flag (set during periodic eval)
            if self.should_stop:
                self.logger.info(f"Early stopping triggered at epoch {epoch}")
                break
            
            # Evaluate at end of epoch
            metrics = self.evaluate()
            self.logger.info(f"Epoch {epoch} metrics: {metrics}")
            
            # Check for improvement and early stopping
            is_best = self._check_improvement(metrics.get("loss", float('inf')))
            self.save_checkpoint(is_best=is_best)
            
            if self.should_stop:
                self.logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        self.logger.info("Training complete!")
    
    def _check_improvement(self, current_metric: float) -> bool:
        """
        Check if there's improvement and handle early stopping.
        
        Returns:
            True if this is the best metric so far
        """
        is_best = current_metric < (self.best_metric - self.config.min_delta)
        
        if is_best:
            self.best_metric = current_metric
            self.patience_counter = 0
        else:
            self.patience_counter += 1
            self.logger.info(f"No improvement for {self.patience_counter} eval(s)")
            
            if self.config.patience > 0 and self.patience_counter >= self.config.patience:
                self.should_stop = True
        
        return is_best
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        epoch_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        for batch in pbar:
            # Move to device
            batch = self._to_device(batch)
            
            # Training step with mixed precision
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    losses = self.train_step(batch)
                loss = losses["loss"]
                self.scaler.scale(loss).backward()
                
                if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.trainable_params(), self.config.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.scheduler.step()
            else:
                losses = self.train_step(batch)
                loss = losses["loss"]
                loss.backward()
                
                if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.trainable_params(), self.config.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.scheduler.step()
            
            epoch_losses.append(loss.item())
            self.global_step += 1
            
            # Logging
            if self.global_step % self.config.log_every == 0:
                avg_loss = sum(epoch_losses[-100:]) / len(epoch_losses[-100:])
                lr = self.scheduler.get_last_lr()[0]
                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{lr:.2e}"})
                
                # Log to CSV for loss curve plotting
                self.train_loss_history.append((self.global_step, avg_loss))
                with open(self.loss_csv_path, "a") as f:
                    f.write(f"{self.global_step},{avg_loss:.6f},,{lr:.2e}\n")
            
            # Periodic eval
            if self.global_step % self.config.eval_every == 0:
                metrics = self.evaluate()
                self.logger.info(f"Step {self.global_step} eval: {metrics}")
                
                # Log val loss to CSV
                val_loss = metrics.get("loss", 0)
                self.val_loss_history.append((self.global_step, val_loss))
                with open(self.loss_csv_path, "a") as f:
                    f.write(f"{self.global_step},,{val_loss:.6f},\n")
                
                # Check for improvement and save best
                is_best = self._check_improvement(val_loss)
                if is_best:
                    self.save_checkpoint(is_best=True)
                
                # Check early stopping
                if self.should_stop:
                    self.logger.info(f"Early stopping at step {self.global_step}")
                    break
                
                self.model.train()
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        all_metrics = []
        
        for batch in tqdm(self.val_loader, desc="Evaluating"):
            batch = self._to_device(batch)
            metrics = self.eval_step(batch)
            all_metrics.append(metrics)
        
        # Aggregate metrics
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        
        return avg_metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "config": vars(self.config),
        }
        
        # Save latest
        path = self.checkpoint_dir / f"checkpoint_step{self.global_step}.pt"
        torch.save(checkpoint, path)
        self.logger.info(f"Saved checkpoint: {path}")
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best checkpoint: {best_path}")
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only the last N checkpoints."""
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint_step*.pt"))
        if len(checkpoints) > self.config.keep_last:
            for ckpt in checkpoints[:-self.config.keep_last]:
                ckpt.unlink()
    
    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_metric = checkpoint["best_metric"]
        self.logger.info(f"Loaded checkpoint from {path}")
    
    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

