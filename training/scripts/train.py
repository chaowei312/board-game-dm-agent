#!/usr/bin/env python3
"""
Unified training entry point.

Usage:
    python train.py --task emotion --config configs/emotion/emotion_probe.yaml
    python train.py --task dm_behavior --config configs/dm_behavior/dpo.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from training.common.registry import get_task, TASK_REGISTRY

# Import tasks to register them
import training.tasks


def load_config(config_path: str) -> dict:
    """Load config from YAML with inheritance support."""
    config_path = Path(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Handle inheritance
    if '_base_' in config:
        base_path = config_path.parent / config.pop('_base_')
        base_config = load_config(str(base_path))
        base_config.update(config)
        config = base_config
    
    return config


def main():
    parser = argparse.ArgumentParser(description="Unified training script")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASK_REGISTRY.keys()),
        help="Training task to run"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config YAML file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    # Load config
    config_dict = load_config(args.config)
    print(f"Loaded config from {args.config}")
    
    # Get trainer class
    trainer_cls = get_task(args.task)
    print(f"Using trainer: {trainer_cls.__name__}")
    
    # Create config object
    # The trainer will have its own Config dataclass
    if args.task == "emotion":
        from training.tasks.emotion.trainer import EmotionTrainerConfig
        config = EmotionTrainerConfig(**config_dict)
    else:
        from training.common.base_trainer import TrainerConfig
        config = TrainerConfig(**config_dict)
    
    # Create trainer
    trainer = trainer_cls(config)
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    print("Training complete!")


if __name__ == "__main__":
    main()

