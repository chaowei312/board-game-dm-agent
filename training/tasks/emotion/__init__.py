"""Emotion embedding training task."""

from .dataset import EmotionDataset, create_dataloaders
from .model import ASRWithEmotionProbe, MultiLayerExpertProbe, LayerExpert
from .trainer import EmotionTrainer

__all__ = [
    "EmotionDataset",
    "create_dataloaders",
    "ASRWithEmotionProbe",
    "MultiLayerExpertProbe",
    "LayerExpert",
    "EmotionTrainer",
]

