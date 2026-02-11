"""
Emotion Subsystem
=================

Handles bidirectional emotion flow in the DM Agent pipeline:

1. Player Emotion Detection (emotion2vec+):
   - Pre-trained SER model from ModelScope
   - Outputs 8-dimensional emotion vector
   - Supports multi-speaker via VAD or windowed detection
   - Used as input context for Qwen3 reasoning

2. DM Emotion Output:
   - Qwen3 outputs MOOD/NPC tokens
   - Mapped to TTS emotion indices
   - Controls DM voice expressiveness

NOTE: MLEP approach deprecated - see training/tasks/emotion/README.md
"""

from .player_emotion import (
    PlayerEmotionDetector,
    EmotionResult,
    EMOTION_NAMES,
    detect_player_emotion,
)
from .dm_emotion import DMEmotionMapper, VoiceConfig

__all__ = [
    # Player emotion (emotion2vec+)
    "PlayerEmotionDetector",
    "EmotionResult",
    "EMOTION_NAMES",
    "detect_player_emotion",
    # DM emotion mapping
    "DMEmotionMapper",
    "VoiceConfig",
]

