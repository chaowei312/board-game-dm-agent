"""
Self-Play Training Infrastructure
=================================

Components for generating training data through simulated gameplay:
- PlayerSimulator: Frozen Qwen3 roleplaying as player
- EpisodeGenerator: Generate complete gameplay episodes
- ClassificationTeacher: Evaluate DM responses for training signals
- SpoilerDetector: Detect content leaks for reward shaping
"""

from .player_simulator import PlayerSimulator
from .episode_generator import EpisodeGenerator, Episode, Turn
from .classification_teacher import ClassificationTeacher, EvaluationResult
from .spoiler_detector import SpoilerDetector

__all__ = [
    "PlayerSimulator",
    "EpisodeGenerator",
    "Episode",
    "Turn",
    "ClassificationTeacher",
    "EvaluationResult",
    "SpoilerDetector",
]

