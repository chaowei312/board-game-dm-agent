"""
Board Game DM Agent - Unified Framework
========================================

A voice-interactive Dungeon Master agent that guides players through
tabletop RPG adventures. Features:

- Voice input (Qwen3-ASR) and output (IndexTTS-2)
- Player emotion detection (MLEP probe)
- Context-aware responses (RAG with access control)
- Game state management (section transitions, objectives)
- Action tokens (END_SECTION, HINT, ROLL, etc.)

Components:
-----------
- DMAgent: Main orchestrator
- ContextManager: 3-layer context management
- ActionParser: Parse output tokens
- SectionManager: Game state tracking
- PlayerEmotionDetector: MLEP emotion detection
- DMEmotionMapper: MOOD to TTS mapping

Quick Start:
-----------
```python
from agent import DMAgent, DMConfig

# Initialize
config = DMConfig(
    llm_model="Qwen/Qwen3-4B",
    tts_enabled=True,
    asr_enabled=True,
)
agent = DMAgent(config)
await agent.initialize()

# Load a story
agent.load_story("data/game_assets/scenarios/example.yaml")

# Process player turns
response = await agent.process_turn(text_input="I examine the door")
print(response.text)
```
"""

from .dm_agent import DMAgent, DMConfig, DMResponse

__version__ = "0.2.0"
__all__ = [
    "DMAgent",
    "DMConfig",
    "DMResponse",
]

# Lazy imports for optional components
def get_context_manager():
    from .core import ContextManager
    return ContextManager

def get_action_parser():
    from .core import ActionParser
    return ActionParser

def get_section_manager():
    from .core import SectionManager
    return SectionManager
