# DM Agent Pipeline - Architecture Design

## Overview

This document defines the structural design of the Board Game DM Agent, aligning with the design goals in `plan.qmd`. The architecture follows a modular, pipeline-oriented design that enables:

- **Voice-first interaction** (ASR → LLM → TTS)
- **Emotion-aware responses** (Player emotion detection → DM emotion output)
- **Game-agnostic story progression** (Action tokens + Section Manager)
- **Information hiding** (RAG with access control)
- **Self-play training** (Classification teacher + DPO/GRPO)

---

## Module Structure

```
broad_game/
├── agent/                          # Inference Pipeline
│   ├── __init__.py
│   ├── dm_agent.py                 # Main orchestrator
│   ├── config.py                   # Agent configuration dataclasses
│   │
│   ├── core/                       # Core inference components
│   │   ├── __init__.py
│   │   ├── llm_engine.py           # Qwen3 + LoRA wrapper
│   │   ├── context_manager.py      # 3-layer context (prefill/summary/active)
│   │   ├── action_parser.py        # Parse output tokens (MOOD, END_SECTION, etc.)
│   │   └── section_manager.py      # Game state & section transitions
│   │
│   ├── emotion/                    # Emotion subsystem
│   │   ├── __init__.py
│   │   ├── player_emotion.py       # emotion2vec+ inference wrapper
│   │   └── dm_emotion.py           # Map MOOD tokens → TTS emotion
│   │
│   ├── game_logic/                 # Game mechanics
│   │   ├── __init__.py
│   │   ├── combat.py               # Combat system
│   │   ├── dice.py                 # Dice rolling
│   │   ├── narrative.py            # Narrative engine
│   │   ├── story_loader.py         # YAML story structure parser
│   │   └── hint_system.py          # Progressive hint logic
│   │
│   ├── rag/                        # Retrieval-Augmented Generation
│   │   ├── __init__.py
│   │   ├── embedder.py             # BGE embedding wrapper
│   │   ├── indexer.py              # FAISS index builder
│   │   ├── retriever.py            # Section-aware retrieval
│   │   └── access_control.py       # Information hiding filter
│   │
│   └── voice/                      # Voice I/O
│       ├── __init__.py
│       ├── speech_to_text.py       # Qwen3-ASR wrapper
│       ├── text_to_speech.py       # IndexTTS-2 wrapper
│       └── audio_utils.py          # Audio preprocessing
│
├── training/                       # Training Infrastructure
│   ├── __init__.py
│   │
│   ├── common/                     # Shared training utilities
│   │   ├── __init__.py
│   │   ├── base_trainer.py         # Abstract trainer class
│   │   ├── data_utils.py           # Data loading utilities
│   │   ├── metrics.py              # Evaluation metrics
│   │   └── registry.py             # Task registry
│   │
│   ├── configs/                    # Training configurations
│   │   ├── base_config.yaml
│   │   ├── emotion/
│   │   │   └── emotion_probe.yaml
│   │   └── dm_behavior/
│   │       ├── sft.yaml            # Behavior cloning
│   │       ├── dpo.yaml            # Self-play DPO
│   │       └── grpo.yaml           # Refinement
│   │
│   ├── tasks/                      # Task-specific implementations
│   │   ├── __init__.py
│   │   ├── emotion/                # (DEPRECATED - using emotion2vec+ pre-trained)
│   │   │   └── README.md           # Migration notes
│   │   │
│   │   └── dm_behavior/            # DM behavior training
│   │       ├── __init__.py
│   │       ├── dataset.py          # Transcript/self-play data
│   │       ├── model.py            # Qwen3 + LoRA setup
│   │       ├── sft_trainer.py      # SFT on human transcripts
│   │       ├── dpo_trainer.py      # DPO on ranked pairs
│   │       ├── grpo_trainer.py     # GRPO for refinement
│   │       └── reward_model.py     # Hint quality classifier
│   │
│   ├── self_play/                  # Self-play infrastructure
│   │   ├── __init__.py
│   │   ├── player_simulator.py     # Frozen Qwen3 as player
│   │   ├── episode_generator.py    # Generate training episodes
│   │   ├── classification_teacher.py # Objective completion classifier
│   │   └── spoiler_detector.py     # Content leak detector
│   │
│   ├── experiments/                # Experiment outputs
│   └── scripts/
│       ├── train.py                # Unified training entry
│       ├── prepare_data.py
│       └── evaluate.py
│
├── components/                     # External model integrations
│   ├── index-tts/                  # IndexTTS-2 (git submodule)
│   ├── Qwen3/                      # Qwen3 reference (git submodule)
│   ├── Qwen3-ASR/                  # Qwen3-ASR (git submodule)
│   └── simplemem/                  # Memory reference implementation
│
├── data/
│   ├── game_assets/                # Story/game content
│   │   ├── characters/             # NPC definitions
│   │   ├── rules/                  # Game system rules
│   │   └── scenarios/              # Story YAML files
│   ├── dm_behavior/                # DM training data
│   │   ├── transcripts/            # Human DM transcripts
│   │   ├── self_play/              # Generated episodes
│   │   └── dpo_pairs/              # Ranked preference pairs
│   ├── emotion/                    # Emotion training data
│   ├── prompts/                    # System prompts
│   └── vector_store/               # FAISS indices
│
├── models/
│   └── checkpoints/
│       ├── asr/                    # Qwen3-ASR weights
│       ├── llm/                    # Qwen3 base + LoRA
│       ├── tts/                    # IndexTTS-2 weights
│       ├── embeddings/             # BGE embeddings
│       └── trained/                # Our trained weights
│           ├── emotion/            # emotion2vec+ (from ModelScope)
│           └── dm_lora/            # DM LoRA adapters
│
├── config.yaml                     # Global configuration
├── plan.qmd                        # Design document
└── requirements.txt
```

---

## Core Data Flow

### Inference Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                           DMAgent.process()                          │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  1. VOICE INPUT (parallel processing)                                │
│  ┌─────────────┐                                                     │
│  │ Audio Input │───┬──▶ SpeechToText ──────▶ player_text            │
│  └─────────────┘   │                                                 │
│                    └──▶ emotion2vec+ ──────▶ emotion_vector [8-dim] │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  2. CONTEXT RETRIEVAL                                                │
│  ┌───────────────────┐     ┌───────────────────────────────────────┐│
│  │  ContextManager   │     │  RAG Retriever                        ││
│  │  ┌─────────────┐  │     │  ┌─────────────┐  ┌────────────────┐ ││
│  │  │   Prefill   │  │     │  │   Embedder  │──▶  AccessControl  │ ││
│  │  │  (section)  │  │     │  └─────────────┘  └────────────────┘ ││
│  │  ├─────────────┤  │     │          │                  │        ││
│  │  │   Summary   │  │     │          ▼                  ▼        ││
│  │  │ (history)   │  │     │  ┌─────────────────────────────────┐ ││
│  │  ├─────────────┤  │     │  │  Filtered retrieval results     │ ││
│  │  │   Active    │  │     │  │  (current section only)         │ ││
│  │  │  (current)  │  │     │  └─────────────────────────────────┘ ││
│  │  └─────────────┘  │     └───────────────────────────────────────┘│
│  └───────────────────┘                                               │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  3. LLM GENERATION                                                   │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                      LLMEngine (Qwen3 + LoRA)                  │  │
│  │                                                                │  │
│  │  INPUTS:                      OUTPUTS:                         │  │
│  │  • player_text                • response_text                  │  │
│  │  • emotion_vector [8-dim]     • <MOOD:xxx> token              │  │
│  │  • context (3 layers)         • <ACTION> tokens               │  │
│  │  • RAG results                  (END_SECTION, ROLL, etc.)     │  │
│  │                                                                │  │
│  └───────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  4. OUTPUT PROCESSING                                                │
│  ┌─────────────────────┐     ┌──────────────────────────────────┐   │
│  │    ActionParser     │     │       SectionManager             │   │
│  │                     │     │                                  │   │
│  │  Parse tokens:      │────▶│  Handle state transitions:       │   │
│  │  • MOOD → emotion   │     │  • <END_SECTION> → next section  │   │
│  │  • NPC → character  │     │  • <ROLL> → dice system          │   │
│  │  • HINT → hint_lvl  │     │  • <COMBAT> → combat mode        │   │
│  │  • ACTION → game    │     │  • Update objectives             │   │
│  │                     │     │                                  │   │
│  └─────────────────────┘     └──────────────────────────────────┘   │
│            │                                                         │
│            ▼                                                         │
│  ┌─────────────────────┐                                            │
│  │    DMEmotion        │                                            │
│  │                     │                                            │
│  │  Map MOOD → TTS:    │                                            │
│  │  • calm → index 7   │                                            │
│  │  • happy → index 0  │                                            │
│  │  • ominous → idx 3  │                                            │
│  └─────────────────────┘                                            │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  5. VOICE OUTPUT                                                     │
│  ┌─────────────────────┐                                            │
│  │   TextToSpeech      │                                            │
│  │   (IndexTTS-2)      │                                            │
│  │                     │                                            │
│  │  • response_text    │──▶ audio_output                            │
│  │  • tts_emotion_idx  │                                            │
│  │  • voice_reference  │                                            │
│  │    (NPC or DM)      │                                            │
│  └─────────────────────┘                                            │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Component Specifications

### 1. Context Manager (`agent/core/context_manager.py`)

Manages the 3-layer context architecture for LLM prompting.

```python
@dataclass
class ContextLayers:
    prefill: str     # Section description, objectives, NPCs, constraints
    summary: str     # Compressed conversation history, key decisions
    active: str      # Recent dialogue turns, current player message

class ContextManager:
    """
    Manages KV-cache-aware context for efficient LLM inference.
    
    Refresh Policy:
    - Prefill: On section transition (new section content)
    - Summary: Rolling update (compress old active turns)
    - Active: Every turn (append new, evict old to summary)
    """
    
    def __init__(self, max_summary_tokens: int, max_active_tokens: int): ...
    def update_prefill(self, section: GameSection) -> None: ...
    def append_turn(self, role: str, content: str) -> None: ...
    def compress_to_summary(self) -> None: ...
    def build_prompt(self, player_input: str, rag_context: str) -> str: ...
    def on_section_transition(self, new_section: GameSection) -> None: ...
```

### 2. Action Parser (`agent/core/action_parser.py`)

Parses special tokens from LLM output.

```python
@dataclass
class ParsedOutput:
    text: str                           # Clean response text
    mood: Optional[str]                 # MOOD token value
    npc: Optional[Tuple[str, str]]      # (emotion, name) if NPC
    action: Optional[str]               # CONTINUE, END_SECTION, ROLL:skill, etc.
    hint_level: Optional[int]           # 1, 2, or 3

class ActionParser:
    """
    Extracts action tokens from LLM output.
    
    Token Format:
    - <MOOD:happy> "Response text"
    - <NPC:angry name="Villain"> "You dare defy me!"
    - <END_SECTION>
    - <ROLL:perception>
    - <HINT:2>
    """
    
    MOOD_PATTERN = r'<MOOD:(\w+)>'
    NPC_PATTERN = r'<NPC:(\w+)\s+name="([^"]+)">'
    ACTION_PATTERN = r'<(CONTINUE|END_SECTION|COMBAT|PASS)>'
    ROLL_PATTERN = r'<ROLL:(\w+)>'
    HINT_PATTERN = r'<HINT:([123])>'
    
    def parse(self, output: str) -> ParsedOutput: ...
```

### 3. Section Manager (`agent/core/section_manager.py`)

Manages game state and section progression.

```python
@dataclass
class GameSection:
    id: str
    name: str
    description: str
    objectives: List[str]
    completed_objectives: Set[str]
    npcs: List[NPCDefinition]
    visible_context: str
    hidden_solution: str
    hints: List[str]
    next_section: Optional[str]

class SectionManager:
    """
    Tracks game state and handles section transitions.
    
    Responsibilities:
    - Load story structure from YAML
    - Track objective completion
    - Handle <END_SECTION> transitions
    - Maintain persistent state (inventory, relationships)
    """
    
    def __init__(self, story_path: str): ...
    def load_story(self, yaml_path: str) -> None: ...
    def get_current_section(self) -> GameSection: ...
    def mark_objective_complete(self, objective_id: str) -> bool: ...
    def can_end_section(self) -> bool: ...
    def transition_to_next(self) -> GameSection: ...
    def get_hint(self, puzzle_id: str, level: int) -> str: ...
    def get_visible_context(self) -> str: ...  # For RAG
```

### 4. Player Emotion (`agent/emotion/player_emotion.py`)

Wrapper for emotion2vec+ inference.

> **Note**: Original MLEP approach on Qwen3-ASR did not achieve acceptable performance.
> Switched to pre-trained emotion2vec+ base model from ModelScope.

```python
class PlayerEmotionDetector:
    """
    Detects player emotion from audio using emotion2vec+ base.
    
    Maps 9-class emotion2vec+ output to our 8-dimensional vector:
    - Direct mapping: happy, angry, sad, afraid, disgusted, surprised
    - Composite: melancholic = 0.7*sad + 0.3*neutral
    - Mapping: calm = neutral
    
    Output: 8-dimensional emotion vector [0,1] each
    Indices: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    VRAM: ~1.5 GB, Latency: ~80ms
    """
    
    def __init__(self, model_size: str = "base"): ...
    def detect(self, audio_path: str) -> Dict[str, float]: ...
    def get_dominant_emotion(self, threshold: float = 0.5) -> Optional[str]: ...
    def check_frustration(self, audio_path: str, angry_threshold: float = 0.7) -> bool: ...
```

### 5. DM Emotion (`agent/emotion/dm_emotion.py`)

Maps MOOD tokens to TTS emotion indices.

```python
class DMEmotionMapper:
    """
    Maps Qwen3 MOOD tokens to IndexTTS-2 emotion indices.
    
    Narrator Mode (DM → Players):
    - calm(7), happy(0), sad(2), ominous(3), surprised(6)
    - NEVER angry (hostile to players)
    
    NPC Mode (DM → Character):
    - Full 8-emotion range allowed
    """
    
    NARRATOR_MOODS = {
        "happy": 0, "calm": 7, "sad": 2,
        "ominous": 3, "surprised": 6
    }
    
    NPC_EMOTIONS = {
        "happy": 0, "angry": 1, "sad": 2, "afraid": 3,
        "disgusted": 4, "melancholic": 5, "surprised": 6, "calm": 7
    }
    
    def map_narrator_mood(self, mood: str) -> int: ...
    def map_npc_emotion(self, emotion: str) -> int: ...
    def get_voice_reference(self, npc_name: Optional[str]) -> str: ...
```

### 6. RAG Access Control (`agent/rag/access_control.py`)

Enforces information hiding in retrieval.

```python
class AccessController:
    """
    Filters RAG results based on current game state.
    
    Rules:
    - Only current section content is retrievable
    - Future section secrets are NEVER in context
    - NPC knowledge filtered by their access level
    """
    
    def __init__(self, section_manager: SectionManager): ...
    def filter_results(
        self, 
        results: List[RetrievalResult],
        query_context: Dict
    ) -> List[RetrievalResult]: ...
    def get_allowed_sections(self) -> Set[str]: ...
    def can_access_content(self, content_id: str) -> bool: ...
```

### 7. Story Loader (`agent/game_logic/story_loader.py`)

Parses YAML story definitions.

```python
class StoryLoader:
    """
    Loads game stories from YAML format.
    
    Story Structure:
    - metadata (game_type, title, author)
    - sections (ordered chapters with objectives)
    - puzzles (visible context + hidden solution)
    - npcs (characters with knowledge access)
    - hints (progressive hints per puzzle)
    """
    
    def load(self, yaml_path: str) -> GameStory: ...
    def validate(self, story: GameStory) -> List[str]: ...  # Returns warnings
```

---

## Training Architecture

### Self-Play System (`training/self_play/`)

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Episode Generator                               │
│                                                                      │
│  ┌─────────────────────┐           ┌─────────────────────────────┐  │
│  │  Player Simulator   │           │       DM Model              │  │
│  │  (Frozen Qwen3)     │◀─────────▶│     (Qwen3 + LoRA)         │  │
│  │                     │           │                             │  │
│  │  Roleplay as player │           │  Generate responses with    │  │
│  │  • Ask questions    │           │  action tokens              │  │
│  │  • Attempt puzzles  │           │  • <MOOD:xxx>              │  │
│  │  • Express emotion  │           │  • <HINT:n>                │  │
│  │                     │           │  • <END_SECTION>           │  │
│  └─────────────────────┘           └─────────────────────────────┘  │
│                                               │                      │
│                                               ▼                      │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                  Classification Teacher                        │ │
│  │                                                                │ │
│  │  Evaluates each DM response:                                   │ │
│  │  ┌──────────────────────────────────────────────────────────┐ │ │
│  │  │  • Objective completion check                            │ │ │
│  │  │  • Spoiler detection (content leak)                      │ │ │
│  │  │  • Hint quality scoring                                  │ │ │
│  │  │  • Section timing correctness                            │ │ │
│  │  └──────────────────────────────────────────────────────────┘ │ │
│  │                                                                │ │
│  │  Outputs preference pairs for DPO:                            │ │
│  │  (good_response, bad_response, margin)                        │ │
│  └────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
```

### Training Phases

```python
# Phase 1: Behavior Cloning (SFT)
class SFTTrainer(BaseTrainer):
    """
    Train on human DM transcripts.
    Focus: Basic narration style, token format
    Data: data/dm_behavior/transcripts/
    """

# Phase 2: Self-Play (DPO)
class DPOTrainer(BaseTrainer):
    """
    Train on generated episodes with preference pairs.
    Focus: Section timing, guardrails, hint quality
    Data: data/dm_behavior/dpo_pairs/
    """

# Phase 3: Refinement (GRPO)
class GRPOTrainer(BaseTrainer):
    """
    Group Relative Policy Optimization on hard cases.
    Focus: Edge cases, player deviation handling
    Data: Hard cases from self-play
    """
```

### Reward Model (`training/tasks/dm_behavior/reward_model.py`)

```python
class HintQualityClassifier:
    """
    Scores hint responses for DPO training.
    
    Rewards:
    +1.0: Helpful hint, player progresses
    +0.5: Encouraging without revealing
    -0.5: Too vague / unhelpful
    -1.0: Almost reveals solution
    -2.0: Direct solution reveal (SPOILER!)
    0.0:  <PASS> when conditions met
    """
    
    def score_response(
        self,
        response: str,
        puzzle: PuzzleDefinition,
        player_state: PlayerState
    ) -> float: ...

class SpoilerDetector:
    """
    Fast classifier to detect content leaks.
    
    Checks if response contains:
    - Solution text (or close paraphrases)
    - Future section content
    - Information player shouldn't have yet
    """
    
    def detect_spoiler(
        self,
        response: str,
        forbidden_content: List[str]
    ) -> Tuple[bool, float]: ...  # (is_spoiler, confidence)
```

---

## Configuration Schema

### Story YAML Format

```yaml
# data/game_assets/scenarios/example_adventure.yaml

metadata:
  title: "The Lost Temple"
  game_system: "dnd5e"
  author: "DM Agent"
  version: "1.0"

sections:
  - id: "intro"
    name: "The Tavern"
    description: |
      The party gathers in the Rusty Nail tavern...
    objectives:
      - id: "meet_npc"
        description: "Meet the mysterious stranger"
        required: true
      - id: "accept_quest"
        description: "Accept the quest"
        required: true
    npcs:
      - id: "mysterious_stranger"
        name: "Hooded Figure"
        knowledge_access: ["intro", "temple_entrance"]
    visible_context: |
      A hooded figure sits alone in the corner...
    next_section: "temple_entrance"

  - id: "temple_entrance"
    name: "Temple Entrance"
    # ... more sections

puzzles:
  - id: "door_puzzle"
    section: "temple_entrance"
    visible_context: |
      Ancient symbols adorn the door...
    solution: |
      Read the symbols backwards to spell "OPEN"
    hints:
      - level: 1
        text: "The symbols seem important..."
      - level: 2
        text: "What if you read them differently?"
      - level: 3
        text: "Try reversing the word..."

npcs:
  - id: "mysterious_stranger"
    name: "Seraphina"
    personality: "Mysterious, knowledgeable, cautious"
    voice_reference: "voices/seraphina.wav"
    emotions_allowed: ["calm", "afraid", "sad"]
```

### Global Config (`config.yaml`)

```yaml
# Agent configuration
agent:
  context:
    max_prefill_tokens: 2048
    max_summary_tokens: 1024
    max_active_tokens: 512
  
  emotion:
    model_size: "base"  # Options: "seed" (~0.5GB), "base" (~1.5GB), "large" (~3GB)
    detection_threshold: 0.5
    angry_threshold: 0.7  # For <PASS> conditions
    angry_turns_for_pass: 3
  
  hints:
    time_threshold_minutes: 15  # For <PASS> conditions
    max_hints_before_pass: 3

# Model paths
models:
  llm:
    base_model: "Qwen/Qwen3-4B"
    lora_checkpoint: "models/checkpoints/trained/dm_lora/best"
  asr:
    model_path: "models/checkpoints/asr/Qwen3-ASR-1.7B"
  tts:
    model_path: "models/checkpoints/tts/IndexTTS-2"
  emotion:
    model_name: "iic/emotion2vec_plus_base"  # ModelScope model ID
  embeddings:
    model_name: "BAAI/bge-base-en-v1.5"
```

---

## Interface Contracts

### DMAgent Public API

```python
class DMAgent:
    """Main entry point for DM Agent inference."""
    
    async def initialize(self) -> None:
        """Load all models and initialize components."""
    
    async def process_turn(
        self,
        audio_input: Optional[torch.Tensor] = None,
        text_input: Optional[str] = None,
    ) -> DMResponse:
        """
        Process one turn of player-DM interaction.
        
        Returns:
            DMResponse with text, audio, action, game_state
        """
    
    def load_story(self, story_path: str) -> None:
        """Load a new game story from YAML."""
    
    def get_game_state(self) -> GameState:
        """Get current game state snapshot."""
    
    def save_session(self, path: str) -> None:
        """Save current session for resume."""
    
    def load_session(self, path: str) -> None:
        """Resume from saved session."""

@dataclass
class DMResponse:
    text: str                          # Response text (clean, no tokens)
    audio_path: Optional[str]          # Path to synthesized audio
    emotion: str                       # DM emotion used
    action: Optional[str]              # Action taken (END_SECTION, etc.)
    game_state_changed: bool           # Whether state transition occurred
    current_section: str               # Current section ID
    hint_given: Optional[int]          # Hint level if hint was given
```

---

## Implementation Priority

### Phase 1: Foundation (2 weeks)
1. `agent/core/context_manager.py` - Context layer management
2. `agent/core/action_parser.py` - Token parsing
3. `agent/core/section_manager.py` - Game state
4. `agent/game_logic/story_loader.py` - YAML parsing
5. Wire up basic inference pipeline in `dm_agent.py`

### Phase 2: Emotion Integration (3 days)
1. `agent/emotion/player_emotion.py` - emotion2vec+ wrapper (pre-trained, no training needed)
2. `agent/emotion/dm_emotion.py` - MOOD → TTS mapping
3. Integrate emotion into pipeline

> **Note**: Reduced from 1 week to 3 days. No MLEP training required - just download emotion2vec+ and implement 9→8 mapping.

### Phase 3: Training Infrastructure (2 weeks)
1. `training/self_play/player_simulator.py`
2. `training/self_play/episode_generator.py`
3. `training/self_play/classification_teacher.py`
4. `training/tasks/dm_behavior/dpo_trainer.py`

### Phase 4: Refinement (2 weeks)
1. `training/tasks/dm_behavior/grpo_trainer.py`
2. `agent/rag/access_control.py` - Information hiding
3. `agent/game_logic/hint_system.py` - Progressive hints
4. Latency optimization

---

## Testing Strategy

```
tests/
├── unit/
│   ├── test_context_manager.py
│   ├── test_action_parser.py
│   ├── test_section_manager.py
│   └── test_story_loader.py
├── integration/
│   ├── test_pipeline_e2e.py
│   ├── test_self_play.py
│   └── test_training_loop.py
└── fixtures/
    ├── sample_story.yaml
    ├── sample_transcript.json
    └── sample_audio/
```

---

*Architecture Version: 1.0*
*Last Updated: 2026-02-03*

