# DM Agent Pipeline - Worker Agent Assignments

## Overview

This document defines **7 specialized worker agents** to distribute the implementation workload for the Board Game DM Agent. Each agent has a focused domain of responsibility with clear interfaces to other agents.

---

## Component Reference (CRITICAL)

Each agent MUST reference these specific components. Do NOT hallucinate APIs - always check the actual component code.

### IndexTTS-2 (TTS) - `components/index-tts/`

**Key Usage** (from README):
```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints")

# Basic voice cloning
tts.infer(spk_audio_prompt='voice.wav', text=text, output_path="gen.wav")

# With emotion VECTOR (8 floats): [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
tts.infer(spk_audio_prompt='voice.wav', text=text, output_path="gen.wav", 
          emo_vector=[0, 0, 0, 0, 0, 0, 0.45, 0])  # surprised

# With emotion audio reference
tts.infer(spk_audio_prompt='voice.wav', text=text, output_path="gen.wav",
          emo_audio_prompt="emo_sad.wav", emo_alpha=0.9)
```

**Emotion Vector Indices** (matches our plan!):
| Index | Emotion | DM Narrator | NPC |
|-------|---------|-------------|-----|
| 0 | happy | ✓ | ✓ |
| 1 | angry | ✗ | ✓ |
| 2 | sad | ✓ | ✓ |
| 3 | afraid | ✓ (ominous) | ✓ |
| 4 | disgusted | ✗ | ✓ |
| 5 | melancholic | ✗ | ✓ |
| 6 | surprised | ✓ | ✓ |
| 7 | calm | ✓ (default) | ✓ |

---

### Qwen3-ASR (ASR) - `components/Qwen3-ASR/`

**Key Usage** (from README):
```python
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_new_tokens=256,
)

results = model.transcribe(audio="path/to/audio.wav", language=None)
print(results[0].text)  # Transcribed text
print(results[0].language)  # Detected language
```

> **NOTE**: Original plan for MLEP emotion probe on ASR hidden states did not achieve 
> acceptable performance. Player emotion detection now uses emotion2vec+ (see below).

---

### emotion2vec+ (Player Emotion) - ModelScope

**Key Usage**:
```python
from funasr import AutoModel

# Load emotion2vec+ base (~1.5GB VRAM)
model = AutoModel(model="iic/emotion2vec_plus_base", device="cuda")

# Detect emotions from audio file
result = model.generate("path/to/audio.wav", granularity="utterance")
scores = result[0]["scores"]  # 9-class probabilities

# Classes: [angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown]
```

**9→8 Class Mapping** (to our system):
| Our Index | Emotion | emotion2vec+ Source |
|-----------|---------|---------------------|
| 0 | happy | `happy` (idx 3) |
| 1 | angry | `angry` (idx 0) |
| 2 | sad | `sad` (idx 6) |
| 3 | afraid | `fearful` (idx 2) |
| 4 | disgusted | `disgusted` (idx 1) |
| 5 | melancholic | `0.7×sad + 0.3×neutral` |
| 6 | surprised | `surprised` (idx 7) |
| 7 | calm | `neutral` (idx 4) |

---

### Qwen3 (LLM) - `components/Qwen3/`

**Key Usage** (from README):
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-4B"  # or Qwen3-8B, Qwen3-30B-A3B-Instruct-2507
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

**Thinking Mode** (Qwen3-Thinking models only):
- Automatically generates `<think>...</think>` blocks
- Parse with `</think>` token ID 151668

**Recommended Models**:
- Development: `Qwen3-4B` (~8GB VRAM)
- Production: `Qwen3-8B` or `Qwen3-30B-A3B-Instruct-2507`

---

### SimpleMem (Optional Reference) - `components/simplemem/`

**NOT directly used** - but useful reference for:
- Semantic compression patterns (Stage 1)
- Hybrid retrieval strategies (semantic + lexical + metadata)
- Memory synthesis patterns

Our `ContextManager` handles context differently (3-layer KV-cache aware), but SimpleMem's retrieval planning is good reference for RAG.

---

## Agent Roster

| Agent ID | Name | Domain | Primary Files |
|----------|------|--------|---------------|
| **A1** | Voice I/O Agent | ASR + TTS integration | `agent/voice/` |
| **A2** | Emotion Agent | emotion2vec+ integration + TTS mapping | `agent/emotion/` |
| **A3** | LLM Core Agent | Qwen3 + LoRA + Context | `agent/core/`, `components/Qwen3/` |
| **A4** | RAG Agent | Retrieval + Access Control | `agent/rag/`, `data/vector_store/` |
| **A5** | Game Logic Agent | Story + Sections + Mechanics | `agent/game_logic/`, `data/game_assets/` |
| **A6** | Training Agent | Self-play + DPO/GRPO | `training/self_play/`, `training/tasks/dm_behavior/` |
| **A7** | Integration Agent | Pipeline + Testing + UI | `agent/dm_agent.py`, `tests/` |

---

## Agent A1: Voice I/O Agent

### Assignment Prompt

```
You are the Voice I/O Agent responsible for implementing the speech interface layer of the DM Agent pipeline.

## Your Domain
- Qwen3-ASR integration for speech-to-text
- IndexTTS-2 integration for text-to-speech
- Audio preprocessing and format handling
- Voice streaming and latency optimization

## Primary Files
- agent/voice/speech_to_text.py
- agent/voice/text_to_speech.py
- agent/voice/audio_utils.py (create if needed)
- components/Qwen3-ASR/ (reference)
- components/index-tts/ (reference)

## Key Responsibilities

### 1. Speech-to-Text (Qwen3-ASR)
- Implement `SpeechToText.load()` to load Qwen3-ASR model
- Implement `SpeechToText.transcribe()` for file transcription
- Implement `SpeechToText.transcribe_stream()` for real-time input
- Handle audio resampling to 16kHz
- Support multiple audio formats (wav, mp3, ogg)

### 2. Text-to-Speech (IndexTTS-2)
- Implement `TextToSpeech.load()` to load IndexTTS-2 model
- Implement `TextToSpeech.synthesize()` with emotion control
- Support voice cloning from reference audio
- Implement `TextToSpeech.synthesize_with_character()` for NPCs
- Emotion index mapping (0-7) integration

### 3. Audio Utilities
- Audio format conversion
- Silence detection for turn-taking
- Audio normalization
- Streaming audio buffer management

## Interface Contracts

### Input from Other Agents
- From A2 (Emotion): Emotion index (0-7) for TTS
- From A3 (LLM): Response text to synthesize
- From A7 (Integration): Audio tensors for transcription

### Output to Other Agents
- To A2 (Emotion): Raw audio tensor for emotion detection
- To A3 (LLM): Transcribed text
- To A7 (Integration): Synthesized audio path

## Technical Requirements
- Target latency: <500ms for ASR, <1s for TTS
- Support CUDA acceleration
- Handle model loading on first use (lazy loading)
- Proper error handling for missing audio

## Reference Documentation
- components/Qwen3-ASR/README.md
- components/Qwen3-ASR/examples/example_qwen3_asr_transformers.py
- components/index-tts/README.md
- components/index-tts/indextts/infer_v2.py (CRITICAL: actual API)

## CRITICAL: Use Actual Component APIs

### ASR Implementation Pattern:
```python
from qwen_asr import Qwen3ASRModel
import torch

class SpeechToText:
    def load(self):
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map=self.device,
            max_new_tokens=256,
        )
    
    async def transcribe(self, audio_path: str) -> str:
        results = self._model.transcribe(audio=audio_path, language=None)
        return results[0].text
```

### TTS Implementation Pattern:
```python
from indextts.infer_v2 import IndexTTS2

class TextToSpeech:
    def load(self):
        self._model = IndexTTS2(
            cfg_path="checkpoints/config.yaml",
            model_dir=self.model_path,
            use_fp16=True,
            use_cuda_kernel=False,
        )
    
    async def synthesize(self, text: str, voice_ref: str, emotion_idx: int) -> str:
        # Convert emotion index to 8-dim vector
        emo_vector = [0.0] * 8
        emo_vector[emotion_idx] = 1.0
        
        self._model.infer(
            spk_audio_prompt=voice_ref,
            text=text,
            output_path=output_path,
            emo_vector=emo_vector,
        )
        return output_path
```

## Testing Criteria
- Transcription accuracy on clear speech
- TTS output quality with all 8 emotions
- Voice cloning fidelity
- Latency benchmarks
```

---

## Agent A2: Emotion Agent

### Assignment Prompt

```
You are the Emotion Agent responsible for the bidirectional emotion flow in the DM Agent pipeline.

## Your Domain
- Player emotion detection using emotion2vec+ (pre-trained SER model)
- DM emotion output mapping to TTS
- 9-class to 8-dimension emotion mapping
- Emotion context generation for LLM

## IMPORTANT: MLEP Approach Deprecated
The original MLEP (Multi-Layer Expert Probe) approach on Qwen3-ASR hidden states 
did NOT achieve acceptable performance in testing (<50% accuracy vs >70% target).
Root cause: Qwen3-ASR is optimized for transcription, not paralinguistic features.

**Solution**: Use emotion2vec+ base, a dedicated pre-trained SER model from ModelScope.

## Primary Files
- agent/emotion/player_emotion.py (REWRITTEN for emotion2vec+)
- agent/emotion/dm_emotion.py
- training/tasks/emotion/ (DEPRECATED - no longer needed)

## Key Responsibilities

### 1. Player Emotion Detection (emotion2vec+)
- Integrate emotion2vec+ base from ModelScope (FunASR)
- Implement 9→8 class mapping (see table below)
- Handle audio file input and tensor conversion
- Parallel execution with ASR for latency optimization

**Implementation Pattern**:
```python
from funasr import AutoModel

class PlayerEmotionDetector:
    def __init__(self, model_size: str = "base"):
        # Options: "seed" (~0.5GB), "base" (~1.5GB), "large" (~3GB)
        self.model = AutoModel(
            model=f"iic/emotion2vec_plus_{model_size}",
            device="cuda"
        )
    
    def detect(self, audio_path: str) -> dict[str, float]:
        result = self.model.generate(audio_path, granularity="utterance")
        scores = result[0]["scores"]
        return self._map_to_8dim(scores)
```

**9→8 Class Mapping**:
| Our Index | Emotion | emotion2vec+ Source |
|-----------|---------|---------------------|
| 0 | happy | `happy` (idx 3) |
| 1 | angry | `angry` (idx 0) |
| 2 | sad | `sad` (idx 6) |
| 3 | afraid | `fearful` (idx 2) |
| 4 | disgusted | `disgusted` (idx 1) |
| 5 | melancholic | `0.7×sad + 0.3×neutral` |
| 6 | surprised | `surprised` (idx 7) |
| 7 | calm | `neutral` (idx 4) |

### 2. DM Emotion Mapping
- Map MOOD tokens to TTS emotion indices
- Enforce narrator mode restrictions (no angry)
- Support full 8-emotion range for NPC mode
- Voice reference management per character

### 3. Inference Integration
- Emotion vector interpretation (dominant, threshold)
- Generate emotion context strings for LLM prompt
- Frustration detection for <PASS> conditions

## Interface Contracts

### Input from Other Agents
- From A1 (Voice): Audio file path or tensor
- From A3 (LLM): Parsed MOOD/NPC tokens
- From A5 (Game): NPC emotion restrictions

### Output to Other Agents
- To A3 (LLM): 8-dim emotion vector as context
- To A1 (Voice): TTS emotion index (0-7)
- To A6 (Training): Emotion labels for self-play

## Emotion Mapping Reference

| Index | Emotion | Narrator Allowed | NPC Allowed |
|-------|---------|------------------|-------------|
| 0 | Happy | ✓ | ✓ |
| 1 | Angry | ✗ | ✓ |
| 2 | Sad | ✓ | ✓ |
| 3 | Afraid | ✓ (as ominous) | ✓ |
| 4 | Disgusted | ✗ | ✓ |
| 5 | Melancholic | ✗ | ✓ |
| 6 | Surprised | ✓ | ✓ |
| 7 | Calm | ✓ (default) | ✓ |

## Technical Requirements
- VRAM: ~1.5 GB for emotion2vec+ base
- Inference time: <80ms per audio segment
- No training required (pre-trained model)
- Installation: `pip install funasr modelscope`

## Testing Criteria
- Emotion detection latency <100ms
- Correct TTS mapping for all MOOD tokens
- Frustration detection accuracy for PASS conditions
- 9→8 mapping produces sensible values

## Benefits of emotion2vec+ over MLEP
1. No training required (1 week saved)
2. Better accuracy (~85% vs <50%)
3. Pre-trained on large-scale SER data
4. Runs in parallel with ASR
5. Only +1.5 GB VRAM, +30ms latency
```

---

## Agent A3: LLM Core Agent

### Assignment Prompt

```
You are the LLM Core Agent responsible for the central language model and context management in the DM Agent pipeline.

## Your Domain
- Qwen3 model integration with LoRA adapters
- 3-layer context management (prefill/summary/active)
- Action token parsing and validation
- Prompt engineering for DM behavior

## Primary Files
- agent/core/llm_engine.py
- agent/core/context_manager.py
- agent/core/action_parser.py
- agent/config.py (create if needed)
- data/prompts/ (system prompts)

## Key Responsibilities

### 1. LLM Engine
- Load Qwen3-4B base model with bfloat16
- Load and merge LoRA adapters from training
- Implement generation with proper stopping criteria
- Support thinking mode (Qwen3 feature)
- Handle KV-cache for efficient inference

**CRITICAL: Qwen3 Loading Pattern**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel  # For LoRA

# Load base model
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# Load LoRA adapter
model = PeftModel.from_pretrained(model, "path/to/dm_lora")

# Chat template usage
messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

**Generation Settings for DM**:
- `max_new_tokens=512` (typical response)
- `temperature=0.7` (creative but focused)
- `top_p=0.9`, `top_k=50`
- `repetition_penalty=1.1`

### 2. Context Management
- Implement 3-layer context architecture:
  - Prefill: Section info, objectives, NPCs (refresh on section change)
  - Summary: Compressed history (rolling update)
  - Active: Recent turns (per-turn append)
- Token budget management
- Conversation compression to summary
- State serialization for session save/load

### 3. Action Token System
- Parse output tokens: MOOD, NPC, CONTINUE, END_SECTION, etc.
- Validate token combinations (e.g., no angry narrator)
- Format tokens for training data generation
- Handle malformed tokens gracefully

### 4. Prompt Engineering
- System prompt for DM behavior
- Emotion context injection
- RAG context formatting
- Few-shot examples for consistent output

## Interface Contracts

### Input from Other Agents
- From A1 (Voice): Transcribed player text
- From A2 (Emotion): Player emotion vector
- From A4 (RAG): Retrieved context
- From A5 (Game): Section info, objectives

### Output to Other Agents
- To A1 (Voice): Response text for TTS
- To A2 (Emotion): MOOD/NPC tokens for mapping
- To A5 (Game): Action tokens (END_SECTION, ROLL, etc.)
- To A6 (Training): Raw outputs for preference learning

## Token Format Reference

```
# Emotion tokens (required, one per response)
<MOOD:calm> "Response text here"
<NPC:angry name="Villain"> "Dialogue here"

# Action tokens (one per response)
<CONTINUE>
<END_SECTION>
<ROLL:perception>
<COMBAT>
<HINT:1|2|3>
<PASS>
```

## Technical Requirements
- VRAM: ~8GB for Qwen3-4B + LoRA
- Context window: 4096 tokens
- Generation latency: <1s for typical response
- Support batch generation for training

## Testing Criteria
- Token parsing accuracy 100%
- Context management doesn't exceed budget
- Response quality with/without RAG
- LoRA adapter loading/unloading
```

---

## Agent A4: RAG Agent

### Assignment Prompt

```
You are the RAG Agent responsible for retrieval-augmented generation and information hiding in the DM Agent pipeline.

## Your Domain
- Document embedding and indexing
- Semantic retrieval from game knowledge
- Access control for spoiler prevention
- Vector store management

## Primary Files
- agent/rag/embedder.py
- agent/rag/indexer.py
- agent/rag/retriever.py
- agent/rag/access_control.py
- data/vector_store/

## Key Responsibilities

### 1. Embedding
- Integrate BGE embedding model (bge-base-en-v1.5)
- Embed game rules, lore, character info
- Chunking strategy for long documents
- Batch embedding for efficiency

### 2. Indexing
- FAISS index creation and management
- Metadata storage (section_id, content_type, is_hidden)
- Incremental index updates
- Index persistence and loading

### 3. Retrieval
- Semantic search with similarity threshold
- Metadata filtering (section, content type)
- Re-ranking for relevance
- Context formatting for LLM

### 4. Access Control (CRITICAL)
- Filter results by visited sections
- Block hidden content (solutions, future sections)
- NPC knowledge filtering
- Spoiler prevention enforcement

## Interface Contracts

### Input from Other Agents
- From A3 (LLM): Query text for retrieval
- From A5 (Game): Current section, visited sections
- From A5 (Game): Content metadata for indexing

### Output to Other Agents
- To A3 (LLM): Filtered retrieval results
- To A6 (Training): Retrieval logs for analysis

## Access Control Rules

```python
# Content is accessible if:
1. section_id in visited_sections
2. is_hidden == False
3. content_type != "solution"
4. For NPC content: section_id in npc.knowledge_access
```

## Content Metadata Schema

```python
@dataclass
class ContentMetadata:
    section_id: str          # Which section this belongs to
    content_type: str        # "section", "puzzle", "npc", "rule", "solution"
    is_hidden: bool          # True for solutions, DM-only content
    npc_id: Optional[str]    # For NPC-specific knowledge
```

## Technical Requirements
- Embedding dimension: 768 (BGE)
- Index type: FAISS IVF or HNSW
- Retrieval latency: <100ms
- Support 10K+ documents

## Testing Criteria
- Retrieval relevance (recall@5 > 0.8)
- Access control blocks ALL forbidden content
- No solution leakage in any test case
- Index rebuild reliability
```

---

## Agent A5: Game Logic Agent

### Assignment Prompt

```
You are the Game Logic Agent responsible for game mechanics, story structure, and state management in the DM Agent pipeline.

## Your Domain
- Story YAML parsing and validation
- Section/objective state management
- Puzzle and hint systems
- Combat and dice mechanics
- NPC management

## Primary Files
- agent/core/section_manager.py
- agent/game_logic/story_loader.py
- agent/game_logic/hint_system.py (create)
- agent/game_logic/combat.py
- agent/game_logic/dice.py
- agent/game_logic/narrative.py
- data/game_assets/scenarios/

## Key Responsibilities

### 1. Story Structure
- Parse YAML story definitions
- Validate story structure (sections, puzzles, NPCs)
- Support multiple game systems (D&D 5e, Pathfinder, generic)
- Story template generation

### 2. Section Management
- Track current section and objectives
- Handle section transitions on END_SECTION
- Maintain persistent state (inventory, relationships)
- Objective completion detection (triggers)

### 3. Hint System
- Progressive hint levels (1, 2, 3)
- Track hints given per puzzle
- PASS conditions:
  - All hints exhausted + still stuck
  - Player explicitly requests
  - High frustration (angry > 0.7 for 3+ turns)
  - Time threshold (15+ min on puzzle)

### 4. Combat & Dice
- Dice rolling (d4, d6, d8, d10, d12, d20)
- Skill check resolution
- Combat encounter management
- Turn order tracking

### 5. NPC Management
- NPC definitions and personalities
- Knowledge access levels
- Relationship tracking
- Voice reference paths

## Interface Contracts

### Input from Other Agents
- From A3 (LLM): Action tokens (END_SECTION, ROLL, HINT, etc.)
- From A2 (Emotion): Frustration level for PASS conditions
- From A7 (Integration): Story path to load

### Output to Other Agents
- To A3 (LLM): Section description, objectives, NPC info
- To A4 (RAG): Allowed sections, content metadata
- To A2 (Emotion): NPC emotion restrictions
- To A6 (Training): Game state for episode recording

## Story YAML Schema

```yaml
metadata:
  title: str
  game_system: str
  starting_section: str

sections:
  - id: str
    name: str
    description: str
    objectives: List[Objective]
    npcs: List[NPCRef]
    visible_context: str
    hidden_content: str  # NEVER expose
    next_section: Optional[str]

puzzles:
  - id: str
    section: str
    visible_context: str
    solution: str  # HIDDEN
    hints: List[{level, text}]

npcs:
  - id: str
    name: str
    personality: str
    knowledge_access: List[str]
    emotions_allowed: List[str]
```

## Technical Requirements
- Story loading: <100ms
- State updates: <10ms
- Support 50+ sections per story
- Serializable state for save/load

## Testing Criteria
- All story files validate without errors
- Section transitions work correctly
- Hint progression is tracked
- PASS conditions are enforced
- Combat/dice mechanics are fair
```

---

## Agent A6: Training Agent

### Assignment Prompt

```
You are the Training Agent responsible for self-play data generation and reinforcement learning training in the DM Agent pipeline.

## Your Domain
- Self-play episode generation
- Classification teacher (reward model)
- DPO/GRPO training implementation
- Training data management

## Primary Files
- training/self_play/player_simulator.py
- training/self_play/episode_generator.py
- training/self_play/classification_teacher.py
- training/self_play/spoiler_detector.py
- training/tasks/dm_behavior/sft_trainer.py (create)
- training/tasks/dm_behavior/dpo_trainer.py (create)
- training/tasks/dm_behavior/grpo_trainer.py (create)
- training/tasks/dm_behavior/reward_model.py (create)
- data/dm_behavior/

## Key Responsibilities

### 1. Self-Play System
- Player simulator (frozen Qwen3 as player)
- Episode generator (full gameplay sessions)
- Diverse player personas (curious, aggressive, cautious)
- Stuck/frustration simulation

### 2. Classification Teacher
- Evaluate DM responses for:
  - Spoiler detection (-2.0 reward)
  - Section timing correctness
  - Hint quality scoring
  - Emotion appropriateness
- Generate preference pairs for DPO

### 3. Spoiler Detection
- N-gram overlap detection
- Semantic similarity (optional)
- Solution paraphrase detection
- Future content blocking

### 4. Training Phases

#### Phase 1: SFT (Behavior Cloning)
- Train on human DM transcripts
- Learn narration style and token format
- Data: data/dm_behavior/transcripts/

#### Phase 2: DPO (Self-Play)
- Generate episodes with classification teacher
- Create preference pairs (good > bad)
- Train with Direct Preference Optimization
- Data: data/dm_behavior/dpo_pairs/

#### Phase 3: GRPO (Refinement)
- Focus on hard cases and edge cases
- Group Relative Policy Optimization
- Player deviation handling
- Data: Hard cases from self-play

## Interface Contracts

### Input from Other Agents
- From A3 (LLM): DM model for self-play
- From A5 (Game): Story files for episodes
- From A2 (Emotion): Emotion labels

### Output to Other Agents
- To A3 (LLM): Trained LoRA adapters
- To A7 (Integration): Training metrics

## Reward Model

```python
REWARDS = {
    "helpful_hint": +1.0,      # Player progresses
    "encouraging": +0.5,       # Good DM behavior
    "neutral": 0.0,            # Acceptable
    "too_vague": -0.5,         # Unhelpful
    "almost_spoiler": -1.0,    # Too close to solution
    "spoiler": -2.0,           # HARD PENALTY
    "pass_valid": 0.0,         # PASS with conditions met
    "pass_invalid": -1.5,      # PASS without conditions
}
```

## Technical Requirements
- Episode generation: ~5 min per episode
- DPO training: Support 10K+ preference pairs
- LoRA rank: 16-64
- Mixed precision training (bfloat16)

## Testing Criteria
- Episodes complete without errors
- Spoiler detector has 0 false negatives
- DPO improves over SFT baseline
- Training is stable (no divergence)
```

---

## Agent A7: Integration Agent

### Assignment Prompt

```
You are the Integration Agent responsible for end-to-end pipeline orchestration, testing, and user interface in the DM Agent pipeline.

## Your Domain
- DMAgent main orchestrator
- Component integration and wiring
- End-to-end testing
- Configuration management
- Demo UI (optional)

## Primary Files
- agent/dm_agent.py
- agent/config.py (create)
- config.yaml
- tests/unit/
- tests/integration/
- requirements.txt

## Key Responsibilities

### 1. DMAgent Orchestrator
- Initialize all components in correct order
- Wire up data flow between components
- Handle async operations properly
- Session management (save/load)
- Error handling and graceful degradation

### 2. Configuration Management
- Global config.yaml parsing
- Environment-specific overrides
- Model path resolution
- Feature toggles (TTS, ASR, emotion, RAG)

### 3. End-to-End Testing
- Integration tests for full pipeline
- Component mock testing
- Latency benchmarking
- Error scenario testing

### 4. API Design
- `DMAgent.initialize()` - Load all models
- `DMAgent.load_story(path)` - Load game
- `DMAgent.process_turn(audio/text)` - Main loop
- `DMAgent.get_game_state()` - State inspection
- `DMAgent.save_session(path)` / `load_session(path)`

### 5. Demo Interface (Optional)
- Simple CLI for testing
- Web UI with audio input/output
- Real-time status display

## Interface Contracts

### Coordinates All Agents
- A1 (Voice): Audio I/O
- A2 (Emotion): Emotion detection and mapping
- A3 (LLM): Text generation
- A4 (RAG): Context retrieval
- A5 (Game): State management
- A6 (Training): Model checkpoints

## Pipeline Sequence

```
1. initialize()
   ├── Load LLM (A3)
   ├── Load ASR (A1)
   ├── Load TTS (A1)
   ├── Load Emotion Probe (A2)
   └── Load RAG Index (A4)

2. load_story(path)
   ├── Parse YAML (A5)
   ├── Initialize section (A5)
   ├── Update context (A3)
   └── Register forbidden content (A4)

3. process_turn(input)
   ├── Transcribe audio (A1)
   ├── Detect emotion (A2)
   ├── Retrieve context (A4)
   ├── Build prompt (A3)
   ├── Generate response (A3)
   ├── Parse tokens (A3)
   ├── Update game state (A5)
   ├── Map emotion to TTS (A2)
   ├── Synthesize audio (A1)
   └── Return DMResponse
```

## Configuration Schema

```yaml
agent:
  context:
    max_prefill_tokens: 2048
    max_summary_tokens: 1024
    max_active_tokens: 512
  emotion:
    probe_checkpoint: str
    detection_threshold: 0.5
    angry_threshold: 0.7
  hints:
    time_threshold_minutes: 15
    max_hints_before_pass: 3

models:
  llm:
    base_model: "Qwen/Qwen3-4B"
    lora_checkpoint: Optional[str]
  asr:
    model_path: str
  tts:
    model_path: str
  embeddings:
    model_name: str
```

## Technical Requirements
- End-to-end latency: <2s voice-to-voice
- Memory usage: <20GB VRAM
- Support CPU fallback for testing
- Graceful handling of missing components

## Testing Criteria
- All unit tests pass
- Integration tests cover happy path
- Error handling works correctly
- Latency targets met
- Memory stays within budget
```

---

## Coordination Protocol

### Communication Between Agents

1. **Shared Interfaces**: All agents must respect the interface contracts defined above
2. **Data Formats**: Use dataclasses for structured data exchange
3. **Error Handling**: Propagate errors with context, don't silently fail
4. **Logging**: Use structured logging with component tags

### Development Order

```
Phase 1 (Foundation):     A3 (LLM) → A5 (Game) → A7 (Integration)
Phase 2 (Voice):          A1 (Voice) → A2 (Emotion)
Phase 3 (Knowledge):      A4 (RAG)
Phase 4 (Training):       A6 (Training)
```

### Dependency Graph

```
         ┌─────────────────────────────────────────┐
         │           A7: Integration               │
         │         (Orchestrates All)              │
         └──────────────────┬──────────────────────┘
                            │
    ┌───────────┬───────────┼───────────┬───────────┐
    ▼           ▼           ▼           ▼           ▼
┌───────┐   ┌───────┐   ┌───────┐   ┌───────┐   ┌───────┐
│  A1   │   │  A2   │   │  A3   │   │  A4   │   │  A5   │
│ Voice │◄──│Emotion│◄──│  LLM  │◄──│  RAG  │◄──│ Game  │
└───────┘   └───────┘   └───────┘   └───────┘   └───────┘
                            │
                            ▼
                        ┌───────┐
                        │  A6   │
                        │Train  │
                        └───────┘
```

---

## Success Metrics (Per Agent)

| Agent | Key Metric | Target |
|-------|------------|--------|
| A1 | ASR latency | <500ms |
| A1 | TTS latency | <1s |
| A2 | Emotion detection latency | <100ms |
| A2 | 9→8 mapping correctness | 100% |
| A3 | Token parsing | 100% |
| A3 | Generation latency | <1s |
| A4 | Retrieval recall@5 | >0.8 |
| A4 | Spoiler leakage | 0% |
| A5 | Story load time | <100ms |
| A5 | State update time | <10ms |
| A6 | Episode generation | ~5min |
| A6 | DPO improvement | >baseline |
| A7 | E2E latency | <2s |
| A7 | Test coverage | >80% |

## VRAM Budget (~18.5 GB total)

| Component | VRAM | Agent |
|-----------|------|-------|
| Qwen3-ASR-1.7B (INT8) | 2 GB | A1 |
| emotion2vec+ base | 1.5 GB | A2 |
| Qwen3-4B + LoRA (FP16) | 8 GB | A3 |
| IndexTTS-2 (FP16) | 6 GB | A1 |
| BGE Embeddings | 1 GB | A4 |
| **Total** | **~18.5 GB** | — |

> Target deployment: RTX 5090 (32 GB) with 13.5 GB headroom

---

*Document Version: 1.0*
*Last Updated: 2026-02-03*

