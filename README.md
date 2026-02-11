# Board Game DM Agent

An AI-powered **Dungeon Master Agent** that guides players through tabletop RPG stories using voice interaction, emotion-aware responses, and adaptive story progression.

## Overview

A unified DM Agent that accepts any game's story structure as input and learns to guide players through sections without spoiling future content. The system uses voice-first interaction (ASR → LLM → TTS), detects player emotions, and trains via self-play to learn proper section timing.

## Key Features

- **Voice-First Interaction**: Speech-to-text → LLM reasoning → Text-to-speech pipeline
- **Emotion-Aware Responses**: Detects player emotions via emotion2vec+ and adapts DM tone
- **Game-Agnostic Progression**: Story sections with objectives; model learns `<END_SECTION>` token timing
- **Information Hiding**: RAG with access control prevents spoiling future story content
- **Self-Play Training**: Classification teacher + DPO/GRPO for learning DM behavior
- **Intent-Aware Tool Use**: STAR-based function calling for structured agent actions and intent cognition

## Architecture

```
Player Voice → ASR → Context Manager → Qwen3 + LoRA → Action Parser
                          ↑                                    ↓
                    RAG (sections)              MOOD tokens → TTS → DM Voice
                    Game State                  END_SECTION → Section Manager
                    Player Emotion              TOOL_CALL  → Tool Agent (STAR)
```

### Modules

| Module | Description |
|--------|-------------|
| `agent/core/` | LLM engine (Qwen3 + LoRA), context management, action parsing |
| `agent/emotion/` | Player emotion detection, DM emotion mapping |
| `agent/game_logic/` | Combat system, dice rolling, narrative engine |
| `agent/rag/` | Retrieval-augmented generation with access control |
| `agent/voice/` | ASR and TTS integration |
| `training/` | Self-play training, DPO/GRPO, classification teacher |
| `components/` | External models (Qwen3, IndexTTS-2, emotion2vec+) |

## Component References

### Language Model

| Component | Description | Reference |
|-----------|-------------|-----------|
| **Qwen3-4B** | Base LLM for DM reasoning and dialogue generation | Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115, 2024. [[paper]](https://arxiv.org/abs/2412.15115) [[model]](https://huggingface.co/Qwen/Qwen3-4B) |
| **LoRA** | Parameter-efficient fine-tuning for domain adaptation | Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. arXiv:2106.09685. [[paper]](https://arxiv.org/abs/2106.09685) |

### Speech & Voice

| Component | Description | Reference |
|-----------|-------------|-----------|
| **Qwen3-ASR** | Automatic speech recognition for player voice input | Qwen Team. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024. [[paper]](https://arxiv.org/abs/2407.10759) |
| **IndexTTS-2** | Zero-shot voice cloning and emotional text-to-speech | IndexTeam. *IndexTTS: An Industrial-Level Text-to-Speech System*. 2025. [[repo]](https://github.com/index-labs/index-tts) |

### Emotion Recognition

| Component | Description | Reference |
|-----------|-------------|-----------|
| **emotion2vec+** | Speech emotion recognition from audio features | Ma, Z. et al. *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation*. ACL 2024 Findings. arXiv:2312.15185. [[paper]](https://arxiv.org/abs/2312.15185) [[model]](https://huggingface.co/emotion2vec) |

### Tool Use & Intent Cognition

| Component | Description | Reference |
|-----------|-------------|-----------|
| **STAR** | Similarity-guided Teacher-Assisted Refinement for training super-tiny function calling models; enables structured tool use and intent recognition in resource-constrained settings | Ni, J. et al. *STAR: Similarity-guided Teacher-Assisted Refinement for Super-Tiny Function Calling Models*. arXiv:2602.03022, 2026. [[paper]](https://arxiv.org/abs/2602.03022) [[code]](https://github.com/Qwen-Applications/STAR) |

The [STAR framework](https://arxiv.org/abs/2602.03022) (Alibaba, 2026) is explored as a potential approach for the DM agent's **tool calling** and **intent cognition** pipeline. STAR combines Constrained Knowledge Distillation (CKD) with Similarity-guided RL (Sim-RL) to transfer large model capabilities into super-tiny models (0.6B–1.7B). Key innovations:

- **CKD**: Augments top-k forward KL divergence with regularization to suppress confidently incorrect predictions while preserving exploration capacity for RL
- **Sim-RL**: Fine-grained similarity-based reward (instead of binary success/failure) that provides continuous signal for multi-solution tasks like function calling

For the DM agent, STAR powers a **player directive → intent classification → function call** pipeline that maps natural language commands to structured game actions:

#### Intent Taxonomy & Tool Routing

| Intent Class | Example Player Directives | Routed Function Call |
|-------------|---------------------------|---------------------|
| `PROGRESSION` | "Let's move on", "Next chapter", "We're done here" | `section_manager.advance(reason=...)` |
| `HINT_REQUEST` | "Give us a hint", "What should we do?", "I'm stuck" | `rag.retrieve(query=..., hint_level=...)` → reasoning model |
| `COMBAT_ACTION` | "I attack the goblin", "Cast fireball" | `combat.execute(action=..., target=...)` |
| `DICE_ROLL` | "Roll for perception", "I roll a d20" | `dice.roll(type=..., modifier=..., skill=...)` |
| `EXPLORATION` | "I search the room", "Look around" | `narrative.describe(location=..., detail=...)` |
| `QUESTION` | "What's in my inventory?", "How much HP do I have?" | `game_state.query(field=...)` |
| `META` | "Pause the game", "Save progress", "Recap" | `session.control(command=...)` |
| `DIALOGUE` | "I talk to the merchant", "Persuade the guard" | `narrative.dialogue(npc=..., approach=...)` |

#### Why STAR for Intent Classification

1. **Multi-solution tolerance**: "Let's move on" and "I think we're done with this part" should both map to `PROGRESSION` — STAR's Sim-RL partial credit handles natural language variation
2. **Hint escalation**: `HINT_REQUEST` routes to a reasoning chain (via RAG) with tiered hint levels — the model must decide *how much* to reveal without spoiling, which is a nuanced function call with optional parameters
3. **On-device feasibility**: A STAR-trained 0.6B intent classifier runs alongside the main Qwen3-4B DM model without significant VRAM overhead, keeping the full pipeline deployable on consumer GPUs
4. **Edge case handling**: Players frequently give ambiguous commands ("I try the door") that span multiple intents — Sim-RL's continuous reward trains the model to pick the most contextually appropriate route

### Retrieval & Memory

| Component | Description | Reference |
|-----------|-------------|-----------|
| **RAG** | Retrieval-Augmented Generation with section-based access control | Lewis, P. et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020. arXiv:2005.11401. [[paper]](https://arxiv.org/abs/2005.11401) |

### Training Methods

| Method | Description | Reference |
|--------|-------------|-----------|
| **DPO** | Direct Preference Optimization for aligning DM behavior | Rafailov, R. et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. arXiv:2305.18290. [[paper]](https://arxiv.org/abs/2305.18290) |
| **GRPO** | Group Relative Policy Optimization for multi-turn dialogue | Shao, Z. et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024. [[paper]](https://arxiv.org/abs/2402.03300) |
| **Self-Play** | Agent plays against simulated players to learn section timing | Silver, D. et al. *Mastering the Game of Go without Human Knowledge*. Nature 550, 354–359, 2017. [[paper]](https://doi.org/10.1038/nature24270) |

## Project Structure

```
broad_game/
├── agent/                    # Inference Pipeline
│   ├── core/                 # LLM engine, context, action parsing
│   ├── emotion/              # Player emotion → DM emotion mapping
│   ├── game_logic/           # Combat, dice, narrative, story loader
│   ├── rag/                  # Retrieval with access control
│   └── voice/                # ASR + TTS integration
├── training/                 # Training Pipeline
│   ├── common/               # Base trainer, data utils, metrics
│   ├── configs/              # Training configurations (YAML)
│   ├── self_play/            # Episode generator, player simulator
│   ├── tasks/                # Task-specific training (emotion, DM behavior)
│   └── scripts/              # Data preparation, training launcher
├── components/               # External Models (not in repo)
│   ├── Qwen3/                # Base LLM weights
│   ├── Qwen3-ASR/            # ASR model
│   ├── index-tts/            # TTS model
│   └── simplemem/            # Memory module
├── config.yaml               # Main configuration
├── ARCHITECTURE.md           # Detailed system design
└── plan.qmd                  # Project planning document
```

## Project Status

🚧 **Work in Progress** — Architecture designed, core modules under development.

### Roadmap

- [x] Architecture design and module specification
- [x] Core agent pipeline structure
- [x] Emotion subsystem (emotion2vec+ integration)
- [ ] Voice pipeline integration (ASR + TTS)
- [ ] RAG with section-based access control
- [ ] STAR-based tool calling for intent cognition
- [ ] Self-play training loop
- [ ] DPO/GRPO alignment

## Setup

```bash
pip install -r requirements.txt

# Download model components (not included in repo — see components/ for details)
# Qwen3-4B: https://huggingface.co/Qwen/Qwen3-4B
# IndexTTS-2: https://github.com/index-labs/index-tts
# emotion2vec+: https://huggingface.co/emotion2vec
```

## Citation

If you use this work, please cite the relevant components listed in the [Component References](#component-references) section above.

## License

MIT
