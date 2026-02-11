# Board Game DM Agent

An AI-powered **Dungeon Master Agent** that guides players through tabletop RPG stories using voice interaction, emotion-aware responses, and adaptive story progression.

## Overview

A unified DM Agent that accepts any game's story structure as input and learns to guide players through sections without spoiling future content. The system uses voice-first interaction (ASR → LLM → TTS), detects player emotions, and trains via self-play to learn proper section timing.

## Key Features

- **Voice-First Interaction**: Speech-to-text → LLM reasoning → Text-to-speech pipeline
- **Emotion-Aware Responses**: Detects player emotions via `emotion2vec+` and adapts DM tone
- **Game-Agnostic Progression**: Story sections with objectives; model learns `<END_SECTION>` token timing
- **Information Hiding**: RAG with access control prevents spoiling future story content
- **Self-Play Training**: Classification teacher + DPO/GRPO for learning DM behavior

## Architecture

```
Player Voice → ASR → Context Manager → Qwen3 + LoRA → Action Parser
                          ↑                                    ↓
                    RAG (sections)              MOOD tokens → TTS → DM Voice
                    Game State                  END_SECTION → Section Manager
                    Player Emotion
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

## Tech Stack

- **LLM**: Qwen3-4B with LoRA fine-tuning
- **ASR**: Qwen3-ASR for speech recognition
- **TTS**: IndexTTS-2 for voice cloning and emotional speech
- **Emotion**: emotion2vec+ for player emotion detection
- **Training**: Self-play with DPO/GRPO objectives
- **RAG**: Section-aware retrieval with information hiding

## Project Status

🚧 **Work in Progress** — Architecture designed, core modules under development.

## Setup

```bash
pip install -r requirements.txt

# Download model components (not included in repo)
# See components/ README for instructions
```

## License

MIT

