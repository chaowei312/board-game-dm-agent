# Emotion Training - DEPRECATED

> ⚠️ **This module is deprecated.** The MLEP (Multi-Layer Expert Probe) approach 
> did not achieve acceptable performance and has been replaced with emotion2vec+.

## Background

The original plan was to train an MLEP probe on Qwen3-ASR hidden states to detect 
player emotions. This approach was based on successful prior work with Whisper for 
Speech Emotion Recognition (SER).

### Why MLEP Failed

| Factor | Expected | Observed |
|--------|----------|----------|
| ASR hidden state emotion signal | Strong (based on Whisper SER papers) | Weak |
| Layer 12 peak performance | Significant | Marginal improvement |
| 8-dim regression accuracy | >70% | <50% |

**Root Cause**: Qwen3-ASR is optimized for phonetic discrimination and transcription 
accuracy. Unlike Whisper (trained on diverse audio including emotional speech), 
Qwen3-ASR's training objective does not preserve paralinguistic features in 
intermediate representations.

## Replacement: emotion2vec+

Player emotion detection now uses **emotion2vec+ base** from ModelScope (FunASR):

```python
from funasr import AutoModel

model = AutoModel(model="iic/emotion2vec_plus_base", device="cuda")
result = model.generate("audio.wav", granularity="utterance")
scores = result[0]["scores"]  # 9-class probabilities
```

### Benefits

1. **No training required** - Pre-trained, download and use
2. **Better accuracy** - ~85% vs <50% with MLEP
3. **Reasonable VRAM** - ~1.5 GB (base model)
4. **Fast inference** - ~80ms per utterance

## Files to Remove (Safe to Delete)

These files are no longer used:

- `model.py` - MLEP architecture
- `dataset.py` - Emotion dataset loaders (ESD, RAVDESS, CREMA-D)
- `trainer.py` - MLEP training loop
- `eval.py` - MLEP evaluation

## Migration

See `agent/emotion/player_emotion.py` for the new emotion2vec+ implementation.

---

*Decision Date: 2026-02-03*
*Approved by: Project Architect*

