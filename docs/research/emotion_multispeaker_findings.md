# Multi-Speaker Emotion Detection: Findings & Finetuning Recommendations

**Date**: 2026-02-03  
**Environment**: RTX 5090, Python 3.11, emotion2vec+ base (1.04GB)  
**Dataset**: ESD (Emotional Speech Database) - Chinese/English

---

## Executive Summary

emotion2vec+ performs excellently on single-speaker and sequentially-segmented multi-speaker audio. However, **true overlapping speech loses minority emotions**. This document presents test results and proposes finetuning strategies.

---

## Test Results

### 1. Single-Speaker Accuracy (Baseline)

| Ground Truth | Detected | Confidence |
|--------------|----------|------------|
| Angry | angry | **1.00** |
| Happy | happy | **1.00** |
| Sad | sad | 0.59 |
| Neutral | calm | 0.77 |
| Surprise | surprised | **1.00** |

**Observation**: Strong performance on clear emotional expressions. Lower confidence on subtle emotions (sad, neutral).

---

### 2. Interval Mixing (Sequential with 500ms gap)

**Setup**: `[Happy audio] → [500ms silence] → [Angry audio]`

**Method**: VAD segmentation → per-segment emotion detection → duration-weighted average

| Segment | Emotion Vector (8-dim) |
|---------|------------------------|
| Segment 1 | `[1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]` → **happy** |
| Segment 2 | `[0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]` → **angry** |
| **Averaged** | `[0.53, 0.47, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]` |

✅ **Result**: Perfect separation. Both emotions preserved with correct proportions.

---

### 3. True Overlap (Simultaneous Mixing)

**Setup**: `Happy audio * 0.7 + Sad audio * 0.7` (waveform addition)

| Expected | Actual |
|----------|--------|
| happy > 0, sad > 0 | happy = **0.00**, sad = **0.59** |

❌ **Result**: Happy signal completely lost. Sad dominates.

**Additional overlap test** (Neutral + Surprise):

| Expected | Actual |
|----------|--------|
| calm > 0, surprised > 0 | calm = **0.77**, surprised = **0.00** |

❌ **Result**: Surprise signal lost. Neutral/calm dominates.

---

### 4. Key Observation

```
Acoustic Feature Dominance Hierarchy (observed):
  sad > happy           (low pitch/energy masks high)
  neutral > surprise    (stable features mask transient)
  angry ≈ all           (high energy, distinctive)
```

emotion2vec+ appears to pick the emotion with **more stable/sustained acoustic features** rather than averaging or detecting multiple.

---

## Proposed Finetuning Approaches

### Approach A: Multi-Label Classification Head

**Concept**: Freeze emotion2vec+ encoder, add trainable multi-label head

```
Audio → emotion2vec+ encoder (frozen) → 768-dim embedding
                                              ↓
                                    Linear(768, 256) + ReLU
                                              ↓
                                    Linear(256, 8) + Sigmoid
                                              ↓
                                    8-dim independent probabilities
```

**Training Data**:
- Single-speaker: ESD samples with one-hot labels
- Mixed-speaker: Synthetic mixtures with averaged labels

**Loss**: `BCEWithLogitsLoss` (treats each emotion independently)

**Pros**: 
- Preserves emotion2vec+ knowledge
- Fast training (~hours)
- Small model addition (~200K params)

**Cons**:
- Limited by frozen encoder's representations

---

### Approach B: Contrastive Fine-tuning

**Concept**: Fine-tune emotion2vec+ encoder with contrastive loss on mixed samples

```
Mixed Audio → emotion2vec+ (trainable) → embedding
                                              ↓
                              Contrastive loss: pull toward
                              average of component embeddings
```

**Training Pairs**:
- Anchor: mixed audio embedding
- Positive: mean of individual emotion embeddings
- Negative: random emotion embeddings

**Pros**:
- Teaches encoder to represent mixtures
- May generalize better

**Cons**:
- Risk of catastrophic forgetting
- Longer training
- Needs careful learning rate

---

### Approach C: Mixture-of-Experts Probe

**Concept**: Multiple expert probes, each specialized for different overlap patterns

```
Audio → emotion2vec+ encoder (frozen) → embedding
                                              ↓
                    ┌─────────────────────────┼─────────────────────────┐
                    ↓                         ↓                         ↓
            Expert_solo              Expert_2speaker           Expert_crosstalk
                    ↓                         ↓                         ↓
                    └─────────────────────────┼─────────────────────────┘
                                              ↓
                                    Gating network → weighted sum
                                              ↓
                                    8-dim emotion vector
```

**Pros**:
- Handles different scenarios explicitly
- Interpretable

**Cons**:
- More complex
- Needs labeled data for each scenario

---

### Approach D: Data Augmentation Only (Simplest)

**Concept**: Train simple classifier on augmented single-speaker data

**Augmentation strategies**:
1. **Additive mixing**: `α * audio_A + (1-α) * audio_B`, label = `α * label_A + (1-α) * label_B`
2. **Concatenation with overlap**: partial overlap regions
3. **Energy normalization**: prevent one speaker from dominating

**Pros**:
- No architecture changes
- Can use existing emotion2vec+ as feature extractor

**Cons**:
- May not capture true multi-speaker dynamics

---

## Recommended Path

### Phase 1: Quick Validation (1-2 days)
1. Extract emotion2vec+ embeddings for ESD samples
2. Train simple MLP classifier with synthetic mixed data
3. Evaluate on held-out mixed samples

### Phase 2: Full Implementation (1 week)
- If Phase 1 shows promise → Approach A (Multi-Label Head)
- If Phase 1 fails → Approach B (Contrastive Fine-tuning with LoRA)

### Phase 3: Production (if needed)
- Approach C for handling diverse scenarios
- A/B test against VAD-based baseline

---

## Data Requirements

| Dataset | Purpose | Availability |
|---------|---------|--------------|
| ESD | Single-speaker ground truth | ✅ Downloaded (20 speakers, 5 emotions) |
| IEMOCAP | Multi-speaker conversations | Requires license |
| Synthetic | Mixed training data | Generate from ESD |

**Synthetic data generation**:
```python
def create_mixed_sample(audio_a, label_a, audio_b, label_b, mix_ratio=0.5):
    # Align lengths
    min_len = min(len(audio_a), len(audio_b))
    mixed = audio_a[:min_len] * mix_ratio + audio_b[:min_len] * (1 - mix_ratio)
    label = [a * mix_ratio + b * (1 - mix_ratio) for a, b in zip(label_a, label_b)]
    return mixed, label
```

---

## Hardware Requirements

| Approach | VRAM | Training Time (ESD) |
|----------|------|---------------------|
| A (MLP head) | ~4 GB | ~2 hours |
| B (Contrastive) | ~12 GB | ~8 hours |
| C (MoE) | ~8 GB | ~6 hours |
| D (Data aug only) | ~4 GB | ~2 hours |

---

## Questions for Discussion

1. **Acceptable accuracy threshold?** Current single-speaker: ~90%. What's acceptable for mixed?

2. **Priority emotions?** Should angry/frustrated always be detected (for DM safety)?

3. **Latency constraints?** Current: ~160ms. Can we accept 2x for better accuracy?

4. **Real-world overlap frequency?** In actual board games, how often do players truly talk simultaneously?

---

## Files & Code

- Test audio: `data/test_audio/happy_angry_interval.wav`, `happy_sad_overlap.wav`
- Detection code: `agent/emotion/player_emotion.py`
- emotion2vec+ cache: `~/.cache/modelscope/hub/models/iic/emotion2vec_plus_base/`

---

*Prepared by: DM Agent Development Team*

