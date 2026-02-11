#!/usr/bin/env python3
"""
ESD (Emotional Speech Database) preparation script.

ESD has 5 emotions: Angry, Happy, Neutral, Sad, Surprise
We map to the 8-dim TTS vector, leaving missing emotions as 0.

Download ESD manually from:
https://github.com/HLTSingapore/Emotional-Speech-Data

Expected structure after extraction:
  data/emotion/raw/esd/
    ├── 0001/  (speaker ID)
    │   ├── Angry/
    │   │   ├── 0001_000001.wav
    │   │   └── ...
    │   ├── Happy/
    │   ├── Neutral/
    │   ├── Sad/
    │   └── Surprise/
    ├── 0002/
    └── ...

Usage:
    python training/scripts/prepare_esd.py --input data/emotion/raw/esd --output data/emotion/processed
"""

import argparse
import json
import random
from pathlib import Path


# ESD emotion to 8-dim TTS vector mapping
# TTS order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
ESD_EMOTION_TO_VECTOR = {
    "Happy":    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # index 0
    "Angry":    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # index 1
    "Sad":      [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # index 2
    # afraid (index 3) - not in ESD
    # disgusted (index 4) - not in ESD
    # melancholic (index 5) - not in ESD
    "Surprise": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # index 6
    "Neutral":  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # index 7 (calm)
}

# Also support lowercase
for key in list(ESD_EMOTION_TO_VECTOR.keys()):
    ESD_EMOTION_TO_VECTOR[key.lower()] = ESD_EMOTION_TO_VECTOR[key]


def find_esd_samples(esd_dir: Path) -> list:
    """
    Find all audio samples in ESD directory.
    
    ESD structure: {speaker_id}/{emotion}/*.wav
    """
    samples = []
    
    # Find all speaker directories
    for speaker_dir in sorted(esd_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue
        
        speaker_id = speaker_dir.name
        
        # Find emotion directories
        for emotion_dir in speaker_dir.iterdir():
            if not emotion_dir.is_dir():
                continue
            
            emotion = emotion_dir.name
            
            # Skip if not a known emotion
            if emotion not in ESD_EMOTION_TO_VECTOR and emotion.lower() not in ESD_EMOTION_TO_VECTOR:
                print(f"  Skipping unknown emotion: {emotion}")
                continue
            
            # Get emotion vector
            emotion_vector = ESD_EMOTION_TO_VECTOR.get(emotion, ESD_EMOTION_TO_VECTOR.get(emotion.lower()))
            
            # Find all wav files
            for audio_file in emotion_dir.glob("*.wav"):
                samples.append({
                    "audio_path": str(audio_file.absolute()),
                    "emotion": emotion.lower(),
                    "emotion_vector": emotion_vector,
                    "speaker": speaker_id,
                    "source": "esd",
                    "language": "chinese" if int(speaker_id) <= 10 else "english",  # ESD: 0001-0010 CN, 0011-0020 EN
                })
    
    return samples


def split_samples(samples: list, train_ratio: float = 0.8, val_ratio: float = 0.1):
    """Split samples into train/val/test, stratified by speaker."""
    
    # Group by speaker
    by_speaker = {}
    for sample in samples:
        speaker = sample["speaker"]
        if speaker not in by_speaker:
            by_speaker[speaker] = []
        by_speaker[speaker].append(sample)
    
    train, val, test = [], [], []
    
    for speaker, speaker_samples in by_speaker.items():
        random.shuffle(speaker_samples)
        n = len(speaker_samples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train.extend(speaker_samples[:n_train])
        val.extend(speaker_samples[n_train:n_train + n_val])
        test.extend(speaker_samples[n_train + n_val:])
    
    # Shuffle each split
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    
    return train, val, test


def save_manifest(samples: list, path: Path):
    """Save samples to JSONL manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"Saved {len(samples)} samples to {path}")


def print_stats(samples: list, name: str):
    """Print dataset statistics."""
    print(f"\n{name} Statistics:")
    print(f"  Total samples: {len(samples)}")
    
    # By emotion
    by_emotion = {}
    for s in samples:
        e = s["emotion"]
        by_emotion[e] = by_emotion.get(e, 0) + 1
    
    print("  By emotion:")
    for emotion, count in sorted(by_emotion.items()):
        print(f"    {emotion}: {count}")
    
    # By language
    by_lang = {}
    for s in samples:
        lang = s.get("language", "unknown")
        by_lang[lang] = by_lang.get(lang, 0) + 1
    
    print("  By language:")
    for lang, count in sorted(by_lang.items()):
        print(f"    {lang}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Prepare ESD dataset")
    parser.add_argument("--input", type=str, required=True, help="Path to ESD root directory")
    parser.add_argument("--output", type=str, default="data/emotion/processed", help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    random.seed(args.seed)
    
    esd_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not esd_dir.exists():
        print(f"Error: ESD directory not found: {esd_dir}")
        print("\nPlease download ESD from:")
        print("  https://github.com/HLTSingapore/Emotional-Speech-Data")
        print("\nThen extract to data/emotion/raw/esd/")
        return
    
    print(f"Scanning ESD directory: {esd_dir}")
    samples = find_esd_samples(esd_dir)
    
    if not samples:
        print("Error: No samples found!")
        print("Expected structure: {speaker_id}/{emotion}/*.wav")
        return
    
    print_stats(samples, "Full Dataset")
    
    # Split
    train, val, test = split_samples(samples, args.train_ratio, args.val_ratio)
    
    print(f"\nSplit: {len(train)} train, {len(val)} val, {len(test)} test")
    
    # Save
    save_manifest(train, output_dir / "train.jsonl")
    save_manifest(val, output_dir / "val.jsonl")
    save_manifest(test, output_dir / "test.jsonl")
    
    # Save emotion mapping info
    info = {
        "dataset": "ESD",
        "emotions_available": ["happy", "angry", "sad", "surprise", "neutral"],
        "emotions_missing": ["afraid", "disgusted", "melancholic"],
        "tts_vector_order": ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"],
        "num_train": len(train),
        "num_val": len(val),
        "num_test": len(test),
    }
    with open(output_dir / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"\nDataset info saved to {output_dir / 'dataset_info.json'}")
    print("\nNote: Missing emotions (afraid, disgusted, melancholic) will have 0 values.")
    print("The probe will only learn to predict 5/8 emotions from this dataset.")


if __name__ == "__main__":
    main()

