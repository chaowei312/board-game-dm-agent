#!/usr/bin/env python3
"""
Data preparation script for emotion training.

Downloads and prepares public emotion datasets into unified manifest format.

Usage:
    python prepare_data.py --dataset ravdess --output data/emotion/processed/
    python prepare_data.py --dataset esd --input /path/to/esd --output data/emotion/processed/
    python prepare_data.py --merge --output data/emotion/processed/
"""

import argparse
import json
import random
from pathlib import Path
import sys
import shutil
import urllib.request
import zipfile

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def download_ravdess(output_dir: Path) -> Path:
    """Download RAVDESS dataset."""
    ravdess_url = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
    raw_dir = output_dir / "raw" / "ravdess"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = raw_dir / "ravdess.zip"
    
    if not zip_path.exists():
        print(f"Downloading RAVDESS from {ravdess_url}...")
        urllib.request.urlretrieve(ravdess_url, zip_path)
        print("Download complete!")
    
    # Extract
    extract_dir = raw_dir / "audio"
    if not extract_dir.exists():
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(raw_dir)
        print("Extraction complete!")
    
    return raw_dir


def prepare_ravdess_manifest(ravdess_dir: Path, output_path: Path) -> int:
    """Prepare manifest from RAVDESS dataset."""
    
    # RAVDESS emotion mapping
    ravdess_emotions = {
        "01": "neutral",
        "02": "calm", 
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised",
    }
    
    samples = []
    for audio_file in ravdess_dir.glob("**/*.wav"):
        parts = audio_file.stem.split("-")
        if len(parts) >= 3:
            # Only use speech (modality 01 or 03)
            modality = parts[0]
            if modality not in ["01", "03"]:
                continue
                
            emotion_code = parts[2]
            emotion = ravdess_emotions.get(emotion_code, "neutral")
            
            samples.append({
                "audio_path": str(audio_file.absolute()),
                "emotion": emotion,
                "source": "ravdess",
                "actor": parts[6] if len(parts) > 6 else None,
                "intensity": "strong" if parts[3] == "02" else "normal" if len(parts) > 3 else None,
            })
    
    # Save manifest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
    
    print(f"Created RAVDESS manifest with {len(samples)} samples: {output_path}")
    return len(samples)


def prepare_esd_manifest(esd_dir: Path, output_path: Path, language: str = "English") -> int:
    """Prepare manifest from ESD dataset."""
    
    # ESD emotions
    esd_emotions = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
    
    samples = []
    
    # ESD structure varies - try common patterns
    for speaker_dir in esd_dir.iterdir():
        if not speaker_dir.is_dir():
            continue
            
        for emotion in esd_emotions:
            emotion_dir = speaker_dir / emotion
            if emotion_dir.exists():
                for audio_file in emotion_dir.glob("*.wav"):
                    samples.append({
                        "audio_path": str(audio_file.absolute()),
                        "emotion": emotion.lower(),
                        "source": "esd",
                        "speaker": speaker_dir.name,
                    })
    
    if not samples:
        print(f"Warning: No samples found in {esd_dir}")
        print("ESD directory structure should be: {speaker_id}/{emotion}/*.wav")
        return 0
    
    # Save manifest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
    
    print(f"Created ESD manifest with {len(samples)} samples: {output_path}")
    return len(samples)


def merge_manifests(manifest_paths: list, output_dir: Path, train_ratio: float = 0.8, val_ratio: float = 0.1):
    """Merge multiple manifests and split into train/val/test."""
    
    all_samples = []
    
    for path in manifest_paths:
        if Path(path).exists():
            with open(path, 'r') as f:
                for line in f:
                    all_samples.append(json.loads(line.strip()))
    
    print(f"Total samples: {len(all_samples)}")
    
    # Shuffle
    random.shuffle(all_samples)
    
    # Split
    n_total = len(all_samples)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train + n_val]
    test_samples = all_samples[n_train + n_val:]
    
    # Save splits
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        path = output_dir / f"{name}.jsonl"
        with open(path, 'w') as f:
            for sample in samples:
                f.write(json.dumps(sample) + '\n')
        print(f"Saved {len(samples)} samples to {path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare emotion training data")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["ravdess", "esd", "meld", "crema-d"],
        help="Dataset to prepare"
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input directory for dataset (if already downloaded)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/emotion",
        help="Output directory"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download dataset if not present"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge all existing manifests into train/val/test splits"
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    
    if args.merge:
        # Find all manifests
        manifest_dir = output_dir / "raw"
        manifests = list(manifest_dir.glob("*/manifest.jsonl"))
        print(f"Found {len(manifests)} manifests to merge")
        
        merge_manifests(
            [str(m) for m in manifests],
            output_dir / "processed"
        )
        return
    
    if args.dataset == "ravdess":
        if args.download:
            ravdess_dir = download_ravdess(output_dir)
        elif args.input:
            ravdess_dir = Path(args.input)
        else:
            ravdess_dir = output_dir / "raw" / "ravdess"
        
        prepare_ravdess_manifest(
            ravdess_dir,
            output_dir / "raw" / "ravdess" / "manifest.jsonl"
        )
    
    elif args.dataset == "esd":
        if not args.input:
            print("ESD requires --input path (download manually from https://github.com/HLTSingapore/Emotional-Speech-Data)")
            return
        
        prepare_esd_manifest(
            Path(args.input),
            output_dir / "raw" / "esd" / "manifest.jsonl"
        )
    
    else:
        print(f"Dataset {args.dataset} preparation not yet implemented")
        print("Supported: ravdess, esd")


if __name__ == "__main__":
    main()

