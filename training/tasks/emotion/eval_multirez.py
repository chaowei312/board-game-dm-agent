#!/usr/bin/env python3
"""
Evaluation script for Multi-Resolution LoRA Emotion Model.

Evaluates on synthetic overlap samples and reports hit rate.

Usage:
    python training/tasks/emotion/eval_multirez.py --checkpoint models/checkpoints/trained/emotion_multirez/best_multirez.pt
"""

import torch
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional
import soundfile as sf


EMOTION_NAMES = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]


def evaluate_overlap_detection(
    model,
    test_dir: str,
    threshold: float = 0.3,
    device: str = "cuda",
) -> Dict:
    """
    Evaluate model on synthetic overlap samples.
    
    Args:
        model: Loaded MultiResolutionEmotionModel
        test_dir: Directory with test wav files
        threshold: Detection threshold
        device: Device to run on
    
    Returns:
        Dict with per-file results and summary metrics
    """
    test_path = Path(test_dir)
    results = {}
    
    # Find all test files
    test_files = list(test_path.glob("*.wav"))
    
    if not test_files:
        print(f"No test files found in {test_dir}")
        return {}
    
    print(f"Evaluating on {len(test_files)} test files...")
    
    for wav_file in test_files:
        # Look for expected labels in sidecar JSON
        json_file = wav_file.with_suffix(".json")
        
        if json_file.exists():
            with open(json_file) as f:
                expected = json.load(f)
            expected_emotions = expected.get("emotions", [])
        else:
            # Infer from filename
            name = wav_file.stem.lower()
            expected_emotions = []
            for emo in EMOTION_NAMES:
                if emo in name:
                    expected_emotions.append(emo)
            
            if not expected_emotions:
                print(f"  Skipping {wav_file.name} - no expected emotions")
                continue
        
        # Load audio
        audio, sr = sf.read(str(wav_file))
        if sr != 16000:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * 16000 / sr))
        
        audio_tensor = torch.tensor(audio, dtype=torch.float32).to(device)
        
        # Predict
        model.eval()
        with torch.no_grad():
            predictions, per_res = model(audio_tensor, return_per_resolution=True)
        
        predictions = predictions.cpu().numpy()
        
        # Detect emotions above threshold
        detected = [
            EMOTION_NAMES[i]
            for i, p in enumerate(predictions)
            if p > threshold
        ]
        
        # Calculate hit rate
        hit = len(set(detected) & set(expected_emotions))
        total = len(expected_emotions)
        hit_rate = hit / total if total > 0 else 0.0
        
        results[wav_file.name] = {
            "expected": expected_emotions,
            "detected": detected,
            "scores": {EMOTION_NAMES[i]: float(p) for i, p in enumerate(predictions)},
            "hit_rate": hit_rate,
            "per_resolution": {
                name: {EMOTION_NAMES[i]: float(v) for i, v in enumerate(res.cpu().numpy())}
                for name, res in per_res.items()
            } if per_res else {},
        }
        
        print(f"  {wav_file.name}: expected={expected_emotions}, detected={detected}, hit={hit_rate:.0%}")
    
    # Summary
    if results:
        avg_hit = np.mean([r["hit_rate"] for r in results.values()])
        full_detection = np.mean([1.0 if r["hit_rate"] == 1.0 else 0.0 for r in results.values()])
        
        print(f"\n{'='*60}")
        print(f"SUMMARY")
        print(f"{'='*60}")
        print(f"Average hit rate: {avg_hit:.1%}")
        print(f"Full detection rate: {full_detection:.1%}")
        
        # Per-resolution analysis
        print(f"\nPer-resolution contribution:")
        for name in results.values():
            if name.get("per_resolution"):
                for res_name, res_scores in name["per_resolution"].items():
                    print(f"  {res_name}: {res_scores}")
                break
        
        return {
            "per_file": results,
            "average_hit_rate": avg_hit,
            "full_detection_rate": full_detection,
        }
    
    return {}


def create_test_labels():
    """Create JSON label files for test audio."""
    test_dir = Path("data/test_audio")
    
    labels = {
        "happy_sad_overlap.wav": {"emotions": ["happy", "sad"]},
        "happy_angry_interval.wav": {"emotions": ["happy", "angry"]},
        "neutral_surprise_overlap.wav": {"emotions": ["calm", "surprised"]},
    }
    
    for filename, data in labels.items():
        json_path = test_dir / filename.replace(".wav", ".json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Created {json_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Multi-Resolution Emotion Model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_dir", type=str, default="data/test_audio")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--create_labels", action="store_true", help="Create test label files")
    args = parser.parse_args()
    
    if args.create_labels:
        create_test_labels()
        return
    
    # Load model
    from .multirez_model import MultiResolutionEmotionModelV2
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = MultiResolutionEmotionModelV2(device=str(device))
    
    if Path(args.checkpoint).exists():
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"], strict=False)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Warning: Checkpoint not found, using untrained model")
    
    model.to(device)
    
    # Evaluate
    results = evaluate_overlap_detection(
        model,
        args.test_dir,
        threshold=args.threshold,
        device=device,
    )
    
    # Save results
    output_path = Path("docs/research/multirez_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    main()

