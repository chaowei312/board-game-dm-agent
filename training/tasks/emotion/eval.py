"""Evaluation script for emotion model."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.common.metrics import EmotionMetrics
from .dataset import EmotionDataset
from .model import ASRWithEmotionProbe


def evaluate_emotion_model(
    model_path: str,
    test_manifest: str,
    asr_checkpoint: str,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict:
    """
    Evaluate emotion model on test set.
    
    Args:
        model_path: Path to saved emotion head checkpoint
        test_manifest: Path to test manifest
        asr_checkpoint: Path to base ASR model
        batch_size: Batch size
        device: Device to run on
        
    Returns:
        Dictionary of evaluation metrics
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = ASRWithEmotionProbe(
        asr_model_path=asr_checkpoint,
    )
    model.load_emotion_probe(model_path)
    model.to(device)
    model.eval()
    
    # Load test data
    test_dataset = EmotionDataset(
        test_manifest,
        use_mixing=False,
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
    )
    
    # Evaluate
    metrics = EmotionMetrics()
    
    with torch.no_grad():
        for batch in test_loader:
            audio = batch["audio"].to(device)
            target = batch["emotion"].to(device)
            
            outputs = model(audio)
            pred = outputs["emotion"]
            
            metrics.update(pred, target)
    
    return metrics.compute()


def main():
    parser = argparse.ArgumentParser(description="Evaluate emotion model")
    parser.add_argument("--model", type=str, required=True, help="Path to emotion head checkpoint")
    parser.add_argument("--test-manifest", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--asr-checkpoint", type=str, default="models/checkpoints/asr/Qwen3-ASR-1.7B")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    results = evaluate_emotion_model(
        model_path=args.model,
        test_manifest=args.test_manifest,
        asr_checkpoint=args.asr_checkpoint,
        batch_size=args.batch_size,
        device=args.device,
    )
    
    print("\nEvaluation Results:")
    print("-" * 40)
    for key, value in sorted(results.items()):
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()

