#!/usr/bin/env python3
"""
Simple loss curve plotter for training verification.

Usage:
    python training/scripts/plot_loss.py --log models/checkpoints/trained/emotion/phase1/emotion_mlep_phase1_clean/loss_curve.csv
"""

import argparse
from pathlib import Path


def plot_loss_curve(csv_path: str, output_path: str = None):
    """Plot train and val loss curves from CSV."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Install with: pip install matplotlib")
        print("\nAlternatively, you can view the CSV directly:")
        print(f"  {csv_path}")
        return
    
    # Read CSV
    steps_train, train_losses = [], []
    steps_val, val_losses = [], []
    
    with open(csv_path, 'r') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split(',')
            step = int(parts[0])
            
            if parts[1]:  # Train loss
                steps_train.append(step)
                train_losses.append(float(parts[1]))
            
            if parts[2]:  # Val loss
                steps_val.append(step)
                val_losses.append(float(parts[2]))
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if train_losses:
        ax.plot(steps_train, train_losses, 'b-', alpha=0.7, label='Train Loss')
    if val_losses:
        ax.plot(steps_val, val_losses, 'r-o', markersize=4, label='Val Loss')
    
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('MLEP Training Loss Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set y-axis to start from 0 (or slightly below min for context)
    all_losses = train_losses + val_losses
    if all_losses:
        y_min = max(0, min(all_losses) * 0.9)
        y_max = max(all_losses) * 1.1
        ax.set_ylim(y_min, y_max)
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    else:
        plt.show()
    
    # Print summary stats
    if train_losses:
        print(f"\nTrain Loss: {train_losses[0]:.4f} -> {train_losses[-1]:.4f}")
    if val_losses:
        print(f"Val Loss:   {val_losses[0]:.4f} -> {val_losses[-1]:.4f} (best: {min(val_losses):.4f})")


def print_loss_text(csv_path: str):
    """Print simple text-based loss curve (no matplotlib needed)."""
    print(f"\n{'='*60}")
    print(f"Loss Curve from: {csv_path}")
    print(f"{'='*60}\n")
    
    steps_train, train_losses = [], []
    steps_val, val_losses = [], []
    
    with open(csv_path, 'r') as f:
        next(f)
        for line in f:
            parts = line.strip().split(',')
            step = int(parts[0])
            
            if parts[1]:
                steps_train.append(step)
                train_losses.append(float(parts[1]))
            if parts[2]:
                steps_val.append(step)
                val_losses.append(float(parts[2]))
    
    # Print last N entries
    print("Recent Training Loss:")
    for step, loss in list(zip(steps_train, train_losses))[-10:]:
        bar = '*' * int(loss * 50)  # Simple bar chart
        print(f"  Step {step:5d}: {loss:.4f} |{bar}")
    
    print("\nValidation Loss:")
    for step, loss in zip(steps_val, val_losses):
        bar = '*' * int(loss * 50)
        marker = " <-- BEST" if loss == min(val_losses) else ""
        print(f"  Step {step:5d}: {loss:.4f} |{bar}{marker}")
    
    # Summary
    if train_losses:
        print(f"\nTrain: {train_losses[0]:.4f} -> {train_losses[-1]:.4f} (delta: {train_losses[-1]-train_losses[0]:+.4f})")
    if val_losses:
        print(f"Val:   {val_losses[0]:.4f} -> {val_losses[-1]:.4f} (best: {min(val_losses):.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training loss curve")
    parser.add_argument("--log", type=str, required=True, help="Path to loss_curve.csv")
    parser.add_argument("--output", type=str, default=None, help="Output image path (optional)")
    parser.add_argument("--text", action="store_true", help="Print text-based chart (no matplotlib)")
    
    args = parser.parse_args()
    
    if not Path(args.log).exists():
        print(f"Error: CSV file not found: {args.log}")
        exit(1)
    
    if args.text:
        print_loss_text(args.log)
    else:
        plot_loss_curve(args.log, args.output)

