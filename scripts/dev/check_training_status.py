"""
Quick script to check training status.
"""

import os
from pathlib import Path

print("=" * 80)
print("TRAINING STATUS CHECK")
print("=" * 80)

checkpoint_dir = Path("checkpoints")
log_dir = Path("logs")

if not checkpoint_dir.exists():
    print("\n[INFO] Checkpoints directory not created yet - training may be starting...")
else:
    print("\n[OK] Checkpoints directory exists")
    
    # Check each model
    models = ['siamese_cnn', 'fast_cnn', 'rnn', 'cnn_rnn', 'rnn_cnn']
    
    for model in models:
        model_dir = checkpoint_dir / model
        if model_dir.exists():
            latest = model_dir / 'latest_checkpoint.pth'
            best = model_dir / 'best_checkpoint.pth'
            
            if latest.exists() or best.exists():
                print(f"\n[{model.upper()}]")
                if latest.exists():
                    size = latest.stat().st_size / (1024 * 1024)  # MB
                    print(f"  Latest checkpoint: {size:.2f} MB")
                if best.exists():
                    size = best.stat().st_size / (1024 * 1024)  # MB
                    print(f"  Best checkpoint: {size:.2f} MB")

if log_dir.exists():
    print(f"\n[OK] Logs directory exists")
    print(f"  View with: tensorboard --logdir logs")
else:
    print("\n[INFO] Logs directory not created yet")

print("\n" + "=" * 80)
print("To view training progress:")
print("  tensorboard --logdir logs")
print("=" * 80)








