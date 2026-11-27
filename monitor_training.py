#!/usr/bin/env python3
"""
Monitor training progress and display statistics.
"""

import os
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import json

def check_training_progress():
    """Check the current training progress."""
    print("🔍 AI Signature Verification - Training Monitor")
    print("=" * 50)
    
    # Check if training is running
    checkpoint_path = "checkpoints/latest_checkpoint.pth"
    
    if not os.path.exists(checkpoint_path):
        print("❌ No training checkpoint found. Training may not have started yet.")
        return
    
    try:
        # Load checkpoint with PyTorch 2.6 compatibility
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except Exception:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        epoch = checkpoint.get('epoch', 0) + 1
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        train_accuracies = checkpoint.get('train_accuracies', [])
        val_accuracies = checkpoint.get('val_accuracies', [])
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"📊 Current Status:")
        print(f"   Epoch: {epoch}")
        print(f"   Best Validation Loss: {best_val_loss:.4f}")
        
        if train_losses:
            print(f"   Latest Train Loss: {train_losses[-1]:.4f}")
            print(f"   Latest Train Accuracy: {train_accuracies[-1]:.2f}%")
        
        if val_losses:
            print(f"   Latest Val Loss: {val_losses[-1]:.4f}")
            print(f"   Latest Val Accuracy: {val_accuracies[-1]:.2f}%")
        
        print(f"\n📈 Progress Summary:")
        print(f"   Total Epochs Completed: {len(train_losses)}")
        
        if len(train_losses) > 1:
            loss_improvement = train_losses[0] - train_losses[-1]
            print(f"   Loss Improvement: {loss_improvement:.4f}")
        
        if len(val_accuracies) > 1:
            acc_improvement = val_accuracies[-1] - val_accuracies[0]
            print(f"   Accuracy Improvement: {acc_improvement:.2f}%")
        
        # Check if training is still improving
        if len(val_losses) >= 3:
            recent_trend = val_losses[-3:]
            if recent_trend[0] > recent_trend[1] > recent_trend[2]:
                print("   📈 Training is improving!")
            elif recent_trend[0] < recent_trend[1] < recent_trend[2]:
                print("   📉 Training may be overfitting (loss increasing)")
            else:
                print("   📊 Training is stable")
        
        print(f"\n💾 Checkpoints:")
        if os.path.exists("checkpoints/best_checkpoint.pth"):
            print("   ✅ Best model saved")
        if os.path.exists("checkpoints/latest_checkpoint.pth"):
            print("   ✅ Latest model saved")
        
        print(f"\n📁 Logs:")
        if os.path.exists("logs"):
            log_files = list(Path("logs").glob("events.out.tfevents.*"))
            print(f"   TensorBoard logs: {len(log_files)} files")
            print("   View with: tensorboard --logdir=logs")
        
    except Exception as e:
        print(f"❌ Error reading checkpoint: {e}")

def plot_training_curves():
    """Plot training curves if data is available."""
    checkpoint_path = "checkpoints/latest_checkpoint.pth"
    
    if not os.path.exists(checkpoint_path):
        return
    
    try:
        # Load checkpoint with PyTorch 2.6 compatibility
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except Exception:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        train_accuracies = checkpoint.get('train_accuracies', [])
        val_accuracies = checkpoint.get('val_accuracies', [])
        
        if not train_losses:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot losses
        epochs = range(1, len(train_losses) + 1)
        ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
        if val_losses:
            ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracies
        ax2.plot(epochs, train_accuracies, 'b-', label='Train Accuracy')
        if val_accuracies:
            ax2.plot(epochs, val_accuracies, 'r-', label='Val Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('checkpoints/training_curves.png', dpi=150, bbox_inches='tight')
        print("📊 Training curves saved to: checkpoints/training_curves.png")
        
    except Exception as e:
        print(f"❌ Error plotting curves: {e}")

if __name__ == "__main__":
    check_training_progress()
    plot_training_curves()
    
    print(f"\n🔄 Run this script again to check progress!")
    print(f"   python monitor_training.py")
