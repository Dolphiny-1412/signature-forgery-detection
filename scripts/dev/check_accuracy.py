#!/usr/bin/env python3
"""
Quick script to check current training accuracy.
"""

import os
import torch
import json

def check_current_accuracy():
    """Check the current training accuracy."""
    print("🎯 Current Training Accuracy Check")
    print("=" * 40)
    
    # Check for latest checkpoint
    checkpoint_path = "checkpoints/latest_checkpoint.pth"
    
    if not os.path.exists(checkpoint_path):
        print("❌ No training checkpoint found.")
        return
    
    try:
        # Load checkpoint with PyTorch 2.6 compatibility
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        epoch = checkpoint.get('epoch', 0) + 1
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        train_accuracies = checkpoint.get('train_accuracies', [])
        val_accuracies = checkpoint.get('val_accuracies', [])
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"📊 Current Status:")
        print(f"   Epoch: {epoch}")
        print(f"   Best Validation Loss: {best_val_loss:.4f}")
        
        if train_losses and len(train_losses) > 0:
            print(f"   Latest Train Loss: {train_losses[-1]:.4f}")
        
        if train_accuracies and len(train_accuracies) > 0:
            print(f"   Latest Train Accuracy: {train_accuracies[-1]:.2f}%")
        
        if val_losses and len(val_losses) > 0:
            print(f"   Latest Val Loss: {val_losses[-1]:.4f}")
        
        if val_accuracies and len(val_accuracies) > 0:
            print(f"   Latest Val Accuracy: {val_accuracies[-1]:.2f}%")
        
        # Show progress
        if len(train_accuracies) > 1:
            improvement = train_accuracies[-1] - train_accuracies[0]
            print(f"   Accuracy Improvement: {improvement:.2f}%")
        
        # Show best performance
        if val_accuracies and len(val_accuracies) > 0:
            best_acc = max(val_accuracies)
            best_acc_epoch = val_accuracies.index(best_acc) + 1
            print(f"   Best Val Accuracy: {best_acc:.2f}% (Epoch {best_acc_epoch})")
        
        print(f"\n📈 Training Progress:")
        print(f"   Total Epochs Completed: {len(train_losses)}")
        
        if len(train_losses) >= 3:
            recent_losses = train_losses[-3:]
            if recent_losses[0] > recent_losses[1] > recent_losses[2]:
                print("   📈 Loss is decreasing (good progress!)")
            elif recent_losses[0] < recent_losses[1] < recent_losses[2]:
                print("   📉 Loss is increasing (may be overfitting)")
            else:
                print("   📊 Loss is stable")
        
        # Check if training is still running
        if os.path.exists("checkpoints/latest_checkpoint.pth"):
            import time
            mod_time = os.path.getmtime("checkpoints/latest_checkpoint.pth")
            current_time = time.time()
            time_diff = current_time - mod_time
            
            if time_diff < 60:  # Updated within last minute
                print(f"   🔄 Training appears to be running (updated {time_diff:.0f}s ago)")
            else:
                print(f"   ⏸️ Training may have stopped (last update {time_diff/60:.1f} minutes ago)")
        
    except Exception as e:
        print(f"❌ Error reading checkpoint: {e}")

if __name__ == "__main__":
    check_current_accuracy()
