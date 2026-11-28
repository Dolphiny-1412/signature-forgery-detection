"""Check training progress from checkpoints."""
import torch
from pathlib import Path

print("=" * 80)
print("TRAINING PROGRESS CHECK")
print("=" * 80)

models = ['siamese_cnn', 'fast_cnn', 'rnn', 'cnn_rnn', 'rnn_cnn']

for model in models:
    checkpoint_path = Path(f'checkpoints/{model}/best_checkpoint.pth')
    
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            epoch = ckpt.get('epoch', -1)
            best_val_acc = ckpt.get('best_val_acc', 0)
            val_accuracies = ckpt.get('val_accuracies', [])
            num_epochs = len(val_accuracies)
            
            print(f"\n{model.upper()}:")
            print(f"  Status: {'COMPLETED' if num_epochs >= 50 else 'IN PROGRESS'}")
            print(f"  Epochs completed: {num_epochs}/50")
            print(f"  Best validation accuracy: {best_val_acc*100:.2f}%")
            if val_accuracies:
                print(f"  Latest validation accuracy: {val_accuracies[-1]*100:.2f}%")
        except Exception as e:
            print(f"\n{model.upper()}: Error reading checkpoint - {e}")
    else:
        print(f"\n{model.upper()}: No checkpoint found - Not started yet")

print("\n" + "=" * 80)








