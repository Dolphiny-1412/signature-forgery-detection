"""
Simple script to resume training from the latest checkpoint.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def resume_training(
    total_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    data_dir: str = 'training_data/signatures'
):
    """
    Resume training from the latest checkpoint.
    
    Args:
        total_epochs: Total number of epochs (will continue from checkpoint)
        batch_size: Batch size for training
        learning_rate: Learning rate
        data_dir: Path to training data
    """
    checkpoint_path = Path('checkpoints/latest_checkpoint.pth')
    
    if not checkpoint_path.exists():
        print("❌ No checkpoint found to resume from!")
        print("   Starting new training instead...")
        checkpoint_path = None
    else:
        print(f"✓ Found checkpoint: {checkpoint_path}")
        print(f"  Resuming training from this checkpoint...")
    
    # Build command
    cmd_parts = [
        'python',
        'src/training/train.py',
        '--data_dir', data_dir,
        '--batch_size', str(batch_size),
        '--num_epochs', str(total_epochs),
        '--learning_rate', str(learning_rate),
        '--device', 'auto',
        '--num_workers', '0'  # Windows compatibility
    ]
    
    if checkpoint_path:
        cmd_parts.extend(['--resume', str(checkpoint_path)])
    
    cmd = ' '.join(cmd_parts)
    
    print("\n" + "=" * 70)
    print("RESUMING TRAINING")
    print("=" * 70)
    print(f"\nCommand: {cmd}\n")
    print("=" * 70)
    print("\n💡 Tips:")
    print("   - Press Ctrl+C to pause training at any time")
    print("   - Checkpoints are saved every 5 epochs")
    print("   - You can resume again later using this same script")
    print("   - Training will continue from the last checkpoint\n")
    print("=" * 70 + "\n")
    
    # Execute command
    os.system(cmd)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Resume training from checkpoint')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Total number of epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--data_dir', type=str, default='training_data/signatures',
                       help='Data directory (default: training_data/signatures)')
    
    args = parser.parse_args()
    
    resume_training(
        total_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        data_dir=args.data_dir
    )

