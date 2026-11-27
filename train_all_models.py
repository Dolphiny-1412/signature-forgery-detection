"""
Train all available models for signature verification.
Trains: Siamese CNN, Fast CNN, RNN, CNN-RNN Hybrid, RNN-CNN Hybrid
"""

import os
import sys
import torch
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.training.train import Trainer
from src.models.model_factory import ModelFactory
from src.models.siamese_cnn import ContrastiveLoss
from src.data.preprocessing import create_dataloaders
from src.data.data_detector import auto_detect_data_directory, get_data_info
import torch.optim as optim


def train_model(
    model_type: str,
    model_name: str,
    data_dir: str,
    num_epochs: int,
    batch_size: int,
    device: str,
    save_dir: str = 'checkpoints'
):
    """Train a single model."""
    
    print("=" * 80)
    print(f"TRAINING: {model_name}")
    print(f"Model Type: {model_type}")
    print("=" * 80)
    print()
    
    # Create model-specific checkpoint directory
    model_checkpoint_dir = Path(save_dir) / model_type
    model_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for existing checkpoint
    checkpoint_path = model_checkpoint_dir / 'latest_checkpoint.pth'
    start_epoch = 0
    
    # Create data loaders
    print("[INFO] Preparing data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=0  # Windows compatibility
    )
    print(f"✓ Data loaders ready")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print()
    
    # Create model with appropriate parameters
    print("🤖 Creating model...")
    if model_type == 'rnn':
        model = ModelFactory.create_model(
            model_type=model_type,
            input_channels=3,
            embedding_dim=128,
            hidden_size=256,
            num_layers=2,
            rnn_type='LSTM',
            bidirectional=True
        )
    elif model_type in ['cnn_rnn', 'rnn_cnn']:
        model = ModelFactory.create_model(
            model_type=model_type,
            input_channels=3,
            embedding_dim=128,
            rnn_hidden_dim=256,
            rnn_layers=2,
            rnn_type='LSTM'
        )
    else:
        model = ModelFactory.create_model(
            model_type=model_type,
            input_channels=3,
            embedding_dim=128
        )
    
    print(f"✓ Model created: {model.__class__.__name__}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    # Create loss, optimizer, scheduler
    criterion = ContrastiveLoss(margin=2.0)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=str(model_checkpoint_dir),
        log_dir=f'logs/{model_type}'
    )
    
    # Load checkpoint if exists
    if checkpoint_path.exists():
        print(f"📂 Loading checkpoint from {checkpoint_path}...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            trainer.train_losses = checkpoint.get('train_losses', [])
            trainer.val_losses = checkpoint.get('val_losses', [])
            trainer.val_accuracies = checkpoint.get('val_accuracies', [])
            trainer.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            trainer.best_val_acc = checkpoint.get('best_val_acc', 0.0)
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"✓ Checkpoint loaded - resuming from epoch {start_epoch}")
            print()
        except Exception as e:
            print(f"⚠ Error loading checkpoint: {e}")
            print("  Starting fresh training")
            print()
    
    # Calculate epochs needed
    epochs_needed = num_epochs - start_epoch
    
    if epochs_needed <= 0:
        print(f"✓ Model already trained for {num_epochs} epochs")
        print()
        return
    
    print(f"[STARTING] Starting training...")
    print(f"   Epochs to train: {epochs_needed}")
    print(f"   Device: {device}")
    print()
    print("=" * 80)
    print()
    
    try:
        # Train model
        trainer.train(num_epochs=epochs_needed, save_every=5)
        
        print()
        print("=" * 80)
        print(f"[OK] {model_name} TRAINING COMPLETED")
        print("=" * 80)
        if trainer.val_accuracies:
            print(f"Final Validation Accuracy: {trainer.val_accuracies[-1]:.2%}")
        if trainer.val_losses:
            print(f"Final Validation Loss: {trainer.val_losses[-1]:.4f}")
        print(f"Checkpoints saved to: {model_checkpoint_dir}")
        print()
        
    except KeyboardInterrupt:
        print()
        print("=" * 80)
        print(f"[PAUSED] {model_name} TRAINING PAUSED")
        print("=" * 80)
        print(f"Checkpoint saved. Resume with: --resume {checkpoint_path}")
        print()
    except Exception as e:
        print()
        print("=" * 80)
        print(f"[ERROR] ERROR training {model_name}")
        print("=" * 80)
        print(f"Error: {e}")
        print()


def main():
    """Train all models."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train all signature verification models')
    parser.add_argument('--data_dir', type=str, default='training_data/signatures',
                       help='Path to signature data directory')
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='Number of training epochs per model')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['siamese_cnn', 'fast_cnn', 'rnn', 'cnn_rnn', 'rnn_cnn'],
                       help='Models to train (default: all)')
    parser.add_argument('--skip_trained', action='store_true',
                       help='Skip models that are already fully trained')
    
    args = parser.parse_args()
    
    # Auto-detect data directory if not specified
    data_dir = args.data_dir
    if data_dir is None or data_dir == 'training_data/signatures':
        print("\n" + "=" * 60)
        print("[INFO] Auto-detecting signature data...")
        print("=" * 60)
        
        detected_dir = auto_detect_data_directory()
        if detected_dir:
            data_dir = detected_dir
            print(f"[OK] Data found at: {data_dir}")
            data_info = get_data_info()
            print(f"   Genuine signatures: {data_info['genuine_count']}")
            print(f"   Forgery signatures: {data_info['forgery_count']}")
            print(f"   Structure: {data_info['structure_type']}")
        else:
            # Fallback to default
            data_dir = 'training_data/signatures'
            print(f"⚠️  Could not auto-detect data directory.")
            print(f"   Using default: {data_dir}")
            if not os.path.exists(data_dir):
                print(f"[ERROR] Error: Data directory does not exist: {data_dir}")
                print("\n[TIP] Please specify --data_dir with your data path")
                return
    else:
        print(f"Using specified data directory: {data_dir}")
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print("\n" + "=" * 80)
    print("TRAIN ALL MODELS")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Data Directory: {data_dir}")
    print(f"Device: {device}")
    print(f"Epochs per model: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Models to train: {', '.join(args.models)}")
    print()
    
    # Model names for display
    model_names = {
        'siamese_cnn': 'Siamese CNN',
        'fast_cnn': 'Fast CNN',
        'rnn': 'RNN (LSTM)',
        'cnn_rnn': 'CNN-RNN Hybrid',
        'rnn_cnn': 'RNN-CNN Hybrid'
    }
    
    # Train each model
    total_models = len(args.models)
    current = 0
    
    for model_type in args.models:
        current += 1
        model_name = model_names.get(model_type, model_type.upper())
        
        print(f"\n[{current}/{total_models}] Training {model_name}...")
        print()
        
        try:
            train_model(
                model_type=model_type,
                model_name=model_name,
                data_dir=data_dir,  # Use detected directory
                num_epochs=args.num_epochs,
                batch_size=args.batch_size,
                device=device
            )
        except Exception as e:
            print(f"[ERROR] Failed to train {model_name}: {e}")
            print("Continuing with next model...")
            print()
    
    print("=" * 80)
    print("ALL MODELS TRAINING COMPLETE")
    print("=" * 80)
    print()
    print("[SUMMARY] Summary:")
    print(f"  Models trained: {total_models}")
    print(f"  Checkpoints saved in: checkpoints/[model_type]/")
    print()
    print("[TIP] To test models, run:")
    print("   python test_model_accuracy.py --checkpoint checkpoints/[model_type]/best_checkpoint.pth")
    print()


if __name__ == "__main__":
    main()

