"""
Training script for Siamese CNN signature verification model.
Implements writer-independent training with proper validation.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
import json
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.siamese_cnn import SiameseCNN, ContrastiveLoss
from src.data.preprocessing import create_dataloaders
from src.data.data_detector import auto_detect_data_directory, get_data_info
from src.utils.metrics import plot_training_curves


class Trainer:
    """Trainer class for Siamese CNN model."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler=None,
        device='cuda',
        save_dir='checkpoints',
        log_dir='logs'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        
        # Create directories
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
        # Move model to device
        self.model.to(self.device)
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(
            self.train_loader, 
            desc=f'Epoch {epoch+1} [Train]',
            ncols=100,
            leave=True,
            file=sys.stdout
        )
        for batch_idx, (img1, img2, labels) in enumerate(pbar):
            # Move data to device
            img1 = img1.to(self.device)
            img2 = img2.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            emb1, emb2, similarity = self.model(img1, img2)
            
            # Calculate loss
            loss = self.criterion(emb1, emb2, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
            sys.stdout.flush()  # Ensure output is visible
            
            # Log to tensorboard
            global_step = epoch * num_batches + batch_idx
            self.writer.add_scalar('Train/Loss', loss.item(), global_step)
            self.writer.add_scalar('Train/LearningRate', self.optimizer.param_groups[0]['lr'], global_step)
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate_epoch(self, epoch: int) -> tuple:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(
                self.val_loader, 
                desc=f'Epoch {epoch+1} [Val]',
                ncols=100,
                leave=True,
                file=sys.stdout
            )
            for img1, img2, labels in pbar:
                # Move data to device
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                emb1, emb2, similarity = self.model(img1, img2)
                
                # Calculate loss
                loss = self.criterion(emb1, emb2, labels)
                total_loss += loss.item()
                
                # Store predictions and labels
                all_predictions.extend(similarity.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                avg_loss = total_loss / (len(pbar) + 1) if len(pbar) > 0 else total_loss
                pbar.set_postfix({'Loss': f'{avg_loss:.4f}'})
                sys.stdout.flush()  # Ensure output is visible
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Calculate accuracy (using 0.5 threshold)
        predictions = np.array(all_predictions)
        labels = np.array(all_labels)
        accuracy = np.mean((predictions > 0.5) == labels)
        
        # Log to tensorboard
        self.writer.add_scalar('Val/Loss', avg_loss, epoch)
        self.writer.add_scalar('Val/Accuracy', accuracy, epoch)
        
        return avg_loss, accuracy, predictions, labels
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest checkpoint
        torch.save(checkpoint, self.save_dir / 'latest_checkpoint.pth')
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best_checkpoint.pth')
            print(f"Saved best checkpoint at epoch {epoch+1}")
    
    def train(self, num_epochs: int, save_every: int = 5):
        """Main training loop."""
        print(f"\n{'='*80}")
        print(f"STARTING TRAINING")
        print(f"{'='*80}")
        print(f"Total epochs: {num_epochs}")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Save checkpoint every: {save_every} epochs")
        print(f"{'='*80}\n")
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc, predictions, labels = self.validate_epoch(epoch)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step(val_loss)
            
            # Check if best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            # Print epoch summary with clear formatting
            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1}/{num_epochs} Summary:")
            print(f"{'='*80}")
            print(f"  Train Loss:     {train_loss:.4f}")
            print(f"  Val Loss:       {val_loss:.4f}")
            print(f"  Val Accuracy:   {val_acc:.4f} ({val_acc*100:.2f}%)")
            print(f"  Best Val Acc:   {self.best_val_acc:.4f} ({self.best_val_acc*100:.2f}%)")
            print(f"  Learning Rate:  {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"{'='*80}\n")
        
        # Save final checkpoint
        self.save_checkpoint(num_epochs - 1, False)
        
        # Plot training curves
        plot_training_curves(
            self.train_losses,
            self.val_losses,
            self.val_accuracies,
            save_path=self.save_dir / 'training_curves.png'
        )
        
        # Close tensorboard writer
        self.writer.close()
        
        print("Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train Siamese CNN for signature verification')
    parser.add_argument('--data_dir', type=str, default='training_data/signatures',
                        help='Path to signature data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for regularization')
    parser.add_argument('--embedding_dim', type=int, default=128,
                        help='Embedding dimension')
    parser.add_argument('--margin', type=float, default=2.0,
                        help='Margin for contrastive loss')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory for tensorboard logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Auto-detect data directory if not specified or doesn't exist
    data_dir = args.data_dir
    if not os.path.exists(data_dir) or args.data_dir == 'training_data/signatures':
        print("\n" + "=" * 60)
        print("🔍 Auto-detecting signature data...")
        print("=" * 60)
        
        detected_dir = auto_detect_data_directory()
        if detected_dir:
            data_dir = detected_dir
            print(f"✅ Data found at: {data_dir}")
            data_info = get_data_info()
            print(f"   Genuine signatures: {data_info['genuine_count']}")
            print(f"   Forgery signatures: {data_info['forgery_count']}")
            print(f"   Structure: {data_info['structure_type']}")
        else:
            print("⚠️  Could not auto-detect data directory.")
            print(f"   Using specified directory: {data_dir}")
            if not os.path.exists(data_dir):
                print(f"❌ Error: Data directory does not exist: {data_dir}")
                print("\n💡 Suggestions:")
                print("   1. Place your data in: training_data/signatures/")
                print("   2. Structure: training_data/signatures/{full_org, full_forg}/")
                print("   3. Or specify --data_dir with your data path")
                return
    else:
        print(f"Using specified data directory: {data_dir}")
    
    # Create data loaders
    print("\n" + "=" * 60)
    print("Creating data loaders...")
    print("=" * 60)
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("Creating model...")
    model = SiameseCNN(input_channels=3, embedding_dim=args.embedding_dim)  # RGB input
    
    # Create loss function
    criterion = ContrastiveLoss(margin=args.margin)
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Create scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10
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
        save_dir=args.save_dir,
        log_dir=args.log_dir
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        trainer.train_losses = checkpoint.get('train_losses', [])
        trainer.val_losses = checkpoint.get('val_losses', [])
        trainer.val_accuracies = checkpoint.get('val_accuracies', [])
        trainer.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        trainer.best_val_acc = checkpoint.get('best_val_acc', 0.0)
    
    # Save training configuration
    config = {
        'data_dir': data_dir,  # Use detected directory
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'embedding_dim': args.embedding_dim,
        'margin': args.margin,
        'device': device,
        'start_time': datetime.now().isoformat()
    }
    
    with open(Path(args.save_dir) / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Start training
    trainer.train(args.num_epochs - start_epoch)


if __name__ == "__main__":
    main()
