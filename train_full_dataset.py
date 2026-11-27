#!/usr/bin/env python3
"""
Training script for Siamese CNN using the full signature dataset.
Custom implementation for the specific dataset structure.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
import json
from datetime import datetime
import pandas as pd
from PIL import Image
import random
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append('src')

from src.models.siamese_cnn import SiameseCNN, ContrastiveLoss
from src.data.preprocessing import SignaturePreprocessor


class SignaturePairDataset(Dataset):
    """Dataset for signature pairs from CSV files."""
    
    def __init__(self, csv_path, data_dir, preprocessor, augment=False):
        self.data_dir = data_dir
        self.preprocessor = preprocessor
        self.augment = augment
        
        # Load CSV data
        self.df = pd.read_csv(csv_path, header=None, names=['genuine', 'forgery', 'label'])
        
        # Convert labels: 1 = genuine pair, 0 = forgery pair
        self.df['label'] = self.df['label'].astype(int)
        
        print(f"Loaded {len(self.df)} signature pairs")
        print(f"Genuine pairs: {sum(self.df['label'] == 1)}")
        print(f"Forgery pairs: {sum(self.df['label'] == 0)}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load images
        genuine_path = os.path.join(self.data_dir, 'train', row['genuine'])
        forgery_path = os.path.join(self.data_dir, 'train', row['forgery'])
        
        try:
            genuine_img = Image.open(genuine_path).convert('L')
            forgery_img = Image.open(forgery_path).convert('L')
        except Exception as e:
            print(f"Error loading images: {e}")
            # Return dummy images if loading fails
            genuine_img = Image.new('L', (224, 224), 'white')
            forgery_img = Image.new('L', (224, 224), 'white')
        
        # Preprocess images
        genuine_tensor = self.preprocessor.preprocess_pil_image(genuine_img, augment=self.augment)
        forgery_tensor = self.preprocessor.preprocess_pil_image(forgery_img, augment=self.augment)
        
        # Label: 1 for genuine pairs, 0 for forgery pairs
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return genuine_tensor, forgery_tensor, label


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
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        # Initialize logging
        self.writer = SummaryWriter(log_dir)
        
        # Training state
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch_idx, (img1, img2, labels) in enumerate(pbar):
            img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            emb1, emb2, similarity = self.model(img1, img2)
            
            # Calculate loss
            loss = self.criterion(emb1, emb2, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            total += labels.size(0)
            
            # Calculate accuracy (threshold at 0.5)
            predictions = (similarity > 0.5).float()
            correct += (predictions == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        self.train_losses.append(avg_loss)
        self.train_accuracies.append(accuracy)
        
        return avg_loss, accuracy
    
    def validate_epoch(self, epoch):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} [Val]')
            
            for img1, img2, labels in pbar:
                img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
                
                # Forward pass
                emb1, emb2, similarity = self.model(img1, img2)
                
                # Calculate loss
                loss = self.criterion(emb1, emb2, labels)
                
                # Statistics
                total_loss += loss.item()
                total += labels.size(0)
                
                # Calculate accuracy
                predictions = (similarity > 0.5).float()
                correct += (predictions == labels).sum().item()
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * correct / total:.2f}%'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'best_val_loss': self.best_val_loss
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest checkpoint
        torch.save(checkpoint, os.path.join(self.save_dir, 'latest_checkpoint.pth'))
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, 'best_checkpoint.pth'))
            print(f"New best model saved at epoch {epoch+1}")
    
    def train(self, num_epochs):
        """Train the model."""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print("-" * 50)
        
        for epoch in range(num_epochs):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate_epoch(epoch)
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step(val_loss)
            
            # Log metrics
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            
            # Print epoch results
            print(f"Epoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save checkpoint if best
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, is_best)
            
            print("-" * 50)
        
        print("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train Siamese CNN on full signature dataset')
    parser.add_argument('--data_dir', type=str, default='images/archive (1)/sign_data/sign_data',
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of worker processes for data loading')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create preprocessor
    preprocessor = SignaturePreprocessor(target_size=(224, 224))
    
    # Create datasets
    train_csv = os.path.join(args.data_dir, 'train_data.csv')
    test_csv = os.path.join(args.data_dir, 'test_data.csv')
    
    print("Creating datasets...")
    train_dataset = SignaturePairDataset(train_csv, args.data_dir, preprocessor, augment=True)
    val_dataset = SignaturePairDataset(test_csv, args.data_dir, preprocessor, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    print("Creating model...")
    model = SiameseCNN(input_channels=3, embedding_dim=128)
    model.to(device)
    
    # Create loss function and optimizer
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir='checkpoints',
        log_dir='logs'
    )
    
    # Start training
    trainer.train(args.epochs)
    
    print("Training completed successfully!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Model saved to: {trainer.save_dir}")


if __name__ == "__main__":
    main()
