"""
Checkpoint Setup and Validation Script
Checks if checkpoints exist, validates them, and determines if retraining is needed.
"""

import os
import sys
import torch
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from src.models.model_factory import ModelFactory, load_model_from_checkpoint
except ImportError:
    print("Warning: Could not import ModelFactory. Some checks may be limited.")


class CheckpointChecker:
    """Check and validate checkpoints."""
    
    def __init__(self, checkpoint_dir: str = 'checkpoints'):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.best_checkpoint = self.checkpoint_dir / 'best_checkpoint.pth'
        self.latest_checkpoint = self.checkpoint_dir / 'latest_checkpoint.pth'
        self.config_file = self.checkpoint_dir / 'config.json'
    
    def setup_checkpoint_directory(self) -> bool:
        """Create checkpoint directory if it doesn't exist."""
        try:
            self.checkpoint_dir.mkdir(exist_ok=True)
            print(f"✓ Checkpoint directory ready: {self.checkpoint_dir}")
            return True
        except Exception as e:
            print(f"✗ Failed to create checkpoint directory: {e}")
            return False
    
    def check_checkpoint_exists(self) -> Dict[str, bool]:
        """Check which checkpoint files exist."""
        results = {
            'best_exists': self.best_checkpoint.exists(),
            'latest_exists': self.latest_checkpoint.exists(),
            'config_exists': self.config_file.exists(),
            'directory_exists': self.checkpoint_dir.exists()
        }
        return results
    
    def validate_checkpoint(self, checkpoint_path: Path) -> Tuple[bool, Optional[Dict]]:
        """Validate that a checkpoint can be loaded."""
        if not checkpoint_path.exists():
            return False, None
        
        try:
            # Try to load checkpoint
            checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
            
            # Check required keys
            required_keys = ['model_state_dict']
            has_required = all(key in checkpoint for key in required_keys)
            
            if not has_required:
                return False, {'error': 'Missing required keys in checkpoint'}
            
            # Get checkpoint info
            info = {
                'epoch': checkpoint.get('epoch', 'Unknown'),
                'has_model_weights': 'model_state_dict' in checkpoint,
                'has_optimizer': 'optimizer_state_dict' in checkpoint,
                'has_training_history': 'train_losses' in checkpoint,
                'model_type': checkpoint.get('model_type', 'Unknown'),
                'best_val_acc': checkpoint.get('best_val_acc', None),
                'best_val_loss': checkpoint.get('best_val_loss', None),
                'file_size_mb': checkpoint_path.stat().st_size / (1024 * 1024)
            }
            
            return True, info
            
        except Exception as e:
            return False, {'error': str(e)}
    
    def check_training_data(self, data_dir: str = 'training_data/signatures') -> Dict:
        """Check if training data is available."""
        data_path = Path(data_dir)
        results = {
            'exists': data_path.exists(),
            'has_genuine': False,
            'has_forgery': False,
            'genuine_count': 0,
            'forgery_count': 0,
            'ready_for_training': False
        }
        
        if not data_path.exists():
            return results
        
        # Check for genuine signatures
        genuine_dir = data_path / 'full_org'
        forgery_dir = data_path / 'full_forg'
        
        if genuine_dir.exists():
            genuine_files = list(genuine_dir.glob('*.png')) + list(genuine_dir.glob('*.jpg'))
            results['has_genuine'] = len(genuine_files) > 0
            results['genuine_count'] = len(genuine_files)
        
        if forgery_dir.exists():
            forgery_files = list(forgery_dir.glob('*.png')) + list(forgery_dir.glob('*.jpg'))
            results['has_forgery'] = len(forgery_files) > 0
            results['forgery_count'] = len(forgery_files)
        
        # Ready if both genuine and forgery data exist
        results['ready_for_training'] = results['has_genuine'] and results['has_forgery']
        
        return results
    
    def determine_retraining_needed(self) -> Tuple[bool, str]:
        """Determine if retraining is needed."""
        exists = self.check_checkpoint_exists()
        
        # No checkpoints at all
        if not exists['best_exists'] and not exists['latest_exists']:
            return True, "No checkpoints found. Training required."
        
        # Check if best checkpoint is valid
        if exists['best_exists']:
            is_valid, info = self.validate_checkpoint(self.best_checkpoint)
            if not is_valid:
                return True, f"Best checkpoint exists but is invalid: {info.get('error', 'Unknown error')}"
            
            # Check training completion
            best_epoch = info.get('epoch', 0)
            latest_epoch = 0
            if exists['latest_exists']:
                _, latest_info = self.validate_checkpoint(self.latest_checkpoint)
                latest_epoch = latest_info.get('epoch', 0) if latest_info else 0
            
            # Check config for planned epochs
            planned_epochs = 50  # Default
            if self.config_file.exists():
                try:
                    with open(self.config_file, 'r') as f:
                        config = json.load(f)
                        planned_epochs = config.get('num_epochs', 50)
                except:
                    pass
            
            # Check if training was incomplete
            if latest_epoch > 0 and latest_epoch < planned_epochs - 1:
                completion_pct = (latest_epoch + 1) / planned_epochs * 100
                return True, f"Training incomplete: {latest_epoch + 1}/{planned_epochs} epochs ({completion_pct:.1f}%). Consider continuing training."
            
            # Check if model is untrained (very low accuracy or no training history)
            if info.get('best_val_acc') is not None:
                if info['best_val_acc'] < 0.5:  # Less than 50% accuracy
                    return True, f"Model accuracy is low ({info['best_val_acc']:.2%}). Retraining recommended."
            
            # Check if checkpoint is very old or incomplete
            if info.get('epoch', 0) == 0 and not info.get('has_training_history'):
                return True, "Checkpoint appears to be from untrained model. Training required."
        
        return False, "Checkpoint is valid. No retraining needed."
    
    def get_checkpoint_info(self) -> Dict:
        """Get comprehensive checkpoint information."""
        info = {
            'checkpoint_directory': str(self.checkpoint_dir),
            'exists': self.check_checkpoint_exists(),
            'best_checkpoint': {},
            'latest_checkpoint': {},
            'training_data': {},
            'retraining_needed': False,
            'retraining_reason': ''
        }
        
        # Validate best checkpoint
        if self.best_checkpoint.exists():
            is_valid, details = self.validate_checkpoint(self.best_checkpoint)
            info['best_checkpoint'] = {
                'exists': True,
                'valid': is_valid,
                'details': details
            }
        else:
            info['best_checkpoint'] = {'exists': False}
        
        # Validate latest checkpoint
        if self.latest_checkpoint.exists():
            is_valid, details = self.validate_checkpoint(self.latest_checkpoint)
            info['latest_checkpoint'] = {
                'exists': True,
                'valid': is_valid,
                'details': details
            }
        else:
            info['latest_checkpoint'] = {'exists': False}
        
        # Check training data
        info['training_data'] = self.check_training_data()
        
        # Determine if retraining needed
        retrain_needed, reason = self.determine_retraining_needed()
        info['retraining_needed'] = retrain_needed
        info['retraining_reason'] = reason
        
        return info
    
    def print_report(self):
        """Print a comprehensive checkpoint report."""
        print("=" * 70)
        print("CHECKPOINT SETUP AND VALIDATION REPORT")
        print("=" * 70)
        print()
        
        # Setup directory
        print("📁 Directory Setup:")
        self.setup_checkpoint_directory()
        print()
        
        # Check existence
        print("📋 Checkpoint Files:")
        exists = self.check_checkpoint_exists()
        print(f"   Directory exists: {'✓' if exists['directory_exists'] else '✗'}")
        print(f"   best_checkpoint.pth: {'✓' if exists['best_exists'] else '✗'}")
        print(f"   latest_checkpoint.pth: {'✓' if exists['latest_exists'] else '✗'}")
        print(f"   config.json: {'✓' if exists['config_exists'] else '✗'}")
        print()
        
        # Validate best checkpoint
        print("🔍 Best Checkpoint Validation:")
        if exists['best_exists']:
            is_valid, details = self.validate_checkpoint(self.best_checkpoint)
            if is_valid:
                print("   ✓ Checkpoint is valid and can be loaded")
                print(f"   - Epoch: {details.get('epoch', 'Unknown')}")
                print(f"   - Model Type: {details.get('model_type', 'Unknown')}")
                print(f"   - File Size: {details.get('file_size_mb', 0):.2f} MB")
                if details.get('best_val_acc') is not None:
                    print(f"   - Best Validation Accuracy: {details['best_val_acc']:.2%}")
                if details.get('best_val_loss') is not None:
                    print(f"   - Best Validation Loss: {details['best_val_loss']:.4f}")
            else:
                print(f"   ✗ Checkpoint is invalid: {details.get('error', 'Unknown error')}")
        else:
            print("   ✗ Best checkpoint not found")
        print()
        
        # Validate latest checkpoint
        print("🔍 Latest Checkpoint Validation:")
        if exists['latest_exists']:
            is_valid, details = self.validate_checkpoint(self.latest_checkpoint)
            if is_valid:
                print("   ✓ Checkpoint is valid")
                print(f"   - Epoch: {details.get('epoch', 'Unknown')}")
            else:
                print(f"   ✗ Checkpoint is invalid: {details.get('error', 'Unknown error')}")
        else:
            print("   ✗ Latest checkpoint not found")
        print()
        
        # Check training data
        print("📊 Training Data Status:")
        data_info = self.check_training_data()
        print(f"   Data directory exists: {'✓' if data_info['exists'] else '✗'}")
        print(f"   Genuine signatures: {data_info['genuine_count']} files")
        print(f"   Forged signatures: {data_info['forgery_count']} files")
        print(f"   Ready for training: {'✓' if data_info['ready_for_training'] else '✗'}")
        print()
        
        # Retraining recommendation
        print("🎯 Retraining Recommendation:")
        retrain_needed, reason = self.determine_retraining_needed()
        if retrain_needed:
            print(f"   ⚠️  RETRAINING NEEDED")
            print(f"   Reason: {reason}")
            print()
            print("   To train a model, run:")
            print("   python src/training/train.py --num_epochs 100")
        else:
            print(f"   ✓ No retraining needed")
            print(f"   Your checkpoint is valid and ready to use!")
        print()
        
        # Test model loading
        print("🧪 Testing Model Loading:")
        if exists['best_exists']:
            try:
                is_valid, _ = self.validate_checkpoint(self.best_checkpoint)
                if is_valid:
                    # Try to actually load the model
                    try:
                        checkpoint = torch.load(str(self.best_checkpoint), map_location='cpu', weights_only=False)
                        model_type = checkpoint.get('model_type', 'siamese_cnn')
                        model = ModelFactory.create_model(model_type=model_type)
                        model.load_state_dict(checkpoint['model_state_dict'])
                        print("   ✓ Model can be loaded successfully!")
                        print(f"   - Model Type: {model.__class__.__name__}")
                        print(f"   - Parameters: {sum(p.numel() for p in model.parameters()):,}")
                    except Exception as e:
                        print(f"   ✗ Model loading failed: {e}")
                else:
                    print("   ✗ Cannot test loading - checkpoint is invalid")
            except Exception as e:
                print(f"   ✗ Error testing model: {e}")
        else:
            print("   ✗ Cannot test - no checkpoint found")
        print()
        
        print("=" * 70)


def main():
    """Main function."""
    checker = CheckpointChecker()
    checker.print_report()
    
    # Save report to file
    info = checker.get_checkpoint_info()
    report_file = Path('checkpoints') / 'checkpoint_report.json'
    with open(report_file, 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f"📄 Detailed report saved to: {report_file}")


if __name__ == "__main__":
    main()

