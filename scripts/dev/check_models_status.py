"""
Check training status of all models.
Verifies if models have been fully trained and provides status report.
"""

import os
import json
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from src.models.model_factory import ModelFactory


def check_model_status(model_type: str, checkpoint_dir: str = 'checkpoints') -> Dict:
    """
    Check training status of a single model.
    
    Args:
        model_type: Type of model to check
        checkpoint_dir: Base checkpoint directory
        
    Returns:
        Dictionary with status information
    """
    status = {
        'model_type': model_type,
        'has_checkpoint': False,
        'has_config': False,
        'epochs_completed': 0,
        'epochs_target': 0,
        'is_complete': False,
        'checkpoint_path': None,
        'config_path': None,
        'error': None
    }
    
    checkpoint_path = Path(checkpoint_dir) / model_type / 'best_checkpoint.pth'
    latest_path = Path(checkpoint_dir) / model_type / 'latest_checkpoint.pth'
    config_path = Path(checkpoint_dir) / model_type / 'config.json'
    
    # Check if checkpoint exists
    if checkpoint_path.exists():
        status['has_checkpoint'] = True
        status['checkpoint_path'] = str(checkpoint_path)
    elif latest_path.exists():
        status['has_checkpoint'] = True
        status['checkpoint_path'] = str(latest_path)
    
    # Check if config exists
    if config_path.exists():
        status['has_config'] = True
        status['config_path'] = str(config_path)
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                status['epochs_target'] = config.get('num_epochs', 0)
        except Exception as e:
            status['error'] = f"Error reading config: {e}"
    
    # Check epoch completion
    if status['has_checkpoint']:
        try:
            checkpoint = torch.load(status['checkpoint_path'], map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict):
                status['epochs_completed'] = checkpoint.get('epoch', 0) + 1  # 0-indexed
            else:
                status['epochs_completed'] = 0
        except Exception as e:
            status['error'] = f"Error reading checkpoint: {e}"
    
    # Determine if training is complete
    if status['has_checkpoint'] and status['has_config']:
        if status['epochs_target'] > 0:
            status['is_complete'] = status['epochs_completed'] >= status['epochs_target']
        else:
            # If no target specified, assume complete if checkpoint exists
            status['is_complete'] = True
    
    return status


def check_all_models_status(checkpoint_dir: str = 'checkpoints') -> List[Dict]:
    """
    Check training status of all available models.
    
    Args:
        checkpoint_dir: Base checkpoint directory
        
    Returns:
        List of status dictionaries
    """
    all_status = []
    
    for model_type in ModelFactory.MODEL_TYPES.keys():
        status = check_model_status(model_type, checkpoint_dir)
        all_status.append(status)
    
    return all_status


def print_status_report(statuses: List[Dict], show_details: bool = True):
    """
    Print a formatted status report.
    
    Args:
        statuses: List of status dictionaries
        show_details: Whether to show detailed information
    """
    # Prepare table data
    table_data = []
    for status in statuses:
        model_name = status['model_type']
        
        # Status indicator
        if status['is_complete']:
            indicator = "✅"
            status_text = "Complete"
        elif status['has_checkpoint']:
            indicator = "⚠️"
            status_text = "Partial"
        else:
            indicator = "❌"
            status_text = "Not Trained"
        
        # Epoch info
        if status['epochs_target'] > 0:
            epoch_info = f"{status['epochs_completed']}/{status['epochs_target']}"
        else:
            epoch_info = f"{status['epochs_completed']}" if status['has_checkpoint'] else "N/A"
        
        table_data.append([
            model_name,
            indicator,
            status_text,
            epoch_info,
            "Yes" if status['has_checkpoint'] else "No",
            "Yes" if status['has_config'] else "No"
        ])
    
    # Print table
    print("\n" + "="*80)
    print("MODEL TRAINING STATUS REPORT")
    print("="*80)
    print(f"{'Model':<20} {'Status':<8} {'Training':<12} {'Epochs':<15} {'Checkpoint':<12} {'Config':<8}")
    print("-" * 80)
    for row in table_data:
        print(f"{row[0]:<20} {row[1]:<8} {row[2]:<12} {row[3]:<15} {row[4]:<12} {row[5]:<8}")
    print()
    
    # Print details if requested
    if show_details:
        print("="*80)
        print("DETAILED STATUS")
        print("="*80)
        for status in statuses:
            print(f"\n📊 {status['model_type'].upper()}")
            print(f"   Checkpoint: {'✅' if status['has_checkpoint'] else '❌'}")
            if status['checkpoint_path']:
                print(f"   Path: {status['checkpoint_path']}")
            print(f"   Config: {'✅' if status['has_config'] else '❌'}")
            if status['config_path']:
                print(f"   Path: {status['config_path']}")
            print(f"   Epochs Completed: {status['epochs_completed']}")
            print(f"   Epochs Target: {status['epochs_target']}")
            print(f"   Training Complete: {'✅ Yes' if status['is_complete'] else '❌ No'}")
            if status['error']:
                print(f"   ⚠️ Error: {status['error']}")
        print()


def check_hybrid_models() -> Tuple[bool, bool]:
    """
    Specifically check CNN-RNN and RNN-CNN hybrid models.
    
    Returns:
        Tuple of (cnn_rnn_trained, rnn_cnn_trained)
    """
    statuses = check_all_models_status()
    
    cnn_rnn_status = next((s for s in statuses if s['model_type'] == 'cnn_rnn'), None)
    rnn_cnn_status = next((s for s in statuses if s['model_type'] == 'rnn_cnn'), None)
    
    cnn_rnn_trained = cnn_rnn_status['is_complete'] if cnn_rnn_status else False
    rnn_cnn_trained = rnn_cnn_status['is_complete'] if rnn_cnn_status else False
    
    return cnn_rnn_trained, rnn_cnn_trained


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Check training status of all models")
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints',
        help='Base checkpoint directory'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        default=None,
        choices=list(ModelFactory.MODEL_TYPES.keys()),
        help='Check specific model type only'
    )
    parser.add_argument(
        '--no-details',
        action='store_true',
        help='Hide detailed information'
    )
    
    args = parser.parse_args()
    
    if args.model_type:
        # Check single model
        status = check_model_status(args.model_type, args.checkpoint_dir)
        print_status_report([status], show_details=not args.no_details)
    else:
        # Check all models
        statuses = check_all_models_status(args.checkpoint_dir)
        print_status_report(statuses, show_details=not args.no_details)
        
        # Check hybrid models specifically
        cnn_rnn_trained, rnn_cnn_trained = check_hybrid_models()
        print("="*80)
        print("HYBRID MODELS STATUS")
        print("="*80)
        print(f"CNN-RNN Hybrid: {'✅ Trained' if cnn_rnn_trained else '❌ Not Trained'}")
        print(f"RNN-CNN Hybrid: {'✅ Trained' if rnn_cnn_trained else '❌ Not Trained'}")
        print()


if __name__ == "__main__":
    main()

