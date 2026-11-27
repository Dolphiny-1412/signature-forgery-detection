"""
Test Model Accuracy Script
Comprehensive model testing with detailed accuracy metrics.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.model_factory import load_model_from_checkpoint
from src.data.preprocessing import create_dataloaders
from src.utils.metrics import calculate_comprehensive_metrics


def test_model_accuracy(
    checkpoint_path: str = 'checkpoints/best_checkpoint.pth',
    data_dir: str = 'training_data/signatures',
    batch_size: int = 32,
    device: str = 'auto',
    threshold: float = 0.5
):
    """
    Test model accuracy on test and validation sets.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_dir: Path to signature data directory
        batch_size: Batch size for evaluation
        device: Device to use ('auto', 'cuda', or 'cpu')
        threshold: Similarity threshold for classification
    """
    print("=" * 80)
    print("MODEL ACCURACY TEST")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Set device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"🔧 Configuration:")
    print(f"   Checkpoint: {checkpoint_path}")
    print(f"   Data Directory: {data_dir}")
    print(f"   Device: {device}")
    print(f"   Batch Size: {batch_size}")
    print(f"   Threshold: {threshold}")
    print()
    
    # Check if checkpoint exists
    if not Path(checkpoint_path).exists():
        print(f"❌ ERROR: Checkpoint not found at {checkpoint_path}")
        print("   Please train a model first or check the checkpoint path.")
        return None
    
    # Load model
    print("📦 Loading Model...")
    try:
        model = load_model_from_checkpoint(
            checkpoint_path=checkpoint_path,
            model_type='siamese_cnn',  # Will auto-detect from checkpoint if available
            device=device
        )
        print(f"   ✓ Model loaded successfully!")
        print(f"   - Model Type: {model.__class__.__name__}")
        print(f"   - Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print()
    except Exception as e:
        print(f"   ✗ Failed to load model: {e}")
        return None
    
    # Create data loaders
    print("📊 Preparing Data...")
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=0  # Set to 0 for Windows compatibility
        )
        print(f"   ✓ Data loaders created")
        print(f"   - Train batches: {len(train_loader)}")
        print(f"   - Validation batches: {len(val_loader)}")
        print(f"   - Test batches: {len(test_loader)}")
        print()
    except Exception as e:
        print(f"   ✗ Failed to create data loaders: {e}")
        return None
    
    # Evaluate on test set
    print("🧪 Testing on TEST SET...")
    test_metrics = evaluate_dataset(model, test_loader, device, threshold, "Test")
    
    # Evaluate on validation set
    print("\n🧪 Testing on VALIDATION SET...")
    val_metrics = evaluate_dataset(model, val_loader, device, threshold, "Validation")
    
    # Print comprehensive results
    print("\n" + "=" * 80)
    print("ACCURACY RESULTS SUMMARY")
    print("=" * 80)
    print()
    
    # Accuracy Section (Prominent)
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "MODEL ACCURACY METRICS" + " " * 37 + "║")
    print("╠" + "═" * 78 + "╣")
    print("║" + " " * 78 + "║")
    print("║" + " " * 10 + f"TEST SET ACCURACY:        {test_metrics['accuracy']:.2%}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 10 + f"VALIDATION SET ACCURACY:  {val_metrics['accuracy']:.2%}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 78 + "║")
    print("║" + " " * 10 + f"ROC AUC (Test):           {test_metrics['roc_auc']:.4f}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 10 + f"ROC AUC (Validation):      {val_metrics['roc_auc']:.4f}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 78 + "║")
    print("║" + " " * 10 + f"EER - Equal Error Rate:    {test_metrics['eer']:.4f}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 10 + f"EER Threshold:            {test_metrics['eer_threshold']:.4f}" + " " * (78 - 10 - 30) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")
    print()
    
    # Detailed Metrics Section
    print("📊 DETAILED METRICS")
    print("-" * 80)
    print()
    
    print("TEST SET PERFORMANCE:")
    print(f"  Accuracy:        {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']:.2%})")
    print(f"  Precision:       {test_metrics['precision']:.4f}")
    print(f"  Recall:          {test_metrics['recall']:.4f}")
    print(f"  F1-Score:        {test_metrics['f1_score']:.4f}")
    print(f"  ROC AUC:         {test_metrics['roc_auc']:.4f}")
    print(f"  EER:             {test_metrics['eer']:.4f}")
    print(f"  FAR (False Accept): {test_metrics['far']:.4f} ({test_metrics['far']:.2%})")
    print(f"  FRR (False Reject): {test_metrics['frr']:.4f} ({test_metrics['frr']:.2%})")
    print(f"  Test Samples:    {test_metrics['total_samples']}")
    print(f"  Genuine:         {test_metrics['genuine_samples']}")
    print(f"  Forgeries:       {test_metrics['forgery_samples']}")
    print()
    
    print("VALIDATION SET PERFORMANCE:")
    print(f"  Accuracy:        {val_metrics['accuracy']:.4f} ({val_metrics['accuracy']:.2%})")
    print(f"  Precision:       {val_metrics['precision']:.4f}")
    print(f"  Recall:          {val_metrics['recall']:.4f}")
    print(f"  F1-Score:        {val_metrics['f1_score']:.4f}")
    print(f"  ROC AUC:         {val_metrics['roc_auc']:.4f}")
    print(f"  EER:             {val_metrics['eer']:.4f}")
    print(f"  FAR (False Accept): {val_metrics['far']:.4f} ({val_metrics['far']:.2%})")
    print(f"  FRR (False Reject): {val_metrics['frr']:.4f} ({val_metrics['frr']:.2%})")
    print(f"  Validation Samples: {val_metrics['total_samples']}")
    print()
    
    # Performance Assessment
    print("📈 PERFORMANCE ASSESSMENT")
    print("-" * 80)
    
    test_acc = test_metrics['accuracy']
    val_acc = val_metrics['accuracy']
    acc_diff = abs(test_acc - val_acc)
    
    print(f"  Test Accuracy:     {test_acc:.2%}")
    print(f"  Validation Accuracy: {val_acc:.2%}")
    print(f"  Difference:       {acc_diff:.2%}")
    print()
    
    if test_acc >= 0.95:
        print("  ✅ EXCELLENT: Model accuracy is 95% or higher!")
    elif test_acc >= 0.90:
        print("  ✅ VERY GOOD: Model accuracy is 90% or higher!")
    elif test_acc >= 0.85:
        print("  ✅ GOOD: Model accuracy is 85% or higher!")
    elif test_acc >= 0.80:
        print("  ⚠️  FAIR: Model accuracy is 80% or higher. Consider more training.")
    elif test_acc >= 0.70:
        print("  ⚠️  MODERATE: Model accuracy is 70% or higher. Retraining recommended.")
    else:
        print("  ❌ POOR: Model accuracy is below 70%. Retraining strongly recommended.")
    
    if acc_diff < 0.05:
        print("  ✅ Good generalization: Test and validation accuracies are similar.")
    elif acc_diff < 0.10:
        print("  ⚠️  Moderate difference: Some overfitting may be present.")
    else:
        print("  ❌ Large difference: Possible overfitting. Consider regularization.")
    
    print()
    
    # Recommendations
    print("💡 RECOMMENDATIONS")
    print("-" * 80)
    
    if test_acc < 0.85:
        print("  • Continue training to improve accuracy")
        print("  • Consider adjusting learning rate or training for more epochs")
        print("  • Check if data augmentation is helping")
    else:
        print("  • Model performance is good!")
        print("  • Consider fine-tuning threshold for your specific use case")
        print("  • Monitor performance on real-world data")
    
    if test_metrics['far'] > 0.10:
        print("  • High False Acceptance Rate - consider increasing threshold")
    if test_metrics['frr'] > 0.10:
        print("  • High False Rejection Rate - consider decreasing threshold")
    
    print()
    print("=" * 80)
    print("Testing Complete!")
    print("=" * 80)
    
    return {
        'test_metrics': test_metrics,
        'validation_metrics': val_metrics,
        'model_info': {
            'checkpoint': checkpoint_path,
            'model_type': model.__class__.__name__,
            'parameters': sum(p.numel() for p in model.parameters())
        }
    }


def evaluate_dataset(model, data_loader, device, threshold, dataset_name):
    """Evaluate model on a dataset."""
    model.eval()
    all_labels = []
    all_similarities = []
    
    print(f"   Processing {len(data_loader)} batches...", end='', flush=True)
    
    with torch.no_grad():
        for batch_idx, (img1, img2, labels) in enumerate(data_loader):
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)
            
            # Forward pass
            emb1, emb2, similarity = model(img1, img2)
            
            # Store results
            all_similarities.extend(similarity.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(".", end='', flush=True)
    
    print(" Done!")
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_scores = np.array(all_similarities)
    
    # Calculate comprehensive metrics
    metrics = calculate_comprehensive_metrics(y_true, y_scores, threshold=threshold)
    
    # Add sample counts
    metrics['total_samples'] = len(y_true)
    metrics['genuine_samples'] = int(np.sum(y_true))
    metrics['forgery_samples'] = int(len(y_true) - np.sum(y_true))
    
    return metrics


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test model accuracy')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_checkpoint.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='training_data/signatures',
                       help='Path to signature data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Similarity threshold for classification')
    
    args = parser.parse_args()
    
    # Run test
    results = test_model_accuracy(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        device=args.device,
        threshold=args.threshold
    )
    
    if results:
        # Save results to file
        import json
        output_file = Path('test_results.json')
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n📄 Results saved to: {output_file}")


if __name__ == "__main__":
    main()

