"""
Evaluation script for trained Siamese CNN model.
Provides comprehensive evaluation on test set with detailed metrics.
"""

import os
import sys
import torch
import numpy as np
import argparse
from pathlib import Path
import json

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.siamese_cnn import SiameseCNN
from src.data.preprocessing import create_dataloaders
from src.utils.metrics import create_evaluation_plots, calculate_comprehensive_metrics


def load_model(checkpoint_path: str, device: str = 'cuda') -> SiameseCNN:
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model configuration from checkpoint or use defaults
    embedding_dim = 128  # Default value
    if 'config' in checkpoint:
        embedding_dim = checkpoint['config'].get('embedding_dim', 128)
    
    # Create model
    model = SiameseCNN(input_channels=3, embedding_dim=embedding_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"Model trained for {checkpoint['epoch'] + 1} epochs")
    
    return model


def evaluate_model(model: SiameseCNN, test_loader, device: str = 'cuda') -> tuple:
    """Evaluate model on test set."""
    model.eval()
    all_predictions = []
    all_labels = []
    all_similarities = []
    
    print("Evaluating model on test set...")
    
    with torch.no_grad():
        for batch_idx, (img1, img2, labels) in enumerate(test_loader):
            # Move data to device
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)
            
            # Forward pass
            emb1, emb2, similarity = model(img1, img2)
            
            # Store results
            all_predictions.extend(similarity.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_similarities.extend(similarity.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {batch_idx + 1}/{len(test_loader)} batches")
    
    return np.array(all_labels), np.array(all_predictions)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Siamese CNN for signature verification')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='training_data/signatures',
                        help='Path to signature data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Evaluate on test set
    y_true, y_scores = evaluate_model(model, test_loader, device)
    
    print(f"\nEvaluation completed!")
    print(f"Test samples: {len(y_true)}")
    print(f"Genuine samples: {np.sum(y_true)}")
    print(f"Forgery samples: {len(y_true) - np.sum(y_true)}")
    
    # Calculate comprehensive metrics
    print("\nCalculating metrics...")
    metrics = calculate_comprehensive_metrics(y_true, y_scores)
    
    # Print key metrics
    print(f"\nKEY METRICS:")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"Equal Error Rate (EER): {metrics['eer']:.4f}")
    print(f"EER Threshold: {metrics['eer_threshold']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"False Acceptance Rate (FAR): {metrics['far']:.4f}")
    print(f"False Rejection Rate (FRR): {metrics['frr']:.4f}")
    
    # Create evaluation plots and save results
    print(f"\nCreating evaluation plots...")
    create_evaluation_plots(y_true, y_scores, save_dir=str(output_dir))
    
    # Save raw results
    results = {
        'y_true': y_true.tolist(),
        'y_scores': y_scores.tolist(),
        'checkpoint_path': args.checkpoint,
        'data_dir': args.data_dir,
        'test_samples': len(y_true),
        'genuine_samples': int(np.sum(y_true)),
        'forgery_samples': int(len(y_true) - np.sum(y_true))
    }
    
    with open(output_dir / 'raw_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation results saved to: {output_dir}")
    
    # Also evaluate on validation set for comparison
    print(f"\nEvaluating on validation set for comparison...")
    y_true_val, y_scores_val = evaluate_model(model, val_loader, device)
    
    metrics_val = calculate_comprehensive_metrics(y_true_val, y_scores_val)
    
    print(f"\nVALIDATION SET METRICS:")
    print(f"ROC AUC: {metrics_val['roc_auc']:.4f}")
    print(f"Equal Error Rate (EER): {metrics_val['eer']:.4f}")
    print(f"Accuracy: {metrics_val['accuracy']:.4f}")
    
    # Save validation results
    val_results = {
        'y_true': y_true_val.tolist(),
        'y_scores': y_scores_val.tolist(),
        'test_samples': len(y_true_val),
        'genuine_samples': int(np.sum(y_true_val)),
        'forgery_samples': int(len(y_true_val) - np.sum(y_true_val))
    }
    
    with open(output_dir / 'validation_results.json', 'w') as f:
        json.dump(val_results, f, indent=2)
    
    # Create comparison report
    comparison_report = f"""
MODEL EVALUATION COMPARISON REPORT
=================================

TEST SET PERFORMANCE:
--------------------
ROC AUC:        {metrics['roc_auc']:.4f}
EER:            {metrics['eer']:.4f}
Accuracy:       {metrics['accuracy']:.4f}
Precision:      {metrics['precision']:.4f}
Recall:         {metrics['recall']:.4f}
F1-Score:       {metrics['f1_score']:.4f}
FAR:            {metrics['far']:.4f}
FRR:            {metrics['frr']:.4f}

VALIDATION SET PERFORMANCE:
--------------------------
ROC AUC:        {metrics_val['roc_auc']:.4f}
EER:            {metrics_val['eer']:.4f}
Accuracy:       {metrics_val['accuracy']:.4f}
Precision:      {metrics_val['precision']:.4f}
Recall:         {metrics_val['recall']:.4f}
F1-Score:       {metrics_val['f1_score']:.4f}
FAR:            {metrics_val['far']:.4f}
FRR:            {metrics_val['frr']:.4f}

GENERALIZATION ANALYSIS:
-----------------------
AUC Difference: {abs(metrics['roc_auc'] - metrics_val['roc_auc']):.4f}
EER Difference: {abs(metrics['eer'] - metrics_val['eer']):.4f}
Accuracy Difference: {abs(metrics['accuracy'] - metrics_val['accuracy']):.4f}

INTERPRETATION:
--------------
- Small differences indicate good generalization
- Large differences may suggest overfitting
- Test performance is the final measure of model quality
"""
    
    with open(output_dir / 'comparison_report.txt', 'w') as f:
        f.write(comparison_report)
    
    print(comparison_report)
    
    print(f"\nComplete evaluation finished!")
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
