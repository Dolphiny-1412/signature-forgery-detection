"""
Evaluation metrics for signature verification system.
Includes ROC, AUC, EER, FAR/FRR calculations and plotting utilities.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Tuple, Dict, List, Optional
import pandas as pd
from pathlib import Path


def calculate_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Calculate Equal Error Rate (EER) and corresponding threshold.
    
    Args:
        y_true: True binary labels
        y_scores: Predicted scores/probabilities
        
    Returns:
        Tuple of (EER, threshold)
    """
    # Handle edge cases
    if len(np.unique(y_true)) < 2:
        # All labels are the same - return default values
        return 1.0, 0.5
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    # Calculate absolute differences between FPR and FNR
    differences = np.absolute(fnr - fpr)
    
    # Handle NaN values
    if np.all(np.isnan(differences)):
        return 1.0, 0.5
    
    # Find the threshold where FPR and FNR are closest
    min_idx = np.nanargmin(differences)
    eer_threshold = thresholds[min_idx]
    eer = fpr[min_idx]
    
    return eer, eer_threshold


def calculate_far_frr(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> Tuple[float, float]:
    """
    Calculate False Acceptance Rate (FAR) and False Rejection Rate (FRR).
    
    Args:
        y_true: True binary labels (1 for genuine, 0 for forgery)
        y_scores: Predicted scores/probabilities
        threshold: Decision threshold
        
    Returns:
        Tuple of (FAR, FRR)
    """
    y_pred = (y_scores >= threshold).astype(int)
    
    # Handle edge cases where confusion matrix might not have all 4 values
    try:
        cm = confusion_matrix(y_true, y_pred)
        if cm.size == 1:
            # Only one class present
            if y_true[0] == 1:  # All positive
                tp = cm[0, 0] if y_pred[0] == 1 else 0
                fn = len(y_true) - tp
                tn, fp = 0, 0
            else:  # All negative
                tn = cm[0, 0] if y_pred[0] == 0 else 0
                fp = len(y_true) - tn
                tp, fn = 0, 0
        else:
            # Normal case - 2x2 confusion matrix
            tn, fp, fn, tp = cm.ravel()
    except ValueError:
        # Fallback for edge cases
        tn = fp = fn = tp = 0
    
    # FAR: False Acceptance Rate (Type I error)
    # Probability of accepting a forgery as genuine
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # FRR: False Rejection Rate (Type II error)
    # Probability of rejecting a genuine signature as forgery
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    return far, frr


def calculate_comprehensive_metrics(y_true: np.ndarray, y_scores: np.ndarray, threshold: Optional[float] = None) -> Dict:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true: True binary labels
        y_scores: Predicted scores/probabilities
        threshold: Decision threshold (if None, uses EER threshold)
        
    Returns:
        Dictionary containing all metrics
    """
    # Calculate ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    # Calculate EER
    eer, eer_threshold = calculate_eer(y_true, y_scores)
    
    # Use EER threshold if no threshold provided
    if threshold is None:
        threshold = eer_threshold
    
    # Calculate FAR and FRR
    far, frr = calculate_far_frr(y_true, y_scores, threshold)
    
    # Calculate binary predictions
    y_pred = (y_scores >= threshold).astype(int)
    
    # Calculate standard metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Calculate precision-recall curve
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(pr_recall, pr_precision)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'eer': eer,
        'eer_threshold': eer_threshold,
        'far': far,
        'frr': frr,
        'threshold': threshold,
        'confusion_matrix': cm,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'fpr': fpr,
        'tpr': tpr,
        'roc_thresholds': roc_thresholds,
        'pr_precision': pr_precision,
        'pr_recall': pr_recall,
        'pr_thresholds': pr_thresholds
    }
    
    return metrics


def plot_roc_curve(metrics: Dict, save_path: Optional[str] = None, show: bool = True):
    """Plot ROC curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(metrics['fpr'], metrics['tpr'], color='darkorange', lw=2,
             label=f'ROC curve (AUC = {metrics["roc_auc"]:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    
    # Mark EER point
    eer_idx = np.argmin(np.abs(metrics['roc_thresholds'] - metrics['eer_threshold']))
    plt.plot(metrics['fpr'][eer_idx], metrics['tpr'][eer_idx], 'ro', markersize=8,
             label=f'EER = {metrics["eer"]:.3f}')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FAR)')
    plt.ylabel('True Positive Rate (1 - FRR)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def plot_precision_recall_curve(metrics: Dict, save_path: Optional[str] = None, show: bool = True):
    """Plot Precision-Recall curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(metrics['pr_recall'], metrics['pr_precision'], color='blue', lw=2,
             label=f'PR curve (AUC = {metrics["pr_auc"]:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(metrics: Dict, save_path: Optional[str] = None, show: bool = True):
    """Plot confusion matrix."""
    plt.figure(figsize=(8, 6))
    
    # Create labels
    labels = ['Forgery', 'Genuine']
    
    # Plot heatmap
    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def plot_far_frr_curve(y_true: np.ndarray, y_scores: np.ndarray, save_path: Optional[str] = None, show: bool = True):
    """Plot FAR and FRR curves vs threshold."""
    # Calculate thresholds
    thresholds = np.linspace(0, 1, 100)
    far_values = []
    frr_values = []
    
    for threshold in thresholds:
        far, frr = calculate_far_frr(y_true, y_scores, threshold)
        far_values.append(far)
        frr_values.append(frr)
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, far_values, 'r-', label='FAR (False Acceptance Rate)', linewidth=2)
    plt.plot(thresholds, frr_values, 'b-', label='FRR (False Rejection Rate)', linewidth=2)
    
    # Find and mark EER point
    eer, eer_threshold = calculate_eer(y_true, y_scores)
    plt.axvline(x=eer_threshold, color='green', linestyle='--', alpha=0.7, label=f'EER Threshold = {eer_threshold:.3f}')
    plt.axhline(y=eer, color='green', linestyle='--', alpha=0.7, label=f'EER = {eer:.3f}')
    
    plt.xlabel('Threshold')
    plt.ylabel('Error Rate')
    plt.title('FAR and FRR vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def plot_training_curves(train_losses: List[float], val_losses: List[float], val_accuracies: List[float],
                        save_path: Optional[str] = None, show: bool = True):
    """Plot training curves."""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, val_accuracies, 'g-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def generate_evaluation_report(metrics: Dict, save_path: Optional[str] = None) -> str:
    """Generate a comprehensive evaluation report."""
    report = f"""
SIGNATURE VERIFICATION EVALUATION REPORT
========================================

PERFORMANCE METRICS:
-------------------
Accuracy:           {metrics['accuracy']:.4f}
Precision:          {metrics['precision']:.4f}
Recall:             {metrics['recall']:.4f}
F1-Score:           {metrics['f1_score']:.4f}

ROC ANALYSIS:
------------
ROC AUC:            {metrics['roc_auc']:.4f}
Equal Error Rate:   {metrics['eer']:.4f}
EER Threshold:      {metrics['eer_threshold']:.4f}

ERROR RATES:
-----------
False Acceptance Rate (FAR):  {metrics['far']:.4f}
False Rejection Rate (FRR):   {metrics['frr']:.4f}
Decision Threshold:           {metrics['threshold']:.4f}

PRECISION-RECALL:
----------------
PR AUC:             {metrics['pr_auc']:.4f}

CONFUSION MATRIX:
----------------
True Negatives:     {metrics['true_negatives']}
False Positives:    {metrics['false_positives']}
False Negatives:    {metrics['false_negatives']}
True Positives:     {metrics['true_positives']}

INTERPRETATION:
--------------
- Lower EER indicates better performance (ideal: 0.0)
- Higher ROC AUC indicates better discrimination (ideal: 1.0)
- FAR: Probability of accepting a forgery as genuine
- FRR: Probability of rejecting a genuine signature as forgery
- Balance between FAR and FRR depends on security requirements

SECURITY RECOMMENDATIONS:
------------------------
- For high-security applications: Use lower threshold (higher FRR, lower FAR)
- For user-friendly applications: Use higher threshold (lower FRR, higher FAR)
- Current EER threshold provides balanced security-usability trade-off
"""
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
    
    return report


def create_evaluation_plots(y_true: np.ndarray, y_scores: np.ndarray, save_dir: str = "evaluation_plots"):
    """Create all evaluation plots and save them."""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # Calculate metrics
    metrics = calculate_comprehensive_metrics(y_true, y_scores)
    
    # Create plots
    plot_roc_curve(metrics, save_path=save_dir / "roc_curve.png", show=False)
    plot_precision_recall_curve(metrics, save_path=save_dir / "pr_curve.png", show=False)
    plot_confusion_matrix(metrics, save_path=save_dir / "confusion_matrix.png", show=False)
    plot_far_frr_curve(y_true, y_scores, save_path=save_dir / "far_frr_curve.png", show=False)
    
    # Generate report
    report = generate_evaluation_report(metrics, save_path=save_dir / "evaluation_report.txt")
    
    # Save metrics as JSON
    import json
    
    def convert_numpy_types(obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    metrics_json = convert_numpy_types(metrics)
    
    with open(save_dir / "metrics.json", 'w') as f:
        json.dump(metrics_json, f, indent=2)
    
    print(f"Evaluation plots and report saved to: {save_dir}")
    print(report)
    
    return metrics


if __name__ == "__main__":
    # Test the metrics with dummy data
    np.random.seed(42)
    n_samples = 1000
    
    # Generate dummy data
    y_true = np.random.randint(0, 2, n_samples)
    y_scores = np.random.random(n_samples)
    
    # Make scores somewhat correlated with labels for realistic testing
    y_scores = y_scores * 0.7 + y_true * 0.3 + np.random.normal(0, 0.1, n_samples)
    y_scores = np.clip(y_scores, 0, 1)
    
    # Test metrics calculation
    metrics = calculate_comprehensive_metrics(y_true, y_scores)
    
    print("Test Metrics:")
    print(f"ROC AUC: {metrics['roc_auc']:.3f}")
    print(f"EER: {metrics['eer']:.3f}")
    print(f"FAR: {metrics['far']:.3f}")
    print(f"FRR: {metrics['frr']:.3f}")
    
    # Create evaluation plots
    create_evaluation_plots(y_true, y_scores, save_dir="test_evaluation_plots")
