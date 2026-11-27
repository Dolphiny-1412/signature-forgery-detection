"""
Unit tests for evaluation metrics.
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.metrics import (
    calculate_eer,
    calculate_far_frr,
    calculate_comprehensive_metrics,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_confusion_matrix,
    plot_far_frr_curve,
    generate_evaluation_report,
    create_evaluation_plots
)


class TestEERCalculation:
    """Test cases for EER calculation."""
    
    def test_perfect_classifier(self):
        """Test EER calculation for perfect classifier."""
        # Perfect classifier: all genuine scores = 1, all forgery scores = 0
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        
        eer, threshold = calculate_eer(y_true, y_scores)
        
        assert eer == 0.0, "Perfect classifier should have EER = 0"
        assert threshold > 0.0, "Threshold should be positive"
    
    def test_random_classifier(self):
        """Test EER calculation for random classifier."""
        # Random classifier: scores are random
        np.random.seed(42)
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.random.random(6)
        
        eer, threshold = calculate_eer(y_true, y_scores)
        
        assert 0.0 <= eer <= 1.0, "EER should be between 0 and 1"
        assert 0.0 <= threshold <= 1.0, "Threshold should be between 0 and 1"
    
    def test_worst_classifier(self):
        """Test EER calculation for worst classifier."""
        # Worst classifier: all genuine scores = 0, all forgery scores = 1
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        
        eer, threshold = calculate_eer(y_true, y_scores)
        
        assert eer == 1.0, "Worst classifier should have EER = 1"
    
    def test_large_dataset(self):
        """Test EER calculation with large dataset."""
        np.random.seed(42)
        n_samples = 1000
        
        # Create realistic data
        genuine_scores = np.random.normal(0.8, 0.1, n_samples // 2)
        forgery_scores = np.random.normal(0.3, 0.1, n_samples // 2)
        
        y_scores = np.concatenate([genuine_scores, forgery_scores])
        y_true = np.concatenate([np.ones(n_samples // 2), np.zeros(n_samples // 2)])
        
        eer, threshold = calculate_eer(y_true, y_scores)
        
        assert 0.0 <= eer <= 1.0
        assert 0.0 <= threshold <= 1.0


class TestFARFRRCalculation:
    """Test cases for FAR/FRR calculation."""
    
    def test_far_frr_perfect_classifier(self):
        """Test FAR/FRR for perfect classifier."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        threshold = 0.5
        
        far, frr = calculate_far_frr(y_true, y_scores, threshold)
        
        assert far == 0.0, "Perfect classifier should have FAR = 0"
        assert frr == 0.0, "Perfect classifier should have FRR = 0"
    
    def test_far_frr_worst_classifier(self):
        """Test FAR/FRR for worst classifier."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        threshold = 0.5
        
        far, frr = calculate_far_frr(y_true, y_scores, threshold)
        
        assert far == 1.0, "Worst classifier should have FAR = 1"
        assert frr == 1.0, "Worst classifier should have FRR = 1"
    
    def test_far_frr_extreme_thresholds(self):
        """Test FAR/FRR with extreme thresholds."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        
        # Very low threshold (accept everything)
        far_low, frr_low = calculate_far_frr(y_true, y_scores, 0.0)
        assert far_low == 1.0, "Low threshold should result in FAR = 1"
        assert frr_low == 0.0, "Low threshold should result in FRR = 0"
        
        # Very high threshold (reject everything)
        far_high, frr_high = calculate_far_frr(y_true, y_scores, 1.0)
        assert far_high == 0.0, "High threshold should result in FAR = 0"
        assert frr_high == 1.0, "High threshold should result in FRR = 1"
    
    def test_far_frr_balanced_threshold(self):
        """Test FAR/FRR with balanced threshold."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        threshold = 0.5
        
        far, frr = calculate_far_frr(y_true, y_scores, threshold)
        
        assert 0.0 <= far <= 1.0
        assert 0.0 <= frr <= 1.0


class TestComprehensiveMetrics:
    """Test cases for comprehensive metrics calculation."""
    
    def test_comprehensive_metrics_perfect_classifier(self):
        """Test comprehensive metrics for perfect classifier."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1_score'] == 1.0
        assert metrics['roc_auc'] == 1.0
        assert metrics['eer'] == 0.0
        assert metrics['far'] == 0.0
        assert metrics['frr'] == 0.0
    
    def test_comprehensive_metrics_worst_classifier(self):
        """Test comprehensive metrics for worst classifier."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        assert metrics['accuracy'] == 0.0
        assert metrics['precision'] == 0.0
        assert metrics['recall'] == 0.0
        assert metrics['f1_score'] == 0.0
        assert metrics['roc_auc'] == 0.0
        assert metrics['eer'] == 1.0
        assert metrics['far'] == 1.0
        assert metrics['frr'] == 1.0
    
    def test_comprehensive_metrics_custom_threshold(self):
        """Test comprehensive metrics with custom threshold."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        custom_threshold = 0.3
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores, custom_threshold)
        
        assert metrics['threshold'] == custom_threshold
        assert 0.0 <= metrics['accuracy'] <= 1.0
        assert 0.0 <= metrics['precision'] <= 1.0
        assert 0.0 <= metrics['recall'] <= 1.0
        assert 0.0 <= metrics['f1_score'] <= 1.0
    
    def test_comprehensive_metrics_required_fields(self):
        """Test that all required fields are present in metrics."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        required_fields = [
            'accuracy', 'precision', 'recall', 'f1_score',
            'roc_auc', 'pr_auc', 'eer', 'eer_threshold',
            'far', 'frr', 'threshold', 'confusion_matrix',
            'true_positives', 'true_negatives', 'false_positives', 'false_negatives',
            'fpr', 'tpr', 'roc_thresholds', 'pr_precision', 'pr_recall', 'pr_thresholds'
        ]
        
        for field in required_fields:
            assert field in metrics, f"Missing field: {field}"
    
    def test_comprehensive_metrics_confusion_matrix(self):
        """Test confusion matrix calculation."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        cm = metrics['confusion_matrix']
        
        assert cm.shape == (2, 2), "Confusion matrix should be 2x2"
        assert cm.sum() == len(y_true), "Confusion matrix sum should equal number of samples"
        assert cm[0, 0] == metrics['true_negatives']
        assert cm[0, 1] == metrics['false_positives']
        assert cm[1, 0] == metrics['false_negatives']
        assert cm[1, 1] == metrics['true_positives']


class TestPlottingFunctions:
    """Test cases for plotting functions."""
    
    def setup_method(self):
        """Setup test fixtures."""
        # Create test metrics
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        self.metrics = calculate_comprehensive_metrics(y_true, y_scores)
    
    def test_plot_roc_curve(self):
        """Test ROC curve plotting."""
        # This test mainly checks that the function doesn't crash
        # In a real test environment, you might want to check the plot output
        try:
            plot_roc_curve(self.metrics, show=False)
            assert True, "ROC curve plotting should not raise an exception"
        except Exception as e:
            pytest.fail(f"ROC curve plotting failed: {e}")
    
    def test_plot_precision_recall_curve(self):
        """Test precision-recall curve plotting."""
        try:
            plot_precision_recall_curve(self.metrics, show=False)
            assert True, "Precision-recall curve plotting should not raise an exception"
        except Exception as e:
            pytest.fail(f"Precision-recall curve plotting failed: {e}")
    
    def test_plot_confusion_matrix(self):
        """Test confusion matrix plotting."""
        try:
            plot_confusion_matrix(self.metrics, show=False)
            assert True, "Confusion matrix plotting should not raise an exception"
        except Exception as e:
            pytest.fail(f"Confusion matrix plotting failed: {e}")
    
    def test_plot_far_frr_curve(self):
        """Test FAR/FRR curve plotting."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        
        try:
            plot_far_frr_curve(y_true, y_scores, show=False)
            assert True, "FAR/FRR curve plotting should not raise an exception"
        except Exception as e:
            pytest.fail(f"FAR/FRR curve plotting failed: {e}")


class TestEvaluationReport:
    """Test cases for evaluation report generation."""
    
    def test_generate_evaluation_report(self):
        """Test evaluation report generation."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        report = generate_evaluation_report(metrics)
        
        assert isinstance(report, str)
        assert len(report) > 0
        assert "SIGNATURE VERIFICATION EVALUATION REPORT" in report
        assert "PERFORMANCE METRICS" in report
        assert "ROC ANALYSIS" in report
        assert "ERROR RATES" in report
        assert "INTERPRETATION" in report
    
    def test_generate_evaluation_report_with_save(self):
        """Test evaluation report generation with file save."""
        import tempfile
        import os
        
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            report_path = f.name
        
        try:
            report = generate_evaluation_report(metrics, save_path=report_path)
            
            assert os.path.exists(report_path)
            assert isinstance(report, str)
            
            # Verify file content
            with open(report_path, 'r') as f:
                file_content = f.read()
            
            assert file_content == report
            
        finally:
            if os.path.exists(report_path):
                os.unlink(report_path)


class TestCreateEvaluationPlots:
    """Test cases for create_evaluation_plots function."""
    
    def test_create_evaluation_plots(self):
        """Test creation of all evaluation plots."""
        import tempfile
        import os
        
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_scores = np.array([0.8, 0.9, 0.7, 0.2, 0.3, 0.1])
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                metrics = create_evaluation_plots(y_true, y_scores, save_dir=temp_dir)
                
                # Check that metrics were returned
                assert isinstance(metrics, dict)
                assert 'roc_auc' in metrics
                assert 'eer' in metrics
                
                # Check that files were created
                expected_files = [
                    'roc_curve.png',
                    'pr_curve.png',
                    'confusion_matrix.png',
                    'far_frr_curve.png',
                    'evaluation_report.txt',
                    'metrics.json'
                ]
                
                for filename in expected_files:
                    file_path = os.path.join(temp_dir, filename)
                    assert os.path.exists(file_path), f"Expected file {filename} not found"
                
            except Exception as e:
                pytest.fail(f"create_evaluation_plots failed: {e}")


class TestMetricsEdgeCases:
    """Test cases for edge cases in metrics calculation."""
    
    def test_all_positive_labels(self):
        """Test metrics calculation when all labels are positive."""
        y_true = np.array([1, 1, 1, 1, 1])
        y_scores = np.array([0.8, 0.9, 0.7, 0.6, 0.5])
        
        # This should not crash and should handle edge case gracefully
        try:
            metrics = calculate_comprehensive_metrics(y_true, y_scores)
            assert 0.0 <= metrics['accuracy'] <= 1.0
            # With all positive labels, some metrics might be undefined
            # That's acceptable behavior
        except Exception as e:
            # If it fails, that's acceptable for this edge case
            assert "not enough values" in str(e).lower() or "undefined" in str(e).lower()
    
    def test_all_negative_labels(self):
        """Test metrics calculation when all labels are negative."""
        y_true = np.array([0, 0, 0, 0, 0])
        y_scores = np.array([0.2, 0.1, 0.3, 0.4, 0.5])
        
        # This should not crash and should handle edge case gracefully
        try:
            metrics = calculate_comprehensive_metrics(y_true, y_scores)
            assert 0.0 <= metrics['accuracy'] <= 1.0
        except Exception as e:
            # If it fails, that's acceptable for this edge case
            # The important thing is that it doesn't crash the system
            assert "All-NaN" in str(e) or "undefined" in str(e).lower()
    
    def test_identical_scores(self):
        """Test metrics calculation when all scores are identical."""
        y_true = np.array([1, 1, 0, 0])
        y_scores = np.array([0.5, 0.5, 0.5, 0.5])
        
        metrics = calculate_comprehensive_metrics(y_true, y_scores)
        
        # All scores are identical, so the classifier is essentially random
        assert 0.0 <= metrics['roc_auc'] <= 1.0
        assert 0.0 <= metrics['eer'] <= 1.0
    
    def test_single_sample(self):
        """Test metrics calculation with single sample."""
        y_true = np.array([1])
        y_scores = np.array([0.8])
        
        # This should not crash, though some metrics might be undefined
        try:
            metrics = calculate_comprehensive_metrics(y_true, y_scores)
            assert isinstance(metrics, dict)
            # With single sample, some metrics might be NaN or undefined
            # That's acceptable behavior
        except Exception as e:
            # Some metrics might not be calculable with single sample
            # This is acceptable behavior - just ensure it doesn't crash unexpectedly
            error_msg = str(e).lower()
            assert ("not enough values" in error_msg or 
                   "undefined" in error_msg or 
                   "single" in error_msg or
                   "all-nan" in error_msg)


if __name__ == "__main__":
    pytest.main([__file__])
