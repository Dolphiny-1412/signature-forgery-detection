"""
Utility functions for signature verification.
"""

from .metrics import (
    calculate_eer,
    calculate_far_frr,
    calculate_comprehensive_metrics,
    create_evaluation_plots,
    generate_evaluation_report
)

__all__ = [
    'calculate_eer',
    'calculate_far_frr',
    'calculate_comprehensive_metrics',
    'create_evaluation_plots',
    'generate_evaluation_report'
]
