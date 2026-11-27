"""
Model definitions for signature verification.
"""

from .siamese_cnn import SiameseCNN, ContrastiveLoss, TripletLoss, create_model
from .fast_cnn import FastCNN, create_fast_cnn
from .rnn_model import SignatureRNN, create_rnn_model
from .cnn_rnn_hybrid import (
    CNNRNNHybrid,
    RNNCNNHybrid,
    create_cnn_rnn_model,
    create_rnn_cnn_model
)
from .model_factory import ModelFactory, load_model_from_checkpoint

__all__ = [
    # Siamese CNN
    'SiameseCNN',
    'ContrastiveLoss',
    'TripletLoss', 
    'create_model',
    # Fast CNN
    'FastCNN',
    'create_fast_cnn',
    # RNN
    'SignatureRNN',
    'create_rnn_model',
    # CNN-RNN Hybrid
    'CNNRNNHybrid',
    'RNNCNNHybrid',
    'create_cnn_rnn_model',
    'create_rnn_cnn_model',
    # Model Factory
    'ModelFactory',
    'load_model_from_checkpoint',
]
