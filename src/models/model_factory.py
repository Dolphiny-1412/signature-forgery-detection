"""
Model factory for creating different signature verification models.
Supports multiple architectures: Siamese CNN, CNN-RNN Hybrid, RNN-CNN Hybrid.
"""

import torch
from typing import Union, Dict, Any
from .siamese_cnn import SiameseCNN, create_model as create_siamese_cnn
from .cnn_rnn_hybrid import (
    CNNRNNHybrid, 
    RNNCNNHybrid,
    create_cnn_rnn_model,
    create_rnn_cnn_model
)
from .rnn_model import SignatureRNN, create_rnn_model
from .fast_cnn import FastCNN, create_fast_cnn
from .ensemble_model import EnsembleModel, create_ensemble_model


class ModelFactory:
    """Factory class for creating signature verification models."""
    
    # Available model types
    MODEL_TYPES = {
        'siamese_cnn': 'Siamese Convolutional Neural Network',
        'fast_cnn': 'Fast/Lightweight CNN (optimized for speed)',
        'cnn_rnn': 'CNN-RNN Hybrid (CNN extracts features, RNN processes sequence)',
        'rnn_cnn': 'RNN-CNN Hybrid (RNN processes sequence, CNN processes spatial)',
        'rnn': 'RNN (Recurrent Neural Network - LSTM/GRU)',
        'ensemble': 'Ensemble (Combines multiple models for improved accuracy)',
    }
    
    @staticmethod
    def create_model(
        model_type: str = 'siamese_cnn',
        input_channels: int = 3,
        embedding_dim: int = 128,
        **kwargs
    ) -> Union[SiameseCNN, FastCNN, CNNRNNHybrid, RNNCNNHybrid, SignatureRNN]:
        """
        Create a signature verification model.
        
        Args:
            model_type: Type of model ('siamese_cnn', 'cnn_rnn', 'rnn_cnn')
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
            embedding_dim: Dimension of embedding vector
            **kwargs: Additional model-specific parameters
            
        Returns:
            Model instance
            
        Raises:
            ValueError: If model_type is not supported
        """
        model_type = model_type.lower()
        
        if model_type == 'siamese_cnn':
            return create_siamese_cnn(
                input_channels=input_channels,
                embedding_dim=embedding_dim
            )
        
        elif model_type == 'fast_cnn':
            return create_fast_cnn(
                input_channels=input_channels,
                embedding_dim=embedding_dim
            )
        
        elif model_type == 'rnn':
            hidden_size = kwargs.get('hidden_size', 256)
            num_layers = kwargs.get('num_layers', 2)
            rnn_type = kwargs.get('rnn_type', 'LSTM')
            bidirectional = kwargs.get('bidirectional', True)
            
            return create_rnn_model(
                input_size=input_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                embedding_dim=embedding_dim,
                rnn_type=rnn_type,
                bidirectional=bidirectional
            )
        
        elif model_type == 'cnn_rnn':
            rnn_hidden_dim = kwargs.get('rnn_hidden_dim', 256)
            rnn_layers = kwargs.get('rnn_layers', 2)
            rnn_type = kwargs.get('rnn_type', 'LSTM')
            
            return create_cnn_rnn_model(
                input_channels=input_channels,
                embedding_dim=embedding_dim,
                rnn_hidden_dim=rnn_hidden_dim,
                rnn_layers=rnn_layers,
                rnn_type=rnn_type
            )
        
        elif model_type == 'rnn_cnn':
            rnn_hidden_dim = kwargs.get('rnn_hidden_dim', 128)
            rnn_layers = kwargs.get('rnn_layers', 2)
            rnn_type = kwargs.get('rnn_type', 'LSTM')
            
            return create_rnn_cnn_model(
                input_channels=input_channels,
                embedding_dim=embedding_dim,
                rnn_hidden_dim=rnn_hidden_dim,
                rnn_layers=rnn_layers,
                rnn_type=rnn_type
            )
        
        else:
            raise ValueError(
                f"Unsupported model type: {model_type}. "
                f"Available types: {list(ModelFactory.MODEL_TYPES.keys())}"
            )
    
    @staticmethod
    def get_model_info(model_type: str) -> Dict[str, Any]:
        """
        Get information about a model type.
        
        Args:
            model_type: Type of model
            
        Returns:
            Dictionary with model information
        """
        model_type = model_type.lower()
        
        if model_type not in ModelFactory.MODEL_TYPES:
            raise ValueError(f"Unknown model type: {model_type}")
        
        info = {
            'name': ModelFactory.MODEL_TYPES[model_type],
            'type': model_type,
            'description': '',
            'parameters': {}
        }
        
        if model_type == 'siamese_cnn':
            info['description'] = (
                'Traditional Siamese CNN architecture using shared weights '
                'to learn feature representations for signature pairs.'
            )
            info['parameters'] = {
                'input_channels': 'Number of input channels (1 or 3)',
                'embedding_dim': 'Dimension of embedding vector'
            }
        
        elif model_type == 'cnn_rnn':
            info['description'] = (
                'Hybrid architecture: CNN extracts spatial features from signature images, '
                'then RNN (LSTM/GRU) processes these features as a sequence to capture '
                'temporal and sequential patterns.'
            )
            info['parameters'] = {
                'input_channels': 'Number of input channels (1 or 3)',
                'embedding_dim': 'Dimension of embedding vector',
                'rnn_hidden_dim': 'Hidden dimension of RNN (default: 256)',
                'rnn_layers': 'Number of RNN layers (default: 2)',
                'rnn_type': "Type of RNN ('LSTM' or 'GRU', default: 'LSTM')"
            }
        
        elif model_type == 'rnn_cnn':
            info['description'] = (
                'Hybrid architecture: RNN first processes image rows/columns as sequences, '
                'then CNN processes the RNN output as spatial features. '
                'Useful when sequential information is important.'
            )
            info['parameters'] = {
                'input_channels': 'Number of input channels (1 or 3)',
                'embedding_dim': 'Dimension of embedding vector',
                'rnn_hidden_dim': 'Hidden dimension of RNN (default: 128)',
                'rnn_layers': 'Number of RNN layers (default: 2)',
                'rnn_type': "Type of RNN ('LSTM' or 'GRU', default: 'LSTM')"
            }
        
        elif model_type == 'rnn':
            info['description'] = (
                'Pure RNN architecture using LSTM or GRU to process signature images '
                'as sequences. Processes image rows/columns as timesteps to capture '
                'sequential patterns in signatures.'
            )
            info['parameters'] = {
                'input_channels': 'Number of input channels (1 or 3)',
                'embedding_dim': 'Dimension of embedding vector',
                'hidden_size': 'Hidden dimension of RNN (default: 256)',
                'num_layers': 'Number of RNN layers (default: 2)',
                'rnn_type': "Type of RNN ('LSTM' or 'GRU', default: 'LSTM')",
                'bidirectional': 'Use bidirectional RNN (default: True)'
            }
        
        elif model_type == 'fast_cnn':
            info['description'] = (
                'Fast and lightweight CNN optimized for speed. Uses depthwise separable '
                'convolutions and efficient architecture to reduce parameters while '
                'maintaining good performance. Ideal for real-time applications.'
            )
            info['parameters'] = {
                'input_channels': 'Number of input channels (1 or 3)',
                'embedding_dim': 'Dimension of embedding vector'
            }
        
        return info
    
    @staticmethod
    def list_available_models() -> Dict[str, str]:
        """List all available model types."""
        return ModelFactory.MODEL_TYPES.copy()


def load_model_from_checkpoint(
    checkpoint_path: str,
    model_type: str = 'siamese_cnn',
    device: str = 'cpu',
    **model_kwargs
) -> Union[SiameseCNN, FastCNN, CNNRNNHybrid, RNNCNNHybrid, SignatureRNN]:
    """
    Load a model from checkpoint file.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_type: Type of model to load
        device: Device to load model on ('cpu' or 'cuda')
        **model_kwargs: Additional model parameters
        
    Returns:
        Loaded model instance
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract model configuration if available
    if isinstance(checkpoint, dict):
        if 'config' in checkpoint:
            config = checkpoint['config']
            model_kwargs.update(config)
        
        if 'model_type' in checkpoint:
            model_type = checkpoint['model_type']
    
    # Create model
    model = ModelFactory.create_model(model_type=model_type, **model_kwargs)
    
    # Load state dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model

