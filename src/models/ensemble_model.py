"""
Ensemble model that combines predictions from multiple signature verification models.
Uses weighted averaging or voting to improve accuracy and robustness.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
import numpy as np
from pathlib import Path


class EnsembleModel(nn.Module):
    """
    Ensemble model that combines multiple signature verification models.
    Supports weighted averaging and majority voting strategies.
    """
    
    def __init__(
        self,
        model_types: List[str],
        checkpoint_paths: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        strategy: str = 'weighted_average',
        device: str = 'cuda'
    ):
        """
        Initialize ensemble model.
        
        Args:
            model_types: List of model types to ensemble (e.g., ['siamese_cnn', 'fast_cnn', 'rnn'])
            checkpoint_paths: Optional list of checkpoint paths (one per model type)
            weights: Optional weights for each model (default: equal weights)
            strategy: Ensemble strategy ('weighted_average', 'majority_vote', 'max', 'min')
            device: Device to run models on
        """
        super(EnsembleModel, self).__init__()
        
        self.model_types = model_types
        self.strategy = strategy
        self.device = device
        
        # Initialize weights (equal by default)
        if weights is None:
            self.weights = [1.0 / len(model_types)] * len(model_types)
        else:
            assert len(weights) == len(model_types), "Weights must match model_types length"
            # Normalize weights
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]
        
        # Load models (lazy import to avoid circular dependency)
        from src.models.model_factory import load_model_from_checkpoint
        
        self.models = []
        for i, model_type in enumerate(model_types):
            if checkpoint_paths and i < len(checkpoint_paths):
                checkpoint_path = checkpoint_paths[i]
            else:
                # Try default checkpoint path
                checkpoint_path = f"checkpoints/{model_type}/best_checkpoint.pth"
            
            try:
                model = load_model_from_checkpoint(checkpoint_path, model_type, device)
                model.eval()
                self.models.append(model)
                print(f"✅ Loaded {model_type} from {checkpoint_path}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {model_type} from {checkpoint_path}: {e}")
                print(f"   Skipping {model_type} in ensemble")
        
        if len(self.models) == 0:
            raise ValueError("No models could be loaded for ensemble!")
        
        print(f"🎯 Ensemble initialized with {len(self.models)} models using '{strategy}' strategy")
        print(f"   Models: {[mt for mt, m in zip(model_types, self.models) if m is not None]}")
        print(f"   Weights: {[f'{w:.3f}' for w in self.weights[:len(self.models)]]}")
    
    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through ensemble.
        
        Args:
            x1: First signature image batch
            x2: Second signature image batch
            
        Returns:
            Tuple of (embedding1, embedding2, similarity_score)
        """
        # Get predictions from all models
        similarities = []
        embeddings1 = []
        embeddings2 = []
        
        for model in self.models:
            with torch.no_grad():
                emb1, emb2, sim = model(x1, x2)
                similarities.append(sim)
                embeddings1.append(emb1)
                embeddings2.append(emb2)
        
        # Combine predictions based on strategy
        if self.strategy == 'weighted_average':
            # Weighted average of similarity scores
            combined_similarity = torch.zeros_like(similarities[0])
            for sim, weight in zip(similarities, self.weights[:len(similarities)]):
                combined_similarity += weight * sim
        
        elif self.strategy == 'majority_vote':
            # Convert similarities to binary predictions, then vote
            threshold = 0.5
            votes = torch.stack([(sim >= threshold).float() for sim in similarities])
            combined_similarity = votes.mean(dim=0)  # Proportion of models voting "genuine"
        
        elif self.strategy == 'max':
            # Take maximum similarity (most optimistic)
            combined_similarity = torch.stack(similarities).max(dim=0)[0]
        
        elif self.strategy == 'min':
            # Take minimum similarity (most conservative)
            combined_similarity = torch.stack(similarities).min(dim=0)[0]
        
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # Average embeddings (could also use weighted average)
        combined_emb1 = torch.stack(embeddings1).mean(dim=0)
        combined_emb2 = torch.stack(embeddings2).mean(dim=0)
        
        return combined_emb1, combined_emb2, combined_similarity
    
    def predict_similarity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Predict similarity between two signature images."""
        with torch.no_grad():
            _, _, similarity = self.forward(x1, x2)
            return similarity
    
    def get_model_info(self) -> Dict:
        """Get information about the ensemble."""
        return {
            'type': 'ensemble',
            'strategy': self.strategy,
            'num_models': len(self.models),
            'model_types': [mt for mt, m in zip(self.model_types, self.models) if m is not None],
            'weights': self.weights[:len(self.models)],
            'device': self.device
        }


def create_ensemble_model(
    model_types: List[str],
    checkpoint_paths: Optional[List[str]] = None,
    weights: Optional[List[float]] = None,
    strategy: str = 'weighted_average',
    device: str = 'cuda'
) -> EnsembleModel:
    """
    Create an ensemble model.
    
    Args:
        model_types: List of model types to ensemble
        checkpoint_paths: Optional checkpoint paths
        weights: Optional weights for each model
        strategy: Ensemble strategy
        device: Device to use
        
    Returns:
        EnsembleModel instance
    """
    return EnsembleModel(
        model_types=model_types,
        checkpoint_paths=checkpoint_paths,
        weights=weights,
        strategy=strategy,
        device=device
    )


if __name__ == "__main__":
    # Test ensemble model
    print("Testing Ensemble Model...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Try to create ensemble with available models
    available_models = ['siamese_cnn', 'fast_cnn']  # Start with models likely to exist
    
    try:
        ensemble = create_ensemble_model(
            model_types=available_models,
            strategy='weighted_average',
            device=device
        )
        
        batch_size = 2
        x1 = torch.randn(batch_size, 3, 224, 224)
        x2 = torch.randn(batch_size, 3, 224, 224)
        
        emb1, emb2, similarity = ensemble(x1, x2)
        
        print(f"✅ Ensemble Model created successfully!")
        print(f"   Embedding 1 shape: {emb1.shape}")
        print(f"   Embedding 2 shape: {emb2.shape}")
        print(f"   Similarity shape: {similarity.shape}")
        print(f"   Similarity values: {similarity}")
        print(f"   Model info: {ensemble.get_model_info()}")
        
    except Exception as e:
        print(f"❌ Error creating ensemble: {e}")
        print("   Make sure at least one model checkpoint exists!")

