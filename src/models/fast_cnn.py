"""
Fast/Lightweight CNN model for signature verification.
Optimized for speed with fewer parameters while maintaining good performance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class FastCNN(nn.Module):
    """
    Fast and lightweight CNN for signature verification.
    Uses depthwise separable convolutions and efficient architecture.
    """
    
    def __init__(self, input_channels: int = 3, embedding_dim: int = 128):
        """
        Initialize Fast CNN model.
        
        Args:
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
            embedding_dim: Dimension of embedding vector
        """
        super(FastCNN, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # Lightweight feature extractor with depthwise separable convolutions
        self.feature_extractor = nn.Sequential(
            # First block - standard conv (smaller)
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Second block - depthwise separable
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),  # Depthwise
            nn.Conv2d(32, 64, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Third block - depthwise separable
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64),  # Depthwise
            nn.Conv2d(64, 128, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),
            
            # Fourth block - depthwise separable
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128),  # Depthwise
            nn.Conv2d(128, 256, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),
            
            # Global average pooling (more efficient than flattening)
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Compact embedding network
        self.embedding_net = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            
            nn.Linear(256, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for one input.
        
        Args:
            x: Input image tensor (batch, channels, height, width)
            
        Returns:
            Normalized embedding tensor
        """
        # Feature extraction
        features = self.feature_extractor(x)
        # Shape: (batch, 256, 1, 1)
        
        # Flatten
        features = features.view(features.size(0), -1)
        # Shape: (batch, 256)
        
        # Embedding
        embedding = self.embedding_net(features)
        
        # Normalize
        return F.normalize(embedding, p=2, dim=1)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for Siamese network.
        
        Args:
            x1: First signature image batch
            x2: Second signature image batch
            
        Returns:
            Tuple of (embedding1, embedding2, similarity_score)
        """
        embedding1 = self.forward_one(x1)
        embedding2 = self.forward_one(x2)
        
        # Calculate Euclidean distance
        distance = F.pairwise_distance(embedding1, embedding2, p=2)
        
        # Convert distance to similarity score
        similarity = torch.exp(-distance)
        
        return embedding1, embedding2, similarity
    
    def predict_similarity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Predict similarity between two signature images."""
        with torch.no_grad():
            _, _, similarity = self.forward(x1, x2)
            return similarity


def create_fast_cnn(input_channels: int = 3, embedding_dim: int = 128) -> FastCNN:
    """Create and return a Fast CNN model."""
    return FastCNN(input_channels=input_channels, embedding_dim=embedding_dim)


if __name__ == "__main__":
    # Test the model
    print("Testing Fast CNN Model...")
    model = create_fast_cnn(input_channels=3, embedding_dim=128)
    
    batch_size = 4
    x1 = torch.randn(batch_size, 3, 224, 224)
    x2 = torch.randn(batch_size, 3, 224, 224)
    
    emb1, emb2, similarity = model(x1, x2)
    
    print(f"Fast CNN Model created successfully!")
    print(f"Embedding 1 shape: {emb1.shape}")
    print(f"Embedding 2 shape: {emb2.shape}")
    print(f"Similarity shape: {similarity.shape}")
    print(f"Similarity values: {similarity}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Compare with regular CNN
    from src.models.siamese_cnn import create_model as create_siamese_cnn
    regular_cnn = create_siamese_cnn(input_channels=3, embedding_dim=128)
    regular_params = sum(p.numel() for p in regular_cnn.parameters())
    fast_params = sum(p.numel() for p in model.parameters())
    
    print(f"\nParameter Comparison:")
    print(f"  Regular Siamese CNN: {regular_params:,} parameters")
    print(f"  Fast CNN:            {fast_params:,} parameters")
    print(f"  Reduction:           {((regular_params - fast_params) / regular_params * 100):.1f}%")

