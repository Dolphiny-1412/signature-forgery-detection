"""
Siamese CNN model for signature verification.
Writer-independent architecture using contrastive loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SiameseCNN(nn.Module):
    """
    Siamese Convolutional Neural Network for signature verification.
    Uses shared weights to learn feature representations for signature pairs.
    """
    
    def __init__(self, input_channels: int = 3, embedding_dim: int = 128):
        super(SiameseCNN, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # Feature extraction network (shared weights)
        self.feature_extractor = nn.Sequential(
            # First convolutional block
            nn.Conv2d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Second convolutional block
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Third convolutional block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Fourth convolutional block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Global average pooling
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Calculate the size after convolutions
        self.fc_input_size = 256 * 4 * 4
        
        # Fully connected layers for embedding
        self.embedding_net = nn.Sequential(
            nn.Linear(self.fc_input_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            
            nn.Linear(256, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )
        
        # Classification head for similarity
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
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
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for one input."""
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        embedding = self.embedding_net(features)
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


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for Siamese networks.
    """
    
    def __init__(self, margin: float = 2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    
    def forward(self, embedding1: torch.Tensor, embedding2: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Calculate contrastive loss.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            labels: 1 for genuine pairs, 0 for forgery pairs
            
        Returns:
            Contrastive loss value
        """
        euclidean_distance = F.pairwise_distance(embedding1, embedding2, p=2)
        
        # Loss for genuine pairs (should be close)
        genuine_loss = labels * torch.pow(euclidean_distance, 2)
        
        # Loss for forgery pairs (should be far apart)
        forgery_loss = (1 - labels) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        
        loss = torch.mean(genuine_loss + forgery_loss)
        return loss


class TripletLoss(nn.Module):
    """
    Triplet loss for signature verification.
    """
    
    def __init__(self, margin: float = 1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """
        Calculate triplet loss.
        
        Args:
            anchor: Anchor signature embedding
            positive: Positive (genuine) signature embedding
            negative: Negative (forgery) signature embedding
            
        Returns:
            Triplet loss value
        """
        positive_distance = F.pairwise_distance(anchor, positive, p=2)
        negative_distance = F.pairwise_distance(anchor, negative, p=2)
        
        loss = torch.mean(torch.clamp(positive_distance - negative_distance + self.margin, min=0.0))
        return loss


def create_model(input_channels: int = 3, embedding_dim: int = 128) -> SiameseCNN:
    """Create and return a Siamese CNN model."""
    return SiameseCNN(input_channels=input_channels, embedding_dim=embedding_dim)


if __name__ == "__main__":
    # Test the model
    model = create_model()
    
    # Create dummy input
    batch_size = 4
    x1 = torch.randn(batch_size, 1, 224, 224)
    x2 = torch.randn(batch_size, 1, 224, 224)
    
    # Forward pass
    emb1, emb2, similarity = model(x1, x2)
    
    print(f"Model created successfully!")
    print(f"Embedding 1 shape: {emb1.shape}")
    print(f"Embedding 2 shape: {emb2.shape}")
    print(f"Similarity shape: {similarity.shape}")
    print(f"Similarity values: {similarity}")
