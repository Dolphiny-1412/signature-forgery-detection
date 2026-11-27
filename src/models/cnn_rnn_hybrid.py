"""
CNN-RNN Hybrid model for signature verification.
Combines CNN for spatial feature extraction with RNN for sequential pattern learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CNNRNNHybrid(nn.Module):
    """
    CNN-RNN Hybrid Network for signature verification.
    Uses CNN to extract spatial features, then RNN to model sequential patterns.
    """
    
    def __init__(self, input_channels: int = 3, embedding_dim: int = 128, 
                 rnn_hidden_dim: int = 256, rnn_layers: int = 2, rnn_type: str = 'LSTM'):
        """
        Initialize CNN-RNN Hybrid model.
        
        Args:
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
            embedding_dim: Dimension of final embedding
            rnn_hidden_dim: Hidden dimension of RNN
            rnn_layers: Number of RNN layers
            rnn_type: Type of RNN ('LSTM' or 'GRU')
        """
        super(CNNRNNHybrid, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_layers = rnn_layers
        self.rnn_type = rnn_type
        
        # CNN Feature Extractor (spatial feature extraction)
        self.cnn_feature_extractor = nn.Sequential(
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
        )
        
        # After CNN: (batch, 256, 14, 14) for 224x224 input
        # We'll reshape to sequence: (batch, 196, 256) - treating each spatial location as timestep
        self.cnn_output_height = 14
        self.cnn_output_width = 14
        self.cnn_output_channels = 256
        
        # RNN for sequential pattern learning
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=self.cnn_output_channels,
                hidden_size=rnn_hidden_dim,
                num_layers=rnn_layers,
                batch_first=True,
                dropout=0.3 if rnn_layers > 1 else 0,
                bidirectional=True
            )
            rnn_output_dim = rnn_hidden_dim * 2  # Bidirectional
        else:  # GRU
            self.rnn = nn.GRU(
                input_size=self.cnn_output_channels,
                hidden_size=rnn_hidden_dim,
                num_layers=rnn_layers,
                batch_first=True,
                dropout=0.3 if rnn_layers > 1 else 0,
                bidirectional=True
            )
            rnn_output_dim = rnn_hidden_dim * 2  # Bidirectional
        
        # Fully connected layers for embedding
        self.embedding_net = nn.Sequential(
            nn.Linear(rnn_output_dim, 512),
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
            elif isinstance(m, (nn.LSTM, nn.GRU)):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.constant_(param.data, 0)
    
    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for one input signature.
        
        Args:
            x: Input image tensor (batch, channels, height, width)
            
        Returns:
            Normalized embedding tensor
        """
        batch_size = x.size(0)
        
        # CNN: Extract spatial features
        cnn_features = self.cnn_feature_extractor(x)
        # Shape: (batch, 256, 14, 14)
        
        # Reshape for RNN: Convert spatial features to sequence
        # Treat each spatial location as a timestep
        cnn_features = cnn_features.permute(0, 2, 3, 1)  # (batch, 14, 14, 256)
        cnn_features = cnn_features.contiguous().view(
            batch_size, 
            self.cnn_output_height * self.cnn_output_width, 
            self.cnn_output_channels
        )  # (batch, 196, 256)
        
        # RNN: Process sequence of spatial features
        rnn_out, (hidden, cell) = self.rnn(cnn_features) if self.rnn_type == 'LSTM' else (self.rnn(cnn_features)[0], None)
        # rnn_out shape: (batch, 196, rnn_hidden_dim * 2)
        
        # Use the last timestep output (or mean pooling)
        # Option 1: Last timestep
        rnn_final = rnn_out[:, -1, :]  # (batch, rnn_hidden_dim * 2)
        
        # Option 2: Mean pooling (alternative)
        # rnn_final = torch.mean(rnn_out, dim=1)  # (batch, rnn_hidden_dim * 2)
        
        # Fully connected layers for embedding
        embedding = self.embedding_net(rnn_final)
        
        # Normalize embedding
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


class RNNCNNHybrid(nn.Module):
    """
    RNN-CNN Hybrid Network (alternative architecture).
    Uses RNN first to process sequential data, then CNN for spatial processing.
    Note: This requires sequential input data (e.g., pen stroke coordinates).
    For image inputs, we'll convert image rows/columns to sequences.
    """
    
    def __init__(self, input_channels: int = 3, embedding_dim: int = 128,
                 rnn_hidden_dim: int = 128, rnn_layers: int = 2, rnn_type: str = 'LSTM'):
        """
        Initialize RNN-CNN Hybrid model.
        
        Args:
            input_channels: Number of input channels
            embedding_dim: Dimension of final embedding
            rnn_hidden_dim: Hidden dimension of RNN
            rnn_layers: Number of RNN layers
            rnn_type: Type of RNN ('LSTM' or 'GRU')
        """
        super(RNNCNNHybrid, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_layers = rnn_layers
        self.rnn_type = rnn_type
        
        # RNN: Process image rows as sequences
        # Input: (batch, height, width) - each row is a sequence
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=input_channels,  # Process each pixel column
                hidden_size=rnn_hidden_dim,
                num_layers=rnn_layers,
                batch_first=True,
                dropout=0.3 if rnn_layers > 1 else 0,
                bidirectional=True
            )
            rnn_output_dim = rnn_hidden_dim * 2
        else:  # GRU
            self.rnn = nn.GRU(
                input_size=input_channels,
                hidden_size=rnn_hidden_dim,
                num_layers=rnn_layers,
                batch_first=True,
                dropout=0.3 if rnn_layers > 1 else 0,
                bidirectional=True
            )
            rnn_output_dim = rnn_hidden_dim * 2
        
        # Reshape RNN output to image-like format for CNN
        # After RNN: (batch, height, rnn_output_dim)
        # Reshape to: (batch, rnn_output_dim, height, 1) then expand width
        
        # CNN: Process RNN output as spatial features
        self.cnn = nn.Sequential(
            nn.Conv2d(rnn_output_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Fully connected layers
        self.embedding_net = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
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
            x: Input image (batch, channels, height, width)
        """
        batch_size, channels, height, width = x.size()
        
        # Reshape for RNN: Process each row as a sequence
        # (batch, channels, height, width) -> (batch, height, width, channels)
        x = x.permute(0, 2, 1, 3)  # (batch, height, channels, width)
        x = x.contiguous().view(batch_size, height, channels * width)
        
        # RNN: Process rows
        rnn_out, _ = self.rnn(x)  # (batch, height, rnn_output_dim)
        
        # Reshape for CNN: (batch, height, rnn_output_dim) -> (batch, rnn_output_dim, height, 1)
        rnn_out = rnn_out.unsqueeze(-1)  # (batch, height, rnn_output_dim, 1)
        rnn_out = rnn_out.permute(0, 2, 1, 3)  # (batch, rnn_output_dim, height, 1)
        
        # Expand width dimension
        rnn_out = rnn_out.expand(-1, -1, -1, width)  # (batch, rnn_output_dim, height, width)
        
        # CNN: Process spatial features
        cnn_out = self.cnn(rnn_out)  # (batch, 256, 1, 1)
        cnn_out = cnn_out.view(batch_size, -1)  # (batch, 256)
        
        # Embedding
        embedding = self.embedding_net(cnn_out)
        
        return F.normalize(embedding, p=2, dim=1)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for Siamese network."""
        embedding1 = self.forward_one(x1)
        embedding2 = self.forward_one(x2)
        
        distance = F.pairwise_distance(embedding1, embedding2, p=2)
        similarity = torch.exp(-distance)
        
        return embedding1, embedding2, similarity


def create_cnn_rnn_model(input_channels: int = 3, embedding_dim: int = 128,
                         rnn_hidden_dim: int = 256, rnn_layers: int = 2,
                         rnn_type: str = 'LSTM') -> CNNRNNHybrid:
    """Create and return a CNN-RNN Hybrid model."""
    return CNNRNNHybrid(
        input_channels=input_channels,
        embedding_dim=embedding_dim,
        rnn_hidden_dim=rnn_hidden_dim,
        rnn_layers=rnn_layers,
        rnn_type=rnn_type
    )


def create_rnn_cnn_model(input_channels: int = 3, embedding_dim: int = 128,
                         rnn_hidden_dim: int = 128, rnn_layers: int = 2,
                         rnn_type: str = 'LSTM') -> RNNCNNHybrid:
    """Create and return an RNN-CNN Hybrid model."""
    return RNNCNNHybrid(
        input_channels=input_channels,
        embedding_dim=embedding_dim,
        rnn_hidden_dim=rnn_hidden_dim,
        rnn_layers=rnn_layers,
        rnn_type=rnn_type
    )


if __name__ == "__main__":
    # Test CNN-RNN model
    print("Testing CNN-RNN Hybrid Model...")
    model = create_cnn_rnn_model(input_channels=3, embedding_dim=128)
    
    batch_size = 4
    x1 = torch.randn(batch_size, 3, 224, 224)
    x2 = torch.randn(batch_size, 3, 224, 224)
    
    emb1, emb2, similarity = model(x1, x2)
    
    print(f"CNN-RNN Model created successfully!")
    print(f"Embedding 1 shape: {emb1.shape}")
    print(f"Embedding 2 shape: {emb2.shape}")
    print(f"Similarity shape: {similarity.shape}")
    print(f"Similarity values: {similarity}")
    
    # Test RNN-CNN model
    print("\nTesting RNN-CNN Hybrid Model...")
    model2 = create_rnn_cnn_model(input_channels=3, embedding_dim=128)
    
    emb1_2, emb2_2, similarity_2 = model2(x1, x2)
    
    print(f"RNN-CNN Model created successfully!")
    print(f"Embedding 1 shape: {emb1_2.shape}")
    print(f"Embedding 2 shape: {emb2_2.shape}")
    print(f"Similarity shape: {similarity_2.shape}")
    print(f"Similarity values: {similarity_2}")

