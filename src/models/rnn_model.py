"""
RNN (Recurrent Neural Network) model for signature verification.
Processes signature images as sequences using LSTM or GRU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SignatureRNN(nn.Module):
    """
    RNN model for signature verification.
    Processes image rows/columns as sequences.
    """
    
    def __init__(
        self,
        input_size: int = 3,  # RGB channels
        hidden_size: int = 256,
        num_layers: int = 2,
        embedding_dim: int = 128,
        rnn_type: str = 'LSTM',
        bidirectional: bool = True
    ):
        """
        Initialize RNN model.
        
        Args:
            input_size: Input feature size (channels)
            hidden_size: Hidden dimension of RNN
            num_layers: Number of RNN layers
            embedding_dim: Dimension of final embedding
            rnn_type: Type of RNN ('LSTM' or 'GRU')
            bidirectional: Whether to use bidirectional RNN
        """
        super(SignatureRNN, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        
        # RNN layer
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=0.3 if num_layers > 1 else 0
            )
        else:  # GRU
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=0.3 if num_layers > 1 else 0
            )
        
        # Calculate RNN output dimension
        rnn_output_dim = hidden_size * 2 if bidirectional else hidden_size
        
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
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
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
        batch_size, channels, height, width = x.size()
        
        # Reshape image to sequence
        # Option 1: Process rows (each row is a timestep)
        # (batch, channels, height, width) -> (batch, height, width*channels)
        x = x.permute(0, 2, 1, 3)  # (batch, height, channels, width)
        x = x.contiguous().view(batch_size, height, width * channels)
        
        # RNN forward pass
        if self.rnn_type == 'LSTM':
            rnn_out, (hidden, cell) = self.rnn(x)
        else:  # GRU
            rnn_out = self.rnn(x)[0]
            hidden, cell = None, None
        # rnn_out shape: (batch, height, rnn_output_dim)
        
        # Use the last timestep output
        rnn_final = rnn_out[:, -1, :]  # (batch, rnn_output_dim)
        
        # Generate embedding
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


def create_rnn_model(
    input_size: int = 3,
    hidden_size: int = 256,
    num_layers: int = 2,
    embedding_dim: int = 128,
    rnn_type: str = 'LSTM',
    bidirectional: bool = True
) -> SignatureRNN:
    """Create and return an RNN model."""
    return SignatureRNN(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        embedding_dim=embedding_dim,
        rnn_type=rnn_type,
        bidirectional=bidirectional
    )


if __name__ == "__main__":
    # Test the model
    print("Testing RNN Model...")
    model = create_rnn_model(input_size=3, embedding_dim=128)
    
    batch_size = 4
    x1 = torch.randn(batch_size, 3, 224, 224)
    x2 = torch.randn(batch_size, 3, 224, 224)
    
    emb1, emb2, similarity = model(x1, x2)
    
    print(f"RNN Model created successfully!")
    print(f"Embedding 1 shape: {emb1.shape}")
    print(f"Embedding 2 shape: {emb2.shape}")
    print(f"Similarity shape: {similarity.shape}")
    print(f"Similarity values: {similarity}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

