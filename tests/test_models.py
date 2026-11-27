"""
Unit tests for Siamese CNN model.
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.siamese_cnn import SiameseCNN, ContrastiveLoss, TripletLoss


class TestSiameseCNN:
    """Test cases for SiameseCNN model."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.model = SiameseCNN(input_channels=3, embedding_dim=128)
        self.batch_size = 4
        self.input_size = (3, 224, 224)
    
    def test_model_initialization(self):
        """Test model initialization."""
        assert self.model is not None
        assert self.model.embedding_dim == 128
        assert len(list(self.model.parameters())) > 0
    
    def test_forward_one(self):
        """Test forward pass for single input."""
        x = torch.randn(self.batch_size, *self.input_size)
        embedding = self.model.forward_one(x)
        
        assert embedding.shape == (self.batch_size, 128)
        assert torch.allclose(torch.norm(embedding, dim=1), torch.ones(self.batch_size), atol=1e-6)
    
    def test_forward_pair(self):
        """Test forward pass for signature pair."""
        x1 = torch.randn(self.batch_size, *self.input_size)
        x2 = torch.randn(self.batch_size, *self.input_size)
        
        emb1, emb2, similarity = self.model(x1, x2)
        
        assert emb1.shape == (self.batch_size, 128)
        assert emb2.shape == (self.batch_size, 128)
        assert similarity.shape == (self.batch_size,)
        assert torch.all(similarity >= 0) and torch.all(similarity <= 1)
    
    def test_predict_similarity(self):
        """Test similarity prediction."""
        x1 = torch.randn(self.batch_size, *self.input_size)
        x2 = torch.randn(self.batch_size, *self.input_size)
        
        similarity = self.model.predict_similarity(x1, x2)
        
        assert similarity.shape == (self.batch_size,)
        assert torch.all(similarity >= 0) and torch.all(similarity <= 1)
    
    def test_model_parameters(self):
        """Test model parameter count."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params == total_params  # All parameters should be trainable
    
    def test_different_input_channels(self):
        """Test model with different input channels."""
        model_grayscale = SiameseCNN(input_channels=1, embedding_dim=64)
        x = torch.randn(2, 1, 224, 224)
        
        embedding = model_grayscale.forward_one(x)
        assert embedding.shape == (2, 64)
    
    def test_different_embedding_dims(self):
        """Test model with different embedding dimensions."""
        model_large = SiameseCNN(input_channels=3, embedding_dim=256)
        x = torch.randn(2, 3, 224, 224)
        
        embedding = model_large.forward_one(x)
        assert embedding.shape == (2, 256)


class TestContrastiveLoss:
    """Test cases for ContrastiveLoss."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.loss_fn = ContrastiveLoss(margin=2.0)
        self.batch_size = 4
        self.embedding_dim = 128
    
    def test_contrastive_loss_genuine(self):
        """Test contrastive loss for genuine pairs."""
        # Create identical embeddings (should have low loss)
        emb1 = torch.randn(self.batch_size, self.embedding_dim)
        emb2 = emb1.clone()  # Identical embeddings
        labels = torch.ones(self.batch_size)  # Genuine pairs
        
        loss = self.loss_fn(emb1, emb2, labels)
        
        assert loss.item() >= 0
        assert loss.item() < 1.0  # Should be small for identical embeddings
    
    def test_contrastive_loss_forgery(self):
        """Test contrastive loss for forgery pairs."""
        # Create very different embeddings
        emb1 = torch.randn(self.batch_size, self.embedding_dim)
        emb2 = torch.randn(self.batch_size, self.embedding_dim) + 10  # Very different
        labels = torch.zeros(self.batch_size)  # Forgery pairs
        
        loss = self.loss_fn(emb1, emb2, labels)
        
        assert loss.item() >= 0
    
    def test_contrastive_loss_mixed(self):
        """Test contrastive loss for mixed pairs."""
        emb1 = torch.randn(self.batch_size, self.embedding_dim)
        emb2 = torch.randn(self.batch_size, self.embedding_dim)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])  # Mixed genuine/forgery
        
        loss = self.loss_fn(emb1, emb2, labels)
        
        assert loss.item() >= 0
    
    def test_different_margins(self):
        """Test contrastive loss with different margins."""
        emb1 = torch.randn(2, self.embedding_dim)
        emb2 = torch.randn(2, self.embedding_dim)
        labels = torch.zeros(2)
        
        loss_small = ContrastiveLoss(margin=1.0)(emb1, emb2, labels)
        loss_large = ContrastiveLoss(margin=5.0)(emb1, emb2, labels)
        
        assert loss_small.item() >= 0
        assert loss_large.item() >= 0


class TestTripletLoss:
    """Test cases for TripletLoss."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.loss_fn = TripletLoss(margin=1.0)
        self.batch_size = 4
        self.embedding_dim = 128
    
    def test_triplet_loss(self):
        """Test triplet loss calculation."""
        anchor = torch.randn(self.batch_size, self.embedding_dim)
        positive = anchor + 0.1  # Similar to anchor
        negative = anchor + 2.0  # Different from anchor
        
        loss = self.loss_fn(anchor, positive, negative)
        
        assert loss.item() >= 0
    
    def test_triplet_loss_identical_positive(self):
        """Test triplet loss with identical positive."""
        anchor = torch.randn(2, self.embedding_dim)
        positive = anchor.clone()  # Identical to anchor
        negative = anchor + 2.0  # Different from anchor
        
        loss = self.loss_fn(anchor, positive, negative)
        
        assert loss.item() >= 0
        assert loss.item() < 1.0  # Should be small
    
    def test_different_margins(self):
        """Test triplet loss with different margins."""
        anchor = torch.randn(2, self.embedding_dim)
        positive = anchor + 0.5
        negative = anchor + 1.5
        
        loss_small = TripletLoss(margin=0.5)(anchor, positive, negative)
        loss_large = TripletLoss(margin=2.0)(anchor, positive, negative)
        
        assert loss_small.item() >= 0
        assert loss_large.item() >= 0


class TestModelIntegration:
    """Integration tests for the complete model."""
    
    def test_training_step(self):
        """Test a complete training step."""
        model = SiameseCNN(input_channels=3, embedding_dim=128)
        criterion = ContrastiveLoss(margin=2.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Create dummy data
        x1 = torch.randn(4, 3, 224, 224)
        x2 = torch.randn(4, 3, 224, 224)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        
        # Forward pass
        emb1, emb2, similarity = model(x1, x2)
        
        # Calculate loss
        loss = criterion(emb1, emb2, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        assert loss.item() >= 0
        assert not torch.isnan(loss)
    
    def test_model_save_load(self):
        """Test model saving and loading."""
        model = SiameseCNN(input_channels=3, embedding_dim=128)
        
        # Save model state
        state_dict = model.state_dict()
        
        # Verify state dict contains expected keys
        assert len(state_dict) > 0
        expected_keys = ['feature_extractor.0.weight', 'embedding_net.0.weight', 'classifier.0.weight']
        for key in expected_keys:
            assert key in state_dict
        
        # Create new model and load state
        new_model = SiameseCNN(input_channels=3, embedding_dim=128)
        new_model.load_state_dict(state_dict)
        
        # Test that both models can process input without errors
        x1 = torch.randn(2, 3, 224, 224)
        x2 = torch.randn(2, 3, 224, 224)
        
        with torch.no_grad():
            # Test original model
            emb1_orig, emb2_orig, sim_orig = model(x1, x2)
            assert emb1_orig.shape == (2, 128)
            assert emb2_orig.shape == (2, 128)
            assert sim_orig.shape == (2,)
            
            # Test loaded model
            emb1_new, emb2_new, sim_new = new_model(x1, x2)
            assert emb1_new.shape == (2, 128)
            assert emb2_new.shape == (2, 128)
            assert sim_new.shape == (2,)
        
        # Test that loaded model produces valid outputs
        assert torch.all(sim_orig >= 0) and torch.all(sim_orig <= 1)
        assert torch.all(sim_new >= 0) and torch.all(sim_new <= 1)
        
        # Test that embeddings are normalized
        assert torch.allclose(torch.norm(emb1_orig, dim=1), torch.ones(2), atol=1e-6)
        assert torch.allclose(torch.norm(emb1_new, dim=1), torch.ones(2), atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])
