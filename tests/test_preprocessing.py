"""
Unit tests for data preprocessing utilities.
"""

import pytest
import torch
import numpy as np
import cv2
from PIL import Image
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.preprocessing import SignaturePreprocessor, SignatureDataset, create_writer_independent_splits


class TestSignaturePreprocessor:
    """Test cases for SignaturePreprocessor."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = SignaturePreprocessor(target_size=(224, 224))
        self.test_image_size = (300, 200)
    
    def create_test_image(self, size=None):
        """Create a test image."""
        if size is None:
            size = self.test_image_size
        
        # Create a simple test image
        image = np.random.randint(0, 256, (size[1], size[0]), dtype=np.uint8)
        return Image.fromarray(image, mode='L')
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        assert self.preprocessor.target_size == (224, 224)
        assert self.preprocessor.basic_transform is not None
        assert self.preprocessor.train_transform is not None
        assert self.preprocessor.val_transform is not None
    
    def test_preprocess_pil_image(self):
        """Test preprocessing PIL image."""
        image = self.create_test_image()
        
        # Test without augmentation
        tensor = self.preprocessor.preprocess_pil_image(image, augment=False)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)  # RGB channels
        assert tensor.dtype == torch.float32
    
    def test_preprocess_pil_image_with_augmentation(self):
        """Test preprocessing PIL image with augmentation."""
        image = self.create_test_image()
        
        # Test with augmentation
        tensor = self.preprocessor.preprocess_pil_image(image, augment=True)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
    
    def test_preprocess_numpy_image(self):
        """Test preprocessing numpy image."""
        np_image = np.random.randint(0, 256, (200, 300), dtype=np.uint8)
        
        tensor = self.preprocessor.preprocess_numpy_image(np_image, augment=False)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
    
    def test_different_image_sizes(self):
        """Test preprocessing with different image sizes."""
        sizes = [(100, 100), (500, 300), (224, 224), (50, 200)]
        
        for size in sizes:
            image = self.create_test_image(size)
            tensor = self.preprocessor.preprocess_pil_image(image, augment=False)
            
            assert tensor.shape == (3, 224, 224)
    
    def test_image_normalization(self):
        """Test that images are properly normalized."""
        # Create white image
        white_image = Image.new('L', (224, 224), 255)
        tensor = self.preprocessor.preprocess_pil_image(white_image, augment=False)
        
        # Check that values are in reasonable range after normalization
        assert tensor.min() >= -3.0  # Should be normalized
        assert tensor.max() <= 3.0
    
    def test_augmentation_consistency(self):
        """Test that augmentation produces different results."""
        image = self.create_test_image()
        
        # Process same image multiple times with augmentation
        tensors = []
        for _ in range(5):
            tensor = self.preprocessor.preprocess_pil_image(image, augment=True)
            tensors.append(tensor)
        
        # Check that at least some results are different
        all_same = all(torch.allclose(tensors[0], t) for t in tensors[1:])
        assert not all_same, "Augmentation should produce different results"
    
    def test_no_augmentation_consistency(self):
        """Test that no augmentation produces consistent results."""
        image = self.create_test_image()
        
        # Process same image multiple times without augmentation
        tensors = []
        for _ in range(3):
            tensor = self.preprocessor.preprocess_pil_image(image, augment=False)
            tensors.append(tensor)
        
        # Check that all results are the same
        all_same = all(torch.allclose(tensors[0], t) for t in tensors[1:])
        assert all_same, "No augmentation should produce consistent results"


class TestSignatureDataset:
    """Test cases for SignatureDataset."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = SignaturePreprocessor(target_size=(224, 224))
        
        # Create temporary directories for testing
        self.temp_dir = Path("temp_test_data")
        self.genuine_dir = self.temp_dir / "full_org"
        self.forgery_dir = self.temp_dir / "full_forg"
        
        self.genuine_dir.mkdir(parents=True, exist_ok=True)
        self.forgery_dir.mkdir(parents=True, exist_ok=True)
        
        # Create test images
        self._create_test_images()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def _create_test_images(self):
        """Create test signature images."""
        # Create genuine signatures for writer 1
        for i in range(5):
            image = Image.new('L', (224, 224), 255)
            image.save(self.genuine_dir / f"genuine_1_{i:03d}.png")
        
        # Create forgery signatures for writer 1
        for i in range(3):
            image = Image.new('L', (224, 224), 200)
            image.save(self.forgery_dir / f"forgeries_1_{i:03d}.png")
        
        # Create genuine signatures for writer 2
        for i in range(4):
            image = Image.new('L', (224, 224), 255)
            image.save(self.genuine_dir / f"genuine_2_{i:03d}.png")
        
        # Create forgery signatures for writer 2
        for i in range(2):
            image = Image.new('L', (224, 224), 200)
            image.save(self.forgery_dir / f"forgeries_2_{i:03d}.png")
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        writer_ids = [1, 2]
        dataset = SignatureDataset(
            genuine_dir=str(self.genuine_dir),
            forgery_dir=str(self.forgery_dir),
            writer_ids=writer_ids,
            preprocessor=self.preprocessor,
            augment=False,
            pairs_per_writer=10
        )
        
        assert len(dataset) > 0
        assert len(dataset.pairs) > 0
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        writer_ids = [1]
        dataset = SignatureDataset(
            genuine_dir=str(self.genuine_dir),
            forgery_dir=str(self.forgery_dir),
            writer_ids=writer_ids,
            preprocessor=self.preprocessor,
            augment=False,
            pairs_per_writer=5
        )
        
        if len(dataset) > 0:
            img1, img2, label = dataset[0]
            
            assert isinstance(img1, torch.Tensor)
            assert isinstance(img2, torch.Tensor)
            assert isinstance(label, torch.Tensor)
            
            assert img1.shape == (3, 224, 224)
            assert img2.shape == (3, 224, 224)
            assert label.shape == ()
            assert label.item() in [0.0, 1.0]
    
    def test_dataset_pairs_generation(self):
        """Test that dataset generates appropriate pairs."""
        writer_ids = [1]
        dataset = SignatureDataset(
            genuine_dir=str(self.genuine_dir),
            forgery_dir=str(self.forgery_dir),
            writer_ids=writer_ids,
            preprocessor=self.preprocessor,
            augment=False,
            pairs_per_writer=10
        )
        
        # Check that we have both genuine and forgery pairs
        genuine_pairs = sum(1 for _, _, label in dataset.pairs if label == 1)
        forgery_pairs = sum(1 for _, _, label in dataset.pairs if label == 0)
        
        assert genuine_pairs > 0, "Should have genuine pairs"
        assert forgery_pairs > 0, "Should have forgery pairs"
    
    def test_dataset_with_augmentation(self):
        """Test dataset with augmentation."""
        writer_ids = [1]
        dataset = SignatureDataset(
            genuine_dir=str(self.genuine_dir),
            forgery_dir=str(self.forgery_dir),
            writer_ids=writer_ids,
            preprocessor=self.preprocessor,
            augment=True,
            pairs_per_writer=5
        )
        
        if len(dataset) > 0:
            img1, img2, label = dataset[0]
            
            assert isinstance(img1, torch.Tensor)
            assert isinstance(img2, torch.Tensor)
            assert img1.shape == (3, 224, 224)
            assert img2.shape == (3, 224, 224)


class TestWriterIndependentSplits:
    """Test cases for writer-independent splits."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = Path("temp_test_splits")
        self.genuine_dir = self.temp_dir / "full_org"
        self.genuine_dir.mkdir(parents=True, exist_ok=True)
        
        # Create test files for multiple writers
        for writer_id in range(1, 21):  # 20 writers
            for sig_id in range(5):
                image = Image.new('L', (224, 224), 255)
                image.save(self.genuine_dir / f"genuine_{writer_id:03d}_{sig_id:03d}.png")
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_writer_splits_creation(self):
        """Test creation of writer-independent splits."""
        train_writers, val_writers, test_writers = create_writer_independent_splits(
            str(self.temp_dir),
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42
        )
        
        # Check that all writers are included
        all_writers = set(train_writers + val_writers + test_writers)
        expected_writers = set(range(1, 21))
        assert all_writers == expected_writers
        
        # Check that no writer appears in multiple splits
        assert len(set(train_writers) & set(val_writers)) == 0
        assert len(set(train_writers) & set(test_writers)) == 0
        assert len(set(val_writers) & set(test_writers)) == 0
        
        # Check approximate ratios
        total_writers = len(all_writers)
        assert abs(len(train_writers) - total_writers * 0.7) <= 1
        assert abs(len(val_writers) - total_writers * 0.15) <= 1
        assert abs(len(test_writers) - total_writers * 0.15) <= 1
    
    def test_writer_splits_reproducibility(self):
        """Test that splits are reproducible with same seed."""
        splits1 = create_writer_independent_splits(str(self.temp_dir), random_seed=42)
        splits2 = create_writer_independent_splits(str(self.temp_dir), random_seed=42)
        
        assert splits1[0] == splits2[0]  # Train writers
        assert splits1[1] == splits2[1]  # Val writers
        assert splits1[2] == splits2[2]  # Test writers
    
    def test_writer_splits_different_seeds(self):
        """Test that different seeds produce different splits."""
        splits1 = create_writer_independent_splits(str(self.temp_dir), random_seed=42)
        splits2 = create_writer_independent_splits(str(self.temp_dir), random_seed=123)
        
        # At least one split should be different
        assert (splits1[0] != splits2[0] or 
                splits1[1] != splits2[1] or 
                splits1[2] != splits2[2])
    
    def test_custom_ratios(self):
        """Test custom train/val/test ratios."""
        train_writers, val_writers, test_writers = create_writer_independent_splits(
            str(self.temp_dir),
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_seed=42
        )
        
        total_writers = len(train_writers) + len(val_writers) + len(test_writers)
        
        # Check approximate ratios
        assert abs(len(train_writers) - total_writers * 0.8) <= 1
        assert abs(len(val_writers) - total_writers * 0.1) <= 1
        assert abs(len(test_writers) - total_writers * 0.1) <= 1


if __name__ == "__main__":
    pytest.main([__file__])
