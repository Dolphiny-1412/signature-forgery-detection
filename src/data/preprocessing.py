"""
Data preprocessing utilities for signature verification.
Includes image preprocessing, augmentation, and dataset creation.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    # Fallback to basic transforms
    import torchvision.transforms as T
from typing import Tuple, List, Dict, Optional
import random
from pathlib import Path
from functools import lru_cache
import hashlib
from collections import OrderedDict
import threading


class SignaturePreprocessor:
    """Handles signature image preprocessing and normalization."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        
        if HAS_ALBUMENTATIONS:
            # Basic preprocessing pipeline (optimized)
            self.basic_transform = A.Compose([
                A.Resize(height=target_size[0], width=target_size[1], interpolation=cv2.INTER_LINEAR),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet RGB stats
                ToTensorV2()
            ], p=1.0)
            
            # Training augmentation pipeline (optimized - removed expensive operations)
            self.train_transform = A.Compose([
                A.Resize(height=int(target_size[0] * 1.1), width=int(target_size[1] * 1.1), interpolation=cv2.INTER_LINEAR),
                A.RandomCrop(height=target_size[0], width=target_size[1]),
                A.HorizontalFlip(p=0.3),
                A.Rotate(limit=15, p=0.5, interpolation=cv2.INTER_LINEAR),
                A.GaussianBlur(blur_limit=3, p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], p=1.0)
            
            # Validation/test preprocessing (optimized)
            self.val_transform = A.Compose([
                A.Resize(height=target_size[0], width=target_size[1], interpolation=cv2.INTER_LINEAR),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], p=1.0)
            
        else:
            # Fallback to torchvision transforms
            self.basic_transform = T.Compose([
                T.Resize(target_size),
                T.Grayscale(num_output_channels=3),  # Keep 3 channels for model compatibility
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet RGB stats
            ])
            
            self.train_transform = T.Compose([
                T.Resize((int(target_size[0] * 1.1), int(target_size[1] * 1.1))),
                T.RandomCrop(target_size),
                T.RandomHorizontalFlip(p=0.3),
                T.RandomRotation(15),
                T.Grayscale(num_output_channels=3),  # Keep 3 channels for model compatibility
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet RGB stats
            ])
            
            self.val_transform = T.Compose([
                T.Resize(target_size),
                T.Grayscale(num_output_channels=3),  # Keep 3 channels for model compatibility
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet RGB stats
            ])
    
    def preprocess_image(self, image_path: str, augment: bool = False) -> torch.Tensor:
        """
        Preprocess a single signature image.
        
        Args:
            image_path: Path to the image file
            augment: Whether to apply augmentation
            
        Returns:
            Preprocessed image tensor
        """
        # Load image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        if HAS_ALBUMENTATIONS:
            # Convert to RGB format for albumentations
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Apply preprocessing
            if augment:
                transformed = self.train_transform(image=image)
            else:
                transformed = self.val_transform(image=image)
            
            return transformed['image']
        else:
            # Convert to PIL Image for torchvision
            pil_image = Image.fromarray(image)
            
            # Apply preprocessing
            if augment:
                return self.train_transform(pil_image)
            else:
                return self.val_transform(pil_image)
    
    def preprocess_pil_image(self, pil_image: Image.Image, augment: bool = False) -> torch.Tensor:
        """
        Preprocess a PIL image.
        
        Args:
            pil_image: PIL Image object
            augment: Whether to apply augmentation
            
        Returns:
            Preprocessed image tensor
        """
        if HAS_ALBUMENTATIONS:
            # Convert PIL to numpy array
            if pil_image.mode != 'L':
                pil_image = pil_image.convert('L')
            
            image = np.array(pil_image)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Apply preprocessing
            if augment:
                transformed = self.train_transform(image=image)
            else:
                transformed = self.val_transform(image=image)
            
            return transformed['image']
        else:
            # Convert to grayscale if needed
            if pil_image.mode != 'L':
                pil_image = pil_image.convert('L')
            
            # Apply preprocessing
            if augment:
                return self.train_transform(pil_image)
            else:
                return self.val_transform(pil_image)
    
    def preprocess_numpy_image(self, np_image: np.ndarray, augment: bool = False) -> torch.Tensor:
        """
        Preprocess a numpy image array.
        
        Args:
            np_image: Numpy image array
            augment: Whether to apply augmentation
            
        Returns:
            Preprocessed image tensor
        """
        if HAS_ALBUMENTATIONS:
            # Ensure grayscale
            if len(np_image.shape) == 3:
                np_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2GRAY)
            
            # Convert to RGB for albumentations
            image = cv2.cvtColor(np_image, cv2.COLOR_GRAY2RGB)
            
            # Apply preprocessing
            if augment:
                transformed = self.train_transform(image=image)
            else:
                transformed = self.val_transform(image=image)
            
            return transformed['image']
        else:
            # Ensure grayscale
            if len(np_image.shape) == 3:
                np_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2GRAY)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(np_image)
            
            # Apply preprocessing
            if augment:
                return self.train_transform(pil_image)
            else:
                return self.val_transform(pil_image)


class SignatureDataset(Dataset):
    """Dataset class for signature verification pairs with optimized image loading."""
    
    def __init__(
        self,
        genuine_dir: str,
        forgery_dir: str,
        writer_ids: List[int],
        preprocessor: SignaturePreprocessor,
        augment: bool = False,
        pairs_per_writer: int = 50,
        cache_images: bool = True,
        max_cache_size: int = 1000
    ):
        """
        Initialize signature dataset.
        
        Args:
            genuine_dir: Directory containing genuine signatures
            forgery_dir: Directory containing forgery signatures
            writer_ids: List of writer IDs to include
            preprocessor: Image preprocessor
            augment: Whether to apply augmentation
            pairs_per_writer: Number of pairs to generate per writer
            cache_images: Whether to cache loaded images in memory
            max_cache_size: Maximum number of images to cache
        """
        self.genuine_dir = Path(genuine_dir)
        self.forgery_dir = Path(forgery_dir)
        self.writer_ids = writer_ids
        self.preprocessor = preprocessor
        self.augment = augment
        self.pairs_per_writer = pairs_per_writer
        self.cache_images = cache_images
        self.max_cache_size = max_cache_size
        
        # Image cache (stores raw numpy arrays for faster loading)
        # Use OrderedDict for LRU cache behavior
        self._image_cache = OrderedDict()
        self._cache_lock = threading.Lock()
        
        self.pairs = self._generate_pairs()
    
    def _load_image_optimized(self, image_path: str) -> np.ndarray:
        """
        Load image with optimized caching for faster access.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Grayscale image as numpy array
        """
        # Use cache key based on path
        cache_key = str(image_path)
        
        # Check cache first (thread-safe)
        if self.cache_images:
            with self._cache_lock:
                if cache_key in self._image_cache:
                    # Move to end (LRU)
                    self._image_cache.move_to_end(cache_key)
                    return self._image_cache[cache_key].copy()
        
        # Load image with optimized settings
        try:
            # Use cv2 with optimized flags for faster loading
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Optimize image format (ensure contiguous array)
            if not image.flags['C_CONTIGUOUS']:
                image = np.ascontiguousarray(image)
                
        except Exception as e:
            # Fallback to PIL
            try:
                pil_image = Image.open(image_path).convert('L')
                image = np.array(pil_image, dtype=np.uint8)
                if not image.flags['C_CONTIGUOUS']:
                    image = np.ascontiguousarray(image)
            except Exception as e2:
                raise ValueError(f"Could not load image {image_path}: {e}, {e2}")
        
        # Cache the image (with size limit, thread-safe)
        if self.cache_images:
            with self._cache_lock:
                if len(self._image_cache) >= self.max_cache_size:
                    # Remove oldest entry (LRU)
                    if self._image_cache:
                        self._image_cache.popitem(last=False)
                # Add new entry
                self._image_cache[cache_key] = image.copy()
                # Move to end (most recently used)
                self._image_cache.move_to_end(cache_key)
        
        return image
    
    def _get_writer_files(self, writer_id: int) -> Tuple[List[str], List[str]]:
        """Get genuine and forgery files for a specific writer."""
        # Try multiple patterns to find files
        patterns = [
            f"*_{writer_id}_*.png",
            f"*_{writer_id}_*.jpg",
            f"*_{writer_id}_*.jpeg",
            f"*{writer_id}*.png",
            f"*{writer_id}*.jpg",
            f"*{writer_id}*.jpeg",
            f"*writer_{writer_id}*.png",
            f"*writer_{writer_id}*.jpg",
        ]
        
        genuine_files = []
        for pattern in patterns:
            genuine_files.extend(list(self.genuine_dir.glob(pattern)))
            if genuine_files:
                break
        
        # Try multiple patterns for forgeries
        forgery_patterns = [
            f"forgeries_{writer_id}_*.png",
            f"forgeries_{writer_id}_*.jpg",
            f"forgery_{writer_id}_*.png",
            f"forgery_{writer_id}_*.jpg",
            f"*forgery*{writer_id}*.png",
            f"*forgery*{writer_id}*.jpg",
        ]
        
        forgery_files = []
        for pattern in forgery_patterns:
            forgery_files.extend(list(self.forgery_dir.glob(pattern)))
            if forgery_files:
                break
        
        # If no specific writer files found, get all files (for datasets without writer IDs)
        if not genuine_files:
            all_genuine = list(self.genuine_dir.glob("*.png")) + \
                         list(self.genuine_dir.glob("*.jpg")) + \
                         list(self.genuine_dir.glob("*.jpeg"))
            # Use writer_id as index to get subset
            if all_genuine and writer_id < len(all_genuine):
                genuine_files = [all_genuine[writer_id]]
        
        if not forgery_files:
            all_forgery = list(self.forgery_dir.glob("*.png")) + \
                         list(self.forgery_dir.glob("*.jpg")) + \
                         list(self.forgery_dir.glob("*.jpeg"))
            if all_forgery and writer_id < len(all_forgery):
                forgery_files = [all_forgery[writer_id]]
        
        return [str(f) for f in genuine_files], [str(f) for f in forgery_files]
    
    def _generate_pairs(self) -> List[Tuple[str, str, int]]:
        """Generate signature pairs with labels."""
        pairs = []
        
        # Collect all genuine and forgery files across all writers
        all_genuine_files = []
        all_forgery_files = []
        
        for writer_id in self.writer_ids:
            genuine_files, forgery_files = self._get_writer_files(writer_id)
            all_genuine_files.extend(genuine_files)
            all_forgery_files.extend(forgery_files)
        
        # Remove duplicates
        all_genuine_files = list(set(all_genuine_files))
        all_forgery_files = list(set(all_forgery_files))
        
        # If we have files but no specific writer structure, use all files
        if not all_genuine_files:
            # Try to get all files from directories
            all_genuine_files = list(self.genuine_dir.glob("*.png")) + \
                               list(self.genuine_dir.glob("*.jpg")) + \
                               list(self.genuine_dir.glob("*.jpeg"))
            all_genuine_files = [str(f) for f in all_genuine_files]
        
        if not all_forgery_files and self.forgery_dir.exists():
            all_forgery_files = list(self.forgery_dir.glob("*.png")) + \
                               list(self.forgery_dir.glob("*.jpg")) + \
                               list(self.forgery_dir.glob("*.jpeg"))
            all_forgery_files = [str(f) for f in all_forgery_files]
        
        if len(all_genuine_files) < 2:
            print(f"[WARNING] Warning: Only {len(all_genuine_files)} genuine files found. Need at least 2.")
            return pairs
        
        # Generate genuine pairs (same writer or random genuine pairs)
        genuine_pairs_count = self.pairs_per_writer * len(self.writer_ids) // 2
        genuine_pairs_count = min(genuine_pairs_count, len(all_genuine_files) * (len(all_genuine_files) - 1) // 2)
        
        for _ in range(genuine_pairs_count):
            if len(all_genuine_files) >= 2:
                img1, img2 = random.sample(all_genuine_files, 2)
                pairs.append((img1, img2, 1))  # Label 1 for genuine
        
        # Generate forgery pairs (genuine vs forgery, or different genuine signatures)
        forgery_pairs_count = self.pairs_per_writer * len(self.writer_ids) - genuine_pairs_count
        
        for _ in range(forgery_pairs_count):
            if len(all_forgery_files) > 0 and len(all_genuine_files) > 0:
                # Genuine vs forgery
                genuine_img = random.choice(all_genuine_files)
                forgery_img = random.choice(all_forgery_files)
                pairs.append((genuine_img, forgery_img, 0))  # Label 0 for forgery
            elif len(all_genuine_files) >= 2:
                # If no forgeries, create negative pairs from different genuine signatures
                # (This is less ideal but allows training to proceed)
                img1, img2 = random.sample(all_genuine_files, 2)
                pairs.append((img1, img2, 0))  # Label 0 (treat as different)
        
        # Shuffle pairs
        random.shuffle(pairs)
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a signature pair with label."""
        img1_path, img2_path, label = self.pairs[idx]
        
        try:
            # Load images with caching
            img1_array = self._load_image_optimized(img1_path)
            img2_array = self._load_image_optimized(img2_path)
            
            # Preprocess using numpy arrays (faster than file I/O)
            img1 = self.preprocessor.preprocess_numpy_image(img1_array, self.augment)
            img2 = self.preprocessor.preprocess_numpy_image(img2_array, self.augment)
        except Exception as e:
            # Fallback to file-based preprocessing
            img1 = self.preprocessor.preprocess_image(img1_path, self.augment)
            img2 = self.preprocessor.preprocess_image(img2_path, self.augment)
        
        return img1, img2, torch.tensor(label, dtype=torch.float32)


def create_writer_independent_splits(
    data_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Create writer-independent train/val/test splits.
    Automatically detects genuine directory structure.
    
    Args:
        data_dir: Directory containing signature data
        train_ratio: Ratio of writers for training
        val_ratio: Ratio of writers for validation
        test_ratio: Ratio of writers for testing
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_writers, val_writers, test_writers)
    """
    from src.data.data_detector import SignatureDataDetector
    
    # Auto-detect genuine directory
    detector = SignatureDataDetector()
    data_info = detector.detect_data_structure(Path(data_dir))
    
    if data_info and data_info['genuine_dir']:
        genuine_dir = Path(data_info['genuine_dir'])
    else:
        # Fallback to standard structure
        genuine_dir = Path(data_dir) / "full_org"
    
    # Get all image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
    all_files = []
    for ext in image_extensions:
        all_files.extend(list(genuine_dir.glob(f'*{ext}')))
        all_files.extend(list(genuine_dir.glob(f'*{ext.upper()}')))
    
    # Extract writer IDs from filenames
    writer_ids = set()
    for file_path in all_files:
        # Try multiple patterns to extract writer ID
        parts = file_path.stem.split('_')
        for part in parts:
            try:
                writer_id = int(part)
                writer_ids.add(writer_id)
                break
            except ValueError:
                continue
    
    # If no writer IDs found, create synthetic writer groups
    if len(writer_ids) == 0:
        # Group files into synthetic writers (10 files per writer)
        files_per_writer = max(10, len(all_files) // 100)  # At least 10 files per writer
        n_writers = max(1, len(all_files) // files_per_writer)
        writer_ids = set(range(n_writers))
        print(f"[WARNING] No writer IDs found in filenames. Created {n_writers} synthetic writer groups.")
    
    writer_ids = sorted(list(writer_ids))
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    random.shuffle(writer_ids)
    
    # Calculate split indices
    total_writers = len(writer_ids)
    if total_writers == 0:
        raise ValueError(f"No writers found in {genuine_dir}")
    
    train_end = max(1, int(total_writers * train_ratio))
    val_end = train_end + max(1, int(total_writers * val_ratio))
    
    train_writers = writer_ids[:train_end]
    val_writers = writer_ids[train_end:val_end] if val_end < total_writers else writer_ids[train_end:]
    test_writers = writer_ids[val_end:] if val_end < total_writers else []
    
    # Ensure we have at least one writer in each split
    if len(test_writers) == 0 and len(val_writers) > 1:
        split_idx = len(val_writers) // 2
        test_writers = val_writers[split_idx:]
        val_writers = val_writers[:split_idx]
    
    print(f"Writer-independent splits:")
    print(f"  Train writers: {len(train_writers)}")
    print(f"  Val writers: {len(val_writers)}")
    print(f"  Test writers: {len(test_writers)}")
    
    return train_writers, val_writers, test_writers


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (224, 224),
    pairs_per_writer: int = 50
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    Automatically detects data structure if standard structure not found.
    
    Args:
        data_dir: Directory containing signature data
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        target_size: Target image size
        pairs_per_writer: Number of pairs per writer
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from src.data.data_detector import SignatureDataDetector
    
    # Auto-detect data structure
    detector = SignatureDataDetector()
    data_info = detector.detect_data_structure(Path(data_dir))
    
    if data_info:
        genuine_dir = data_info['genuine_dir'] or data_info['base_dir']
        forgery_dir = data_info['forgery_dir'] or data_info['base_dir']
        print(f"[OK] Detected data structure: {data_info['structure_type']}")
        print(f"  Genuine: {data_info['genuine_count']} images")
        print(f"  Forgery: {data_info['forgery_count']} images")
    else:
        # Fallback to standard structure
        genuine_dir = os.path.join(data_dir, "full_org")
        forgery_dir = os.path.join(data_dir, "full_forg")
        print(f"[WARNING] Using standard structure: {genuine_dir}, {forgery_dir}")
    
    # Verify directories exist
    if not os.path.exists(genuine_dir) and not os.path.exists(forgery_dir):
        raise ValueError(f"Could not find signature data in {data_dir}")
    
    # Create writer-independent splits
    train_writers, val_writers, test_writers = create_writer_independent_splits(data_dir)
    
    # Create preprocessor
    preprocessor = SignaturePreprocessor(target_size=target_size)
    
    train_dataset = SignatureDataset(
        genuine_dir=genuine_dir,
        forgery_dir=forgery_dir,
        writer_ids=train_writers,
        preprocessor=preprocessor,
        augment=True,
        pairs_per_writer=pairs_per_writer
    )
    
    val_dataset = SignatureDataset(
        genuine_dir=genuine_dir,
        forgery_dir=forgery_dir,
        writer_ids=val_writers,
        preprocessor=preprocessor,
        augment=False,
        pairs_per_writer=pairs_per_writer
    )
    
    test_dataset = SignatureDataset(
        genuine_dir=genuine_dir,
        forgery_dir=forgery_dir,
        writer_ids=test_writers,
        preprocessor=preprocessor,
        augment=False,
        pairs_per_writer=pairs_per_writer
    )
    
    # Optimize num_workers for Windows (multiprocessing issues)
    import platform
    if platform.system() == 'Windows':
        # Windows has issues with multiprocessing, use 0 or 1
        num_workers = min(num_workers, 1) if num_workers > 0 else 0
        pin_memory = False  # Can cause issues on Windows
    else:
        pin_memory = torch.cuda.is_available()  # Only pin if using GPU
    
    # Create dataloaders with optimized settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,  # Keep workers alive between epochs
        prefetch_factor=2 if num_workers > 0 else None  # Prefetch batches
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    print(f"Created dataloaders:")
    print(f"Train: {len(train_dataset)} pairs, {len(train_loader)} batches")
    print(f"Val: {len(val_dataset)} pairs, {len(val_loader)} batches")
    print(f"Test: {len(test_dataset)} pairs, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the preprocessing pipeline
    data_dir = "training_data/signatures"
    
    if os.path.exists(data_dir):
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dir=data_dir,
            batch_size=4,
            num_workers=0  # Set to 0 for testing
        )
        
        # Test a batch
        for batch_idx, (img1, img2, labels) in enumerate(train_loader):
            print(f"Batch {batch_idx}:")
            print(f"Image 1 shape: {img1.shape}")
            print(f"Image 2 shape: {img2.shape}")
            print(f"Labels: {labels}")
            break
    else:
        print(f"Data directory {data_dir} not found!")
