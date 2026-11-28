# 🖼️ Image Processing Pipeline - Complete Guide

## Overview

The signature verification system processes images through a multi-step pipeline that converts raw signature images into normalized tensors ready for the neural network.

---

## 📋 Processing Steps

### **Step 1: Image Loading**
```python
# Load image as grayscale
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
```
- **Input**: Image file (PNG, JPG, JPEG, BMP, TIFF)
- **Output**: Grayscale numpy array (H×W)
- **Why Grayscale**: Signatures are typically black ink on white paper, so color information isn't needed

---

### **Step 2: Color Conversion**
```python
# Convert grayscale to RGB (3 channels)
image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
```
- **Input**: Grayscale array (H×W)
- **Output**: RGB array (H×W×3)
- **Why RGB**: The CNN model expects 3-channel input (even though all channels are identical)

---

### **Step 3: Resizing**
```python
# Resize to target size (224×224)
A.Resize(height=224, width=224)
```
- **Input**: Variable size image
- **Output**: 224×224×3 image
- **Why 224×224**: Standard input size for CNNs (ImageNet standard)
- **Method**: Bilinear interpolation (maintains aspect ratio, then crops/pads)

---

### **Step 4: Data Augmentation (Training Only)**

During **training**, additional augmentations are applied to increase dataset diversity:

#### **A. Random Crop**
```python
A.RandomCrop(height=224, width=224)
```
- Resize to 110% first, then random crop
- Helps model learn to be robust to slight position shifts

#### **B. Horizontal Flip**
```python
A.HorizontalFlip(p=0.3)  # 30% probability
```
- Randomly flips image horizontally
- Helps with left-handed vs right-handed signatures

#### **C. Rotation**
```python
A.Rotate(limit=15, p=0.5)  # ±15 degrees, 50% probability
```
- Rotates image by up to ±15 degrees
- Handles signatures written at slight angles

#### **D. Gaussian Blur**
```python
A.GaussianBlur(blur_limit=3, p=0.3)  # 30% probability
```
- Adds slight blur
- Simulates lower quality scans/photos

#### **E. Brightness/Contrast Adjustment**
```python
A.RandomBrightnessContrast(
    brightness_limit=0.2,  # ±20% brightness
    contrast_limit=0.2,     # ±20% contrast
    p=0.5
)
```
- Adjusts brightness and contrast
- Handles different lighting conditions

#### **F. Gaussian Noise**
```python
A.GaussNoise(p=0.3)  # 30% probability
```
- Adds random noise
- Makes model robust to image artifacts

#### **G. Elastic Transform**
```python
A.ElasticTransform(alpha=1, sigma=50, p=0.3)  # 30% probability
```
- Applies elastic deformation
- Simulates natural signature variations

**Note**: During **validation/inference**, NO augmentation is applied - only resizing and normalization.

---

### **Step 5: Normalization**
```python
A.Normalize(
    mean=[0.485, 0.456, 0.406],  # ImageNet RGB means
    std=[0.229, 0.224, 0.225]    # ImageNet RGB stds
)
```
- **Formula**: `(pixel - mean) / std`
- **Input**: RGB values [0, 255]
- **Output**: Normalized values [-2.12, 2.64] (approximately)
- **Why**: Normalizes pixel values to help neural network training converge faster

---

### **Step 6: Tensor Conversion**
```python
ToTensorV2()  # Converts to PyTorch tensor
```
- **Input**: NumPy array (224×224×3), values normalized
- **Output**: PyTorch tensor (3×224×224), dtype=float32
- **Shape Change**: (H, W, C) → (C, H, W) - channels first format

---

## 🔄 Complete Pipeline Flow

### **For Training (with augmentation)**
```
Original Image (any size, grayscale)
    ↓
Load as Grayscale (cv2.imread)
    ↓
Convert to RGB (3 identical channels)
    ↓
Resize to 110% (246×246)
    ↓
Random Crop (224×224)
    ↓
Random Horizontal Flip (30% chance)
    ↓
Random Rotation (±15°, 50% chance)
    ↓
Random Gaussian Blur (30% chance)
    ↓
Random Brightness/Contrast (50% chance)
    ↓
Random Gaussian Noise (30% chance)
    ↓
Random Elastic Transform (30% chance)
    ↓
Normalize (ImageNet stats)
    ↓
Convert to Tensor (3×224×224)
    ↓
Ready for Model Input ✅
```

### **For Validation/Inference (no augmentation)**
```
Original Image (any size, grayscale)
    ↓
Load as Grayscale (cv2.imread)
    ↓
Convert to RGB (3 identical channels)
    ↓
Resize to 224×224
    ↓
Normalize (ImageNet stats)
    ↓
Convert to Tensor (3×224×224)
    ↓
Ready for Model Input ✅
```

---

## 💻 Code Implementation

### **Basic Preprocessing (Inference)**
```python
from src.data.preprocessing import SignaturePreprocessor

# Create preprocessor
preprocessor = SignaturePreprocessor(target_size=(224, 224))

# Preprocess image from file
tensor = preprocessor.preprocess_image("signature.png", augment=False)
# Returns: torch.Tensor of shape (3, 224, 224)
```

### **Preprocessing from PIL Image**
```python
from PIL import Image

# Load image
pil_image = Image.open("signature.png")

# Preprocess
tensor = preprocessor.preprocess_pil_image(pil_image, augment=False)
```

### **Preprocessing from NumPy Array**
```python
import numpy as np
import cv2

# Load image as numpy array
np_image = cv2.imread("signature.png", cv2.IMREAD_GRAYSCALE)

# Preprocess
tensor = preprocessor.preprocess_numpy_image(np_image, augment=False)
```

### **Preprocessing from Base64 (API)**
```python
import base64
from PIL import Image
import io

# Decode base64
image_data = base64.b64decode(base64_string)
pil_image = Image.open(io.BytesIO(image_data))

# Preprocess
tensor = preprocessor.preprocess_pil_image(pil_image, augment=False)
```

---

## 📊 Input/Output Specifications

### **Input Requirements**
- **Format**: PNG, JPG, JPEG, BMP, TIFF
- **Color**: Grayscale or RGB (converted to grayscale internally)
- **Size**: Any size (automatically resized)
- **Content**: Signature image (black ink on white background preferred)

### **Output Format**
- **Type**: `torch.Tensor`
- **Shape**: `(3, 224, 224)`
- **Dtype**: `torch.float32`
- **Value Range**: Normalized [-2.12, 2.64] (approximately)
- **Device**: CPU (moved to GPU later if available)

---

## 🎯 Key Design Decisions

### **1. Why Grayscale → RGB?**
- CNNs are typically trained on RGB images
- Converting grayscale to RGB (3 identical channels) maintains compatibility
- Model architecture expects 3 input channels

### **2. Why 224×224?**
- Standard input size for many CNN architectures
- Good balance between detail preservation and computational efficiency
- Compatible with ImageNet pretrained models (if used)

### **3. Why ImageNet Normalization?**
- Standard normalization used in many vision models
- Helps with training stability
- Even though we're not using pretrained models, it's a good practice

### **4. Why Augmentation Only in Training?**
- **Training**: Need diversity to prevent overfitting
- **Inference**: Want consistent, reproducible results
- Augmentation adds randomness that we don't want during verification

---

## 🔍 Example: Processing a Signature Pair

```python
from src.data.preprocessing import SignaturePreprocessor
import torch

# Initialize preprocessor
preprocessor = SignaturePreprocessor(target_size=(224, 224))

# Process reference signature
reference_tensor = preprocessor.preprocess_image(
    "reference_signature.png", 
    augment=False
)  # Shape: (3, 224, 224)

# Process test signature
test_tensor = preprocessor.preprocess_image(
    "test_signature.png", 
    augment=False
)  # Shape: (3, 224, 224)

# Add batch dimension for model
reference_batch = reference_tensor.unsqueeze(0)  # (1, 3, 224, 224)
test_batch = test_tensor.unsqueeze(0)           # (1, 3, 224, 224)

# Move to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
reference_batch = reference_batch.to(device)
test_batch = test_batch.to(device)

# Now ready for model inference
model.eval()
with torch.no_grad():
    emb1, emb2, similarity = model(reference_batch, test_batch)
    similarity_score = similarity.item()  # e.g., 0.85
```

---

## 🛠️ Advanced: Custom Preprocessing

You can customize preprocessing by modifying the `SignaturePreprocessor` class:

```python
from src.data.preprocessing import SignaturePreprocessor
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Create custom preprocessing pipeline
custom_transform = A.Compose([
    A.Resize(256, 256),  # Larger size
    A.CenterCrop(224, 224),
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Custom normalization
    ToTensorV2()
])

# Use in preprocessor
preprocessor = SignaturePreprocessor(target_size=(224, 224))
preprocessor.val_transform = custom_transform
```

---

## 📈 Performance Considerations

### **Processing Speed**
- **Single Image**: ~5-10ms (CPU), ~1-2ms (GPU)
- **Batch Processing**: Faster per image (parallel processing)
- **Bottleneck**: Image loading (I/O) is usually slower than preprocessing

### **Memory Usage**
- **Input Image**: ~1-5 MB (depending on original size)
- **Processed Tensor**: ~600 KB (3×224×224×4 bytes)
- **Batch of 32**: ~19 MB

---

## ✅ Summary

**Image Processing Pipeline**:
1. **Load** → Grayscale image
2. **Convert** → RGB (3 channels)
3. **Resize** → 224×224
4. **Augment** → (Training only: rotation, flip, noise, etc.)
5. **Normalize** → ImageNet statistics
6. **Tensor** → PyTorch tensor (3×224×224)

**Result**: Ready for neural network input! 🚀

---

**Location**: `src/data/preprocessing.py`  
**Class**: `SignaturePreprocessor`  
**Usage**: Automatic in training, API, and Streamlit app

