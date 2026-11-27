"""
Synthetic signature dataset generator for testing and development.
Creates realistic signature images with variations for training.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import string
from pathlib import Path
from typing import List, Tuple, Optional
import argparse


class SyntheticSignatureGenerator:
    """Generates synthetic signature images for testing."""
    
    def __init__(self, image_size: Tuple[int, int] = (224, 224), background_color: int = 255):
        self.image_size = image_size
        self.background_color = background_color
        
        # Signature style parameters
        self.styles = {
            'cursive': {'complexity': 0.8, 'smoothness': 0.9},
            'print': {'complexity': 0.3, 'smoothness': 0.6},
            'mixed': {'complexity': 0.6, 'smoothness': 0.7}
        }
    
    def generate_name(self, length: int = None) -> str:
        """Generate a random name for signature."""
        if length is None:
            length = random.randint(3, 8)
        
        # Common name patterns
        first_names = ['John', 'Jane', 'Michael', 'Sarah', 'David', 'Lisa', 'Robert', 'Emily', 
                      'James', 'Jessica', 'William', 'Ashley', 'Richard', 'Amanda', 'Thomas']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 
                     'Davis', 'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez', 'Wilson']
        
        if random.random() < 0.7:  # 70% chance of real names
            return f"{random.choice(first_names)} {random.choice(last_names)}"
        else:  # 30% chance of random letters
            return ''.join(random.choices(string.ascii_letters, k=length))
    
    def create_signature_curve(self, width: int, height: int, style: str = 'cursive') -> List[Tuple[int, int]]:
        """Create a signature-like curve."""
        points = []
        
        # Starting point
        start_x = random.randint(20, width // 4)
        start_y = random.randint(height // 3, 2 * height // 3)
        points.append((start_x, start_y))
        
        # Generate curve points
        num_points = random.randint(15, 30)
        current_x, current_y = start_x, start_y
        
        for i in range(num_points):
            # Vary movement based on style
            style_params = self.styles.get(style, self.styles['cursive'])
            
            # Horizontal movement
            x_step = random.randint(3, 8)
            if random.random() < 0.3:  # Occasional backward movement
                x_step = -random.randint(1, 3)
            
            # Vertical movement (more varied for cursive)
            if style == 'cursive':
                y_step = random.randint(-4, 4)
            else:
                y_step = random.randint(-2, 2)
            
            current_x += x_step
            current_y += y_step
            
            # Keep within bounds
            current_x = max(10, min(width - 10, current_x))
            current_y = max(10, min(height - 10, current_y))
            
            points.append((current_x, current_y))
        
        return points
    
    def add_signature_variations(self, points: List[Tuple[int, int]], style: str = 'cursive') -> List[Tuple[int, int]]:
        """Add natural variations to signature points."""
        style_params = self.styles.get(style, self.styles['cursive'])
        complexity = style_params['complexity']
        smoothness = style_params['smoothness']
        
        varied_points = []
        
        for i, (x, y) in enumerate(points):
            # Add small random variations
            if random.random() < complexity:
                noise_x = random.randint(-2, 2)
                noise_y = random.randint(-2, 2)
                x += noise_x
                y += noise_y
            
            # Add smoothness by averaging with nearby points
            if i > 0 and i < len(points) - 1 and random.random() < smoothness:
                prev_x, prev_y = points[i-1]
                next_x, next_y = points[i+1]
                x = int((x + prev_x + next_x) / 3)
                y = int((y + prev_y + next_y) / 3)
            
            varied_points.append((x, y))
        
        return varied_points
    
    def draw_signature(self, points: List[Tuple[int, int]], thickness: int = 2) -> np.ndarray:
        """Draw signature on image."""
        # Create blank image
        img = np.full((self.image_size[1], self.image_size[0]), self.background_color, dtype=np.uint8)
        
        # Draw signature curve
        for i in range(len(points) - 1):
            pt1 = points[i]
            pt2 = points[i + 1]
            
            # Vary thickness slightly
            current_thickness = thickness + random.randint(-1, 1)
            current_thickness = max(1, current_thickness)
            
            cv2.line(img, pt1, pt2, 0, current_thickness)
        
        # Add some pressure variations (darker lines in some areas)
        for i in range(0, len(points) - 1, 3):
            if random.random() < 0.3:
                pt1 = points[i]
                pt2 = points[i + 1]
                cv2.line(img, pt1, pt2, 0, thickness + 1)
        
        return img
    
    def add_noise_and_artifacts(self, img: np.ndarray) -> np.ndarray:
        """Add realistic noise and artifacts."""
        # Add slight rotation
        if random.random() < 0.4:
            angle = random.uniform(-3, 3)
            h, w = img.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderValue=self.background_color)
        
        # Add slight scaling
        if random.random() < 0.3:
            scale = random.uniform(0.95, 1.05)
            h, w = img.shape
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            
            # Pad or crop to original size
            if scale < 1.0:
                # Pad
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                img = cv2.copyMakeBorder(img, pad_h, h - new_h - pad_h, 
                                       pad_w, w - new_w - pad_w, 
                                       cv2.BORDER_CONSTANT, value=self.background_color)
            else:
                # Crop
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                img = img[start_h:start_h + h, start_w:start_w + w]
        
        # Add noise
        if random.random() < 0.5:
            noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
            img = cv2.add(img, noise)
            img = np.clip(img, 0, 255)
        
        # Add slight blur
        if random.random() < 0.3:
            kernel_size = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        
        return img
    
    def generate_signature(self, writer_id: int, signature_id: int, style: str = None) -> np.ndarray:
        """Generate a single signature image."""
        if style is None:
            style = random.choice(list(self.styles.keys()))
        
        # Create signature curve
        points = self.create_signature_curve(self.image_size[0], self.image_size[1], style)
        points = self.add_signature_variations(points, style)
        
        # Draw signature
        thickness = random.randint(2, 4)
        img = self.draw_signature(points, thickness)
        
        # Add variations
        img = self.add_noise_and_artifacts(img)
        
        return img
    
    def generate_writer_signatures(self, writer_id: int, num_genuine: int = 10, num_forgeries: int = 5) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Generate genuine and forgery signatures for a writer."""
        genuine_signatures = []
        forgery_signatures = []
        
        # Generate genuine signatures (similar style)
        base_style = random.choice(list(self.styles.keys()))
        for i in range(num_genuine):
            # Slight style variation for genuine signatures
            style_variation = random.choice([base_style, base_style, 'mixed'])
            sig = self.generate_signature(writer_id, i, style_variation)
            genuine_signatures.append(sig)
        
        # Generate forgery signatures (different style)
        for i in range(num_forgeries):
            # Use different style for forgeries
            forgery_style = random.choice([s for s in self.styles.keys() if s != base_style])
            sig = self.generate_signature(writer_id, i + 100, forgery_style)
            forgery_signatures.append(sig)
        
        return genuine_signatures, forgery_signatures


def generate_synthetic_dataset(
    output_dir: str = "training_data/signatures",
    num_writers: int = 50,
    signatures_per_writer: int = 15,
    forgeries_per_writer: int = 10,
    image_size: Tuple[int, int] = (224, 224)
):
    """
    Generate a complete synthetic signature dataset.
    
    Args:
        output_dir: Output directory for the dataset
        num_writers: Number of different writers
        signatures_per_writer: Number of genuine signatures per writer
        forgeries_per_writer: Number of forgery signatures per writer
        image_size: Size of generated images
    """
    output_path = Path(output_dir)
    genuine_dir = output_path / "full_org"
    forgery_dir = output_path / "full_forg"
    
    # Create directories
    genuine_dir.mkdir(parents=True, exist_ok=True)
    forgery_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize generator
    generator = SyntheticSignatureGenerator(image_size=image_size)
    
    print(f"Generating synthetic dataset with {num_writers} writers...")
    print(f"Output directory: {output_dir}")
    
    for writer_id in range(1, num_writers + 1):
        print(f"Generating signatures for writer {writer_id}/{num_writers}")
        
        # Generate signatures
        genuine_sigs, forgery_sigs = generator.generate_writer_signatures(
            writer_id, signatures_per_writer, forgeries_per_writer
        )
        
        # Save genuine signatures
        for i, sig in enumerate(genuine_sigs):
            filename = f"genuine_{writer_id:03d}_{i:03d}.png"
            filepath = genuine_dir / filename
            cv2.imwrite(str(filepath), sig)
        
        # Save forgery signatures
        for i, sig in enumerate(forgery_sigs):
            filename = f"forgeries_{writer_id:03d}_{i:03d}.png"
            filepath = forgery_dir / filename
            cv2.imwrite(str(filepath), sig)
    
    # Create README
    readme_content = f"""
Synthetic Signature Dataset
==========================

Generated on: {Path().cwd()}
Total writers: {num_writers}
Signatures per writer: {signatures_per_writer}
Forgeries per writer: {forgeries_per_writer}
Image size: {image_size}

Directory structure:
- full_org/: Genuine signatures (genuine_XXX_YYY.png)
- full_forg/: Forgery signatures (forgeries_XXX_YYY.png)

Where XXX is the writer ID and YYY is the signature ID.

This is a synthetic dataset for testing and development purposes.
"""
    
    with open(output_path / "Readme.txt", "w") as f:
        f.write(readme_content)
    
    print(f"\nDataset generation completed!")
    print(f"Total genuine signatures: {num_writers * signatures_per_writer}")
    print(f"Total forgery signatures: {num_writers * forgeries_per_writer}")
    print(f"Dataset saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic signature dataset')
    parser.add_argument('--output_dir', type=str, default='training_data/signatures',
                        help='Output directory for the dataset')
    parser.add_argument('--num_writers', type=int, default=50,
                        help='Number of different writers')
    parser.add_argument('--signatures_per_writer', type=int, default=15,
                        help='Number of genuine signatures per writer')
    parser.add_argument('--forgeries_per_writer', type=int, default=10,
                        help='Number of forgery signatures per writer')
    parser.add_argument('--image_size', type=int, nargs=2, default=[224, 224],
                        help='Image size (width height)')
    
    args = parser.parse_args()
    
    generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_writers=args.num_writers,
        signatures_per_writer=args.signatures_per_writer,
        forgeries_per_writer=args.forgeries_per_writer,
        image_size=tuple(args.image_size)
    )


if __name__ == "__main__":
    main()
