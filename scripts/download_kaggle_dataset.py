"""
Script to download signature dataset from Kaggle.
Provides instructions and automated download functionality.
"""

import os
import sys
import subprocess
import json
from pathlib import Path
import argparse


def check_kaggle_installation():
    """Check if Kaggle CLI is installed."""
    try:
        result = subprocess.run(['kaggle', '--version'], 
                              capture_output=True, text=True, check=True)
        print(f"✅ Kaggle CLI found: {result.stdout.strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle CLI not found!")
        return False


def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_key = kaggle_dir / 'kaggle.json'
    
    if kaggle_key.exists():
        print("✅ Kaggle API credentials found")
        return True
    else:
        print("❌ Kaggle API credentials not found!")
        print(f"Expected location: {kaggle_key}")
        return False


def setup_kaggle_credentials():
    """Guide user through setting up Kaggle credentials."""
    print("\n🔧 Setting up Kaggle API credentials:")
    print("1. Go to https://www.kaggle.com/account")
    print("2. Scroll down to 'API' section")
    print("3. Click 'Create New API Token'")
    print("4. This will download 'kaggle.json' file")
    print("5. Place the file in ~/.kaggle/ directory")
    print("6. Set proper permissions: chmod 600 ~/.kaggle/kaggle.json")
    
    # Try to create the directory
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    print(f"\n📁 Created directory: {kaggle_dir}")
    
    return False


def download_signature_dataset(dataset_name="signature-verification-dataset", 
                             output_dir="training_data"):
    """Download signature verification dataset from Kaggle."""
    
    print(f"\n📥 Downloading dataset: {dataset_name}")
    print(f"📁 Output directory: {output_dir}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download dataset
        cmd = [
            'kaggle', 'datasets', 'download',
            '-d', dataset_name,
            '-p', str(output_path),
            '--unzip'
        ]
        
        print(f"🚀 Running command: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        print("✅ Dataset downloaded successfully!")
        
        # List downloaded files
        print("\n📋 Downloaded files:")
        for file_path in output_path.rglob('*'):
            if file_path.is_file():
                print(f"  - {file_path.relative_to(output_path)}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error downloading dataset: {e}")
        print(f"Error output: {e.stderr}")
        return False


def download_alternative_datasets():
    """Download alternative signature datasets."""
    
    alternative_datasets = [
        {
            "name": "cedar-signature-dataset",
            "description": "CEDAR signature dataset",
            "url": "https://www.kaggle.com/datasets/cedar-signature-dataset"
        },
        {
            "name": "signature-verification-dataset",
            "description": "General signature verification dataset",
            "url": "https://www.kaggle.com/datasets/signature-verification-dataset"
        },
        {
            "name": "handwritten-signatures",
            "description": "Handwritten signatures dataset",
            "url": "https://www.kaggle.com/datasets/handwritten-signatures"
        }
    ]
    
    print("\n📚 Alternative signature datasets available:")
    for i, dataset in enumerate(alternative_datasets, 1):
        print(f"{i}. {dataset['name']}")
        print(f"   Description: {dataset['description']}")
        print(f"   URL: {dataset['url']}")
        print()
    
    return alternative_datasets


def generate_synthetic_dataset():
    """Generate synthetic dataset as fallback."""
    print("\n🎨 Generating synthetic dataset as fallback...")
    
    try:
        # Import and run synthetic generator
        sys.path.append(str(Path(__file__).parent.parent))
        from src.data.synthetic_generator import generate_synthetic_dataset
        
        generate_synthetic_dataset(
            output_dir="training_data/signatures",
            num_writers=50,
            signatures_per_writer=15,
            forgeries_per_writer=10
        )
        
        print("✅ Synthetic dataset generated successfully!")
        return True
        
    except ImportError as e:
        print(f"❌ Error importing synthetic generator: {e}")
        return False
    except Exception as e:
        print(f"❌ Error generating synthetic dataset: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Download signature dataset from Kaggle')
    parser.add_argument('--dataset', type=str, default='signature-verification-dataset',
                        help='Kaggle dataset name')
    parser.add_argument('--output-dir', type=str, default='training_data',
                        help='Output directory for dataset')
    parser.add_argument('--synthetic-fallback', action='store_true',
                        help='Generate synthetic dataset if Kaggle download fails')
    parser.add_argument('--setup-only', action='store_true',
                        help='Only show setup instructions')
    
    args = parser.parse_args()
    
    print("🔍 AI-Powered Signature Verification - Dataset Downloader")
    print("=" * 60)
    
    if args.setup_only:
        print("\n📋 Setup Instructions:")
        print("1. Install Kaggle CLI: pip install kaggle")
        print("2. Get API credentials from https://www.kaggle.com/account")
        print("3. Place kaggle.json in ~/.kaggle/ directory")
        print("4. Set permissions: chmod 600 ~/.kaggle/kaggle.json")
        print("5. Run this script again to download dataset")
        return
    
    # Check Kaggle installation
    if not check_kaggle_installation():
        print("\n💡 To install Kaggle CLI:")
        print("pip install kaggle")
        return
    
    # Check credentials
    if not check_kaggle_credentials():
        setup_kaggle_credentials()
        return
    
    # Try to download dataset
    success = download_signature_dataset(args.dataset, args.output_dir)
    
    if not success:
        print("\n❌ Failed to download from Kaggle!")
        
        # Show alternative datasets
        download_alternative_datasets()
        
        # Try synthetic dataset if requested
        if args.synthetic_fallback:
            if generate_synthetic_dataset():
                print("\n✅ Using synthetic dataset for development and testing")
            else:
                print("\n❌ Failed to generate synthetic dataset")
        else:
            print("\n💡 You can:")
            print("1. Try a different dataset name")
            print("2. Use --synthetic-fallback to generate synthetic data")
            print("3. Manually download and place signature images in training_data/signatures/")
    
    print("\n🎉 Dataset setup completed!")


if __name__ == "__main__":
    main()
