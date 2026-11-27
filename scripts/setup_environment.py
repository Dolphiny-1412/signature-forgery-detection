"""
Environment setup script for AI-Powered Signature Verification System.
Automates the setup process for development and production environments.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path
import argparse


def run_command(command, description=""):
    """Run a shell command and handle errors."""
    print(f"🔄 {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} - Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - Failed")
        print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} is not compatible")
        print("Required: Python 3.9 or higher")
        return False


def check_system_requirements():
    """Check system requirements."""
    print("🔍 Checking system requirements...")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check available memory
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        if memory_gb >= 8:
            print(f"✅ Available memory: {memory_gb:.1f} GB")
        else:
            print(f"⚠️  Low memory: {memory_gb:.1f} GB (recommended: 8+ GB)")
    except ImportError:
        print("⚠️  Cannot check memory (psutil not installed)")
    
    # Check CUDA availability
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ CUDA available: {gpu_count} GPU(s) - {gpu_name}")
        else:
            print("ℹ️  CUDA not available (CPU-only mode)")
    except ImportError:
        print("ℹ️  PyTorch not installed yet")
    
    return True


def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = [
        "checkpoints",
        "logs", 
        "templates",
        "training_data/signatures",
        "evaluation_results",
        "scripts",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")


def install_dependencies(dev=False):
    """Install Python dependencies."""
    print("📦 Installing dependencies...")
    
    # Upgrade pip
    if not run_command("pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    # Install development dependencies if requested
    if dev:
        dev_packages = [
            "pytest",
            "pytest-cov", 
            "black",
            "flake8",
            "jupyter",
            "ipython"
        ]
        
        for package in dev_packages:
            if not run_command(f"pip install {package}", f"Installing {package}"):
                print(f"⚠️  Failed to install {package}")
    
    return True


def setup_git_hooks():
    """Setup Git hooks for code quality."""
    print("🔧 Setting up Git hooks...")
    
    git_dir = Path(".git")
    if not git_dir.exists():
        print("ℹ️  Not a Git repository, skipping Git hooks")
        return True
    
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(exist_ok=True)
    
    # Pre-commit hook
    pre_commit_hook = """#!/bin/bash
# Run code quality checks before commit

echo "Running pre-commit checks..."

# Run black formatter
echo "Running black..."
black --check src/ tests/ *.py

# Run flake8 linter
echo "Running flake8..."
flake8 src/ tests/ *.py

# Run tests
echo "Running tests..."
pytest tests/ -v

echo "Pre-commit checks completed!"
"""
    
    pre_commit_path = hooks_dir / "pre-commit"
    with open(pre_commit_path, 'w') as f:
        f.write(pre_commit_hook)
    
    # Make executable
    os.chmod(pre_commit_path, 0o755)
    print("✅ Created pre-commit hook")
    
    return True


def generate_synthetic_data():
    """Generate synthetic dataset for testing."""
    print("🎨 Generating synthetic dataset...")
    
    try:
        sys.path.append(str(Path.cwd()))
        from src.data.synthetic_generator import generate_synthetic_dataset
        
        generate_synthetic_dataset(
            output_dir="training_data/signatures",
            num_writers=20,
            signatures_per_writer=10,
            forgeries_per_writer=8
        )
        
        print("✅ Synthetic dataset generated")
        return True
        
    except Exception as e:
        print(f"❌ Failed to generate synthetic dataset: {e}")
        return False


def setup_environment_variables():
    """Setup environment variables."""
    print("🔧 Setting up environment variables...")
    
    env_file = Path(".env")
    if env_file.exists():
        print("ℹ️  .env file already exists")
        return True
    
    env_content = """# AI Signature Verification Environment Variables

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
STREAMLIT_PORT=8501

# Model Configuration
MODEL_PATH=checkpoints/best_checkpoint.pth
EMBEDDING_DIM=128
THRESHOLD=0.5

# Security
ENCRYPTION_KEY_FILE=encryption_keys.key
JWT_SECRET_KEY=your-secret-key-here

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log

# Development
ENVIRONMENT=development
DEBUG=True
"""
    
    with open(env_file, 'w') as f:
        f.write(env_content)
    
    print("✅ Created .env file")
    print("⚠️  Please update the JWT_SECRET_KEY in .env file")
    
    return True


def run_tests():
    """Run the test suite."""
    print("🧪 Running tests...")
    
    if not run_command("pytest tests/ -v", "Running test suite"):
        print("⚠️  Some tests failed, but setup can continue")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Setup AI Signature Verification environment')
    parser.add_argument('--dev', action='store_true', help='Install development dependencies')
    parser.add_argument('--skip-tests', action='store_true', help='Skip running tests')
    parser.add_argument('--skip-data', action='store_true', help='Skip generating synthetic data')
    parser.add_argument('--skip-git', action='store_true', help='Skip Git hooks setup')
    
    args = parser.parse_args()
    
    print("🚀 AI-Powered Signature Verification - Environment Setup")
    print("=" * 60)
    
    # Check system requirements
    if not check_system_requirements():
        print("❌ System requirements not met")
        return 1
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies(dev=args.dev):
        print("❌ Failed to install dependencies")
        return 1
    
    # Setup environment variables
    setup_environment_variables()
    
    # Setup Git hooks
    if not args.skip_git:
        setup_git_hooks()
    
    # Generate synthetic data
    if not args.skip_data:
        generate_synthetic_data()
    
    # Run tests
    if not args.skip_tests:
        run_tests()
    
    print("\n🎉 Environment setup completed!")
    print("\n📋 Next steps:")
    print("1. Update .env file with your configuration")
    print("2. Train a model: python src/training/train.py")
    print("3. Run Streamlit: streamlit run streamlit_app.py")
    print("4. Run API: python api_server.py")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
