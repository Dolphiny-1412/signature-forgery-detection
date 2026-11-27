#!/bin/bash

# Training script for AI-Powered Signature Verification System
# Provides easy commands for training with different configurations

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
DATA_DIR="training_data/signatures"
BATCH_SIZE=32
EPOCHS=100
LEARNING_RATE=0.001
DEVICE="auto"
SAVE_DIR="checkpoints"
LOG_DIR="logs"

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -d, --data-dir DIR        Data directory (default: $DATA_DIR)"
    echo "  -b, --batch-size SIZE     Batch size (default: $BATCH_SIZE)"
    echo "  -e, --epochs EPOCHS       Number of epochs (default: $EPOCHS)"
    echo "  -l, --learning-rate LR    Learning rate (default: $LEARNING_RATE)"
    echo "  --device DEVICE           Device: cpu, cuda, or auto (default: $DEVICE)"
    echo "  --save-dir DIR            Save directory (default: $SAVE_DIR)"
    echo "  --log-dir DIR             Log directory (default: $LOG_DIR)"
    echo "  --resume CHECKPOINT       Resume from checkpoint"
    echo "  --quick                   Quick training (10 epochs, small batch)"
    echo "  --full                    Full training (200 epochs, large batch)"
    echo "  --gpu                     Force GPU training"
    echo "  --cpu                     Force CPU training"
    echo "  -h, --help                Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --quick                # Quick training for testing"
    echo "  $0 --full --gpu           # Full training on GPU"
    echo "  $0 --resume checkpoints/latest_checkpoint.pth"
    echo "  $0 -e 50 -b 16 --cpu      # 50 epochs, batch size 16, CPU only"
}

# Parse command line arguments
RESUME=""
QUICK=false
FULL=false
FORCE_GPU=false
FORCE_CPU=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -d|--data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        -b|--batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        -e|--epochs)
            EPOCHS="$2"
            shift 2
            ;;
        -l|--learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --save-dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --log-dir)
            LOG_DIR="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --quick)
            QUICK=true
            shift
            ;;
        --full)
            FULL=true
            shift
            ;;
        --gpu)
            FORCE_GPU=true
            shift
            ;;
        --cpu)
            FORCE_CPU=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Apply quick training settings
if [ "$QUICK" = true ]; then
    print_info "Quick training mode enabled"
    EPOCHS=10
    BATCH_SIZE=16
    LEARNING_RATE=0.01
fi

# Apply full training settings
if [ "$FULL" = true ]; then
    print_info "Full training mode enabled"
    EPOCHS=200
    BATCH_SIZE=64
    LEARNING_RATE=0.0005
fi

# Handle device selection
if [ "$FORCE_GPU" = true ]; then
    DEVICE="cuda"
elif [ "$FORCE_CPU" = true ]; then
    DEVICE="cpu"
fi

# Check if data directory exists
if [ ! -d "$DATA_DIR" ]; then
    print_error "Data directory not found: $DATA_DIR"
    print_info "Please run: python src/data/synthetic_generator.py"
    exit 1
fi

# Check if Python is available
if ! command -v python &> /dev/null; then
    print_error "Python not found. Please install Python 3.9+"
    exit 1
fi

# Check if required packages are installed
print_info "Checking dependencies..."
python -c "import torch, streamlit, fastapi" 2>/dev/null || {
    print_error "Required packages not found. Please run: pip install -r requirements.txt"
    exit 1
}

# Create directories
mkdir -p "$SAVE_DIR" "$LOG_DIR"

# Build training command
TRAIN_CMD="python src/training/train.py"
TRAIN_CMD="$TRAIN_CMD --data_dir $DATA_DIR"
TRAIN_CMD="$TRAIN_CMD --batch_size $BATCH_SIZE"
TRAIN_CMD="$TRAIN_CMD --num_epochs $EPOCHS"
TRAIN_CMD="$TRAIN_CMD --learning_rate $LEARNING_RATE"
TRAIN_CMD="$TRAIN_CMD --device $DEVICE"
TRAIN_CMD="$TRAIN_CMD --save_dir $SAVE_DIR"
TRAIN_CMD="$TRAIN_CMD --log_dir $LOG_DIR"

if [ -n "$RESUME" ]; then
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME"
fi

# Display training configuration
print_info "Training Configuration:"
echo "  Data Directory: $DATA_DIR"
echo "  Batch Size: $BATCH_SIZE"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Device: $DEVICE"
echo "  Save Directory: $SAVE_DIR"
echo "  Log Directory: $LOG_DIR"
if [ -n "$RESUME" ]; then
    echo "  Resume from: $RESUME"
fi

# Check GPU availability if using CUDA
if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "auto" ]; then
    if python -c "import torch; print('CUDA available:', torch.cuda.is_available())" | grep -q "True"; then
        print_success "CUDA is available"
    else
        print_warning "CUDA not available, falling back to CPU"
        DEVICE="cpu"
        TRAIN_CMD=$(echo "$TRAIN_CMD" | sed 's/--device [^ ]*/--device cpu/')
    fi
fi

# Start training
print_info "Starting training..."
print_info "Command: $TRAIN_CMD"
echo ""

# Run training
if eval "$TRAIN_CMD"; then
    print_success "Training completed successfully!"
    
    # Show results
    if [ -f "$SAVE_DIR/best_checkpoint.pth" ]; then
        print_success "Best model saved to: $SAVE_DIR/best_checkpoint.pth"
    fi
    
    if [ -f "$SAVE_DIR/training_curves.png" ]; then
        print_success "Training curves saved to: $SAVE_DIR/training_curves.png"
    fi
    
    print_info "You can now:"
    echo "  1. Run evaluation: python src/evaluation/evaluate.py --checkpoint $SAVE_DIR/best_checkpoint.pth"
    echo "  2. Start API server: python api_server.py"
    echo "  3. Start Streamlit app: streamlit run streamlit_app.py"
    
else
    print_error "Training failed!"
    exit 1
fi
