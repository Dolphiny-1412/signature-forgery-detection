# 🔐 AI-Powered Signature Verification System

> **Status note.** The Streamlit app ships with the small trained `fast_cnn` checkpoint and runs without any dataset. The default similarity threshold is **0.30**, calibrated on a genuine/forgery pair from the same writer (genuine scored about 0.44, forgery about 0.16). This is a small-sample calibration, not a full evaluation. The larger Siamese/CNN-RNN checkpoints and the training data are not in this repo; use `scripts/download_kaggle_dataset.py` and the training scripts to reproduce them.


A signature verification demo built on a Siamese CNN. It has a Streamlit app for interactive verification (draw or upload two signatures), a FastAPI backend, and template encryption. It is a student project with a small trained checkpoint, not a production system and not a full evaluation.

**Live demo (free Streamlit hosting, may need a click to wake up):** https://signature-forgery-check.streamlit.app/

> Longer guides and older reports live in [`docs/`](docs/README.md). Their numbers are not backed by an evaluation here.

## 🌟 Features

- **Writer-Independent Verification**: Uses a Siamese CNN that compares two signatures
- **Interactive Frontend**: Streamlit app with signature drawing and upload capabilities
- **REST API**: FastAPI server with verification and enrollment endpoints
- **Security**: Template encryption with Fernet and AES-GCM
- **Docker Support**: Complete containerization with multi-stage builds
- **Tests**: pytest unit tests (see `tests/`), including template encryption
- **Synthetic Data**: Built-in dataset generator for immediate testing
- **Monitoring**: Optional Prometheus and Grafana integration

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Dataset Setup](#-dataset-setup)
- [Training](#-training)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Security](#-security)
- [Docker Deployment](#-docker-deployment)
- [Testing](#-testing)
- [Architecture](#-architecture)
- [Contributing](#-contributing)
- [License](#-license)

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (optional, for faster training)
- Docker (optional, for containerized deployment)

### 1. Clone and Setup

```bash
# Clone the repository
git clone <repository-url>
cd signature-verification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset

```bash
# Generate synthetic dataset for immediate testing
python src/data/synthetic_generator.py --num_writers 50 --signatures_per_writer 15
```

### 3. Train Model

```bash
# Train on CPU
python src/training/train.py --data_dir training_data/signatures --num_epochs 50 --device cpu

# Train on GPU (if available)
python src/training/train.py --data_dir training_data/signatures --num_epochs 50 --device cuda
```

### 4. Run Applications

```bash
# Start Streamlit frontend
streamlit run streamlit_app.py

# Start FastAPI server (in another terminal)
python api_server.py --host 0.0.0.0 --port 8000
```

## 📦 Installation

### System Requirements

- **Python**: 3.9 or higher
- **Memory**: 8GB RAM minimum, 16GB recommended
- **Storage**: 2GB free space
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)

### Detailed Installation

1. **Clone Repository**
   ```bash
   git clone <repository-url>
   cd signature-verification
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}')"
   python -c "import streamlit; print('Streamlit installed')"
   python -c "import fastapi; print('FastAPI installed')"
   ```

## 📊 Dataset Setup

### Option 1: Synthetic Dataset (Recommended for Testing)

```bash
# Generate synthetic dataset
python src/data/synthetic_generator.py \
    --output_dir training_data/signatures \
    --num_writers 100 \
    --signatures_per_writer 20 \
    --forgeries_per_writer 15
```

### Option 2: Kaggle Dataset

1. **Install Kaggle CLI**
   ```bash
   pip install kaggle
   ```

2. **Setup Kaggle Credentials**
   - Go to [Kaggle Account](https://www.kaggle.com/account)
   - Create API token (downloads `kaggle.json`)
   - Place in `~/.kaggle/kaggle.json`
   - Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

3. **Download Dataset**
   ```bash
   python scripts/download_kaggle_dataset.py --dataset signature-verification-dataset
   ```

### Option 3: Custom Dataset

Organize your signature images in the following structure:

```
training_data/signatures/
├── full_org/          # Genuine signatures
│   ├── genuine_001_001.png
│   ├── genuine_001_002.png
│   └── ...
└── full_forg/         # Forgery signatures
    ├── forgeries_001_001.png
    ├── forgeries_001_002.png
    └── ...
```

## 🎯 Training

### Basic Training

```bash
# CPU training
python src/training/train.py \
    --data_dir training_data/signatures \
    --batch_size 32 \
    --num_epochs 100 \
    --learning_rate 0.001 \
    --device cpu

# GPU training
python src/training/train.py \
    --data_dir training_data/signatures \
    --batch_size 64 \
    --num_epochs 100 \
    --learning_rate 0.001 \
    --device cuda
```

### Advanced Training Options

```bash
python src/training/train.py \
    --data_dir training_data/signatures \
    --batch_size 32 \
    --num_epochs 200 \
    --learning_rate 0.001 \
    --weight_decay 1e-4 \
    --embedding_dim 256 \
    --margin 2.0 \
    --save_dir checkpoints \
    --log_dir logs \
    --num_workers 4
```

### Resume Training

```bash
python src/training/train.py \
    --resume checkpoints/latest_checkpoint.pth \
    --data_dir training_data/signatures
```

### Monitor Training

```bash
# View TensorBoard logs
tensorboard --logdir logs

# View training progress
tail -f logs/training.log
```

## 🖥️ Usage

### Streamlit Frontend

1. **Start the Application**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **Access the Interface**
   - Open browser to `http://localhost:8501`
   - Draw or upload signatures
   - Compare signatures for verification

3. **Features**
   - Interactive signature drawing
   - File upload support
   - Real-time verification
   - Model information display

### FastAPI Server

1. **Start the Server**
   ```bash
   python api_server.py --host 0.0.0.0 --port 8000
   ```

2. **Access API Documentation**
   - Swagger UI: `http://localhost:8000/docs`
   - ReDoc: `http://localhost:8000/redoc`

3. **Health Check**
   ```bash
   curl http://localhost:8000/health
   ```

## 📚 API Documentation

### Core Endpoints

#### Verify Signature
```bash
curl -X POST "http://localhost:8000/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "reference_image": "base64_encoded_image",
    "test_image": "base64_encoded_image",
    "threshold": 0.5
  }'
```

#### Upload Files for Verification
```bash
curl -X POST "http://localhost:8000/verify/file" \
  -F "reference_file=@reference.png" \
  -F "test_file=@test.png" \
  -F "threshold=0.5"
```

#### Create Encrypted Template
```bash
curl -X POST "http://localhost:8000/template/create" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_token" \
  -d '{
    "signature_image": "base64_encoded_image",
    "user_id": "user123"
  }'
```

#### Get Model Information
```bash
curl "http://localhost:8000/model/info"
```

### Response Format

```json
{
  "is_genuine": true,
  "similarity_score": 0.85,
  "confidence": 70.0,
  "threshold": 0.5,
  "processing_time": 0.123,
  "timestamp": "2023-01-01T12:00:00"
}
```

## 🔒 Security

### Template Encryption

The system uses dual-layer encryption for signature templates:

1. **Fernet Encryption**: Symmetric encryption for data at rest
2. **AES-GCM**: Additional authenticated encryption for transmission

### Key Management

```python
from src.security.encryption import create_template_encryption

# Create encrypted template
template_enc = create_template_encryption()
encrypted_template = template_enc.encrypt_template(template_data, user_id)

# Decrypt template
decrypted_template = template_enc.decrypt_template(encrypted_template, user_id)
```

### Key Rotation

```python
from src.security.encryption import KeyRotationManager

# Rotate encryption keys
rotation_manager = KeyRotationManager(encryption_manager)
rotation_manager.rotate_keys_securely("templates/", "backup/")
```

### Security Best Practices

1. **Environment Variables**: Store sensitive data in environment variables
2. **HTTPS**: Use HTTPS in production
3. **Authentication**: Implement proper authentication for API endpoints
4. **Input Validation**: Validate all input data
5. **Rate Limiting**: Implement rate limiting for API endpoints

## 🐳 Docker Deployment

### Quick Start with Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Run specific services
docker-compose up api frontend

# Run with GPU support
docker-compose --profile gpu up --build
```

### Individual Docker Commands

```bash
# Build image
docker build -t signature-verification .

# Run API server
docker run -p 8000:8000 signature-verification

# Run Streamlit frontend
docker run -p 8501:8501 signature-verification python streamlit_app.py

# Run with GPU
docker run --gpus all -p 8000:8000 signature-verification
```

### Production Deployment

```bash
# Build production image
docker build --target production -t signature-verification:prod .

# Run with monitoring
docker-compose --profile monitoring up -d

# Run with database
docker-compose --profile database up -d
```

### Environment Configuration

Create `.env` file:

```env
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
JWT_SECRET_KEY=your-secret-key

# Database (optional)
DATABASE_URL=postgresql://user:password@postgres:5432/signature_verification

# Redis (optional)
REDIS_URL=redis://redis:6379
```

## 🧪 Testing

### Run All Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_models.py

# Run with verbose output
pytest -v
```

### Test Categories

```bash
# Unit tests only
pytest -m unit

# Integration tests only
pytest -m integration

# Skip slow tests
pytest -m "not slow"
```

### Test Individual Components

```bash
# Test model
python -m pytest tests/test_models.py -v

# Test preprocessing
python -m pytest tests/test_preprocessing.py -v

# Test encryption
python -m pytest tests/test_encryption.py -v

# Test metrics
python -m pytest tests/test_metrics.py -v
```

### Performance Testing

```bash
# Load test API
python scripts/load_test.py --endpoint http://localhost:8000/verify

# Benchmark model inference
python scripts/benchmark.py --model checkpoints/best_checkpoint.pth
```

## 🏗️ Architecture

### System Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   FastAPI       │    │   Siamese CNN   │
│   Frontend      │◄──►│   Backend       │◄──►│   Model         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Signature     │    │   Template      │    │   Training      │
│   Drawing       │    │   Encryption    │    │   Pipeline      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Model Architecture

```
Input Images (224x224x3)
         │
         ▼
┌─────────────────┐
│ Feature         │
│ Extractor       │
│ (Conv + BN +    │
│  ReLU + Pool)   │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Embedding       │
│ Network         │
│ (FC + BN +      │
│  ReLU + Drop)   │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Similarity      │
│ Calculation     │
│ (Euclidean      │
│  Distance)      │
└─────────────────┘
```

### Data Flow

1. **Training**: Writer-independent splits → Data augmentation → Siamese CNN → Contrastive loss
2. **Inference**: Signature pair → Preprocessing → Model forward → Similarity score
3. **Verification**: Similarity score → Threshold comparison → Genuine/Forgery decision

## 📈 Performance

### Model Performance

There is **no measured accuracy or EER for this project yet.** The only calibration is the default threshold of 0.30, set from one genuine/forgery pair from one writer (see the status note at the top). A real evaluation on a public signature dataset (for example CEDAR) is planned but not done, so no accuracy, EER, speed or size figure is claimed here.

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8GB | 16GB+ |
| GPU | None | NVIDIA RTX 3060+ |
| Storage | 2GB | 10GB+ |

## 🔧 Configuration

### Model Configuration

```python
# src/config/model_config.py
MODEL_CONFIG = {
    "input_channels": 3,
    "embedding_dim": 128,
    "margin": 2.0,
    "learning_rate": 0.001,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "num_epochs": 100
}
```

### API Configuration

```python
# src/config/api_config.py
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "workers": 4,
    "timeout": 30,
    "max_request_size": 10 * 1024 * 1024  # 10MB
}
```

## 🚨 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size
   python src/training/train.py --batch_size 16
   
   # Use CPU
   python src/training/train.py --device cpu
   ```

2. **Import Errors**
   ```bash
   # Install missing dependencies
   pip install -r requirements.txt
   
   # Check Python path
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

3. **Model Loading Issues**
   ```bash
   # Check checkpoint file
   ls -la checkpoints/
   
   # Verify model architecture
   python -c "from src.models.siamese_cnn import SiameseCNN; print(SiameseCNN())"
   ```

4. **Streamlit Issues**
   ```bash
   # Clear Streamlit cache
   streamlit cache clear
   
   # Check port availability
   netstat -tulpn | grep 8501
   ```

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
python api_server.py --host 0.0.0.0 --port 8000

# Run with verbose output
python src/training/train.py --verbose
```

## 🤝 Contributing

### Development Setup

1. **Fork the repository**
2. **Create feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Install development dependencies**
   ```bash
   pip install -r requirements.txt
   pip install pytest black flake8
   ```
4. **Make changes and test**
   ```bash
   pytest
   black src/
   flake8 src/
   ```
5. **Submit pull request**

### Code Style

- Follow PEP 8
- Use type hints
- Write docstrings
- Add unit tests
- Update documentation

### Testing Guidelines

- Write tests for new features
- Test edge cases
- Use descriptive test names

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- Streamlit team for the web framework
- FastAPI team for the API framework
- OpenCV team for computer vision tools
- Albumentations team for data augmentation

## 📞 Support

- Open an issue on this repository.

## 🔄 Changelog

### Version 1.0.0
- Initial release
- Siamese CNN model
- Streamlit frontend
- FastAPI backend
- Template encryption
- Docker support
- Unit tests

---


