"""
Quick verification script to ensure all 5 models work correctly with 3-channel input.
Run this before training to catch any issues early.
"""

import torch
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 80)
print("Verifying All 5 Models")
print("=" * 80)

# Test parameters
BATCH_SIZE = 4
EMBEDDING_DIM = 128
INPUT_CHANNELS = 3
IMAGE_SIZE = (224, 224)

# Create dummy input
x1 = torch.randn(BATCH_SIZE, INPUT_CHANNELS, IMAGE_SIZE[0], IMAGE_SIZE[1])
x2 = torch.randn(BATCH_SIZE, INPUT_CHANNELS, IMAGE_SIZE[0], IMAGE_SIZE[1])

print(f"\nTest Input Shape: {x1.shape}")
print(f"Expected: (batch={BATCH_SIZE}, channels={INPUT_CHANNELS}, height={IMAGE_SIZE[0]}, width={IMAGE_SIZE[1]})")

models_to_test = []

try:
    from src.models.siamese_cnn import create_model as create_siamese_cnn
    models_to_test.append(('Siamese CNN', lambda: create_siamese_cnn(input_channels=INPUT_CHANNELS, embedding_dim=EMBEDDING_DIM)))
    print("[OK] Siamese CNN import successful")
except Exception as e:
    print(f"[FAIL] Siamese CNN import failed: {e}")

try:
    from src.models.fast_cnn import create_fast_cnn
    models_to_test.append(('Fast CNN', lambda: create_fast_cnn(input_channels=INPUT_CHANNELS, embedding_dim=EMBEDDING_DIM)))
    print("[OK] Fast CNN import successful")
except Exception as e:
    print(f"[FAIL] Fast CNN import failed: {e}")

try:
    from src.models.rnn_model import create_rnn_model
    models_to_test.append(('RNN (LSTM)', lambda: create_rnn_model(
        input_size=INPUT_CHANNELS,
        hidden_size=256,
        num_layers=2,
        embedding_dim=EMBEDDING_DIM,
        rnn_type='LSTM',
        bidirectional=True
    )))
    print("[OK] RNN Model import successful")
except Exception as e:
    print(f"[FAIL] RNN Model import failed: {e}")

try:
    from src.models.cnn_rnn_hybrid import create_cnn_rnn_model
    models_to_test.append(('CNN-RNN Hybrid', lambda: create_cnn_rnn_model(
        input_channels=INPUT_CHANNELS,
        embedding_dim=EMBEDDING_DIM,
        rnn_hidden_dim=256,
        rnn_layers=2,
        rnn_type='LSTM'
    )))
    print("[OK] CNN-RNN Hybrid import successful")
except Exception as e:
    print(f"[FAIL] CNN-RNN Hybrid import failed: {e}")

try:
    from src.models.cnn_rnn_hybrid import create_rnn_cnn_model
    models_to_test.append(('RNN-CNN Hybrid', lambda: create_rnn_cnn_model(
        input_channels=INPUT_CHANNELS,
        embedding_dim=EMBEDDING_DIM,
        rnn_hidden_dim=128,
        rnn_layers=2,
        rnn_type='LSTM'
    )))
    print("[OK] RNN-CNN Hybrid import successful")
except Exception as e:
    print(f"[FAIL] RNN-CNN Hybrid import failed: {e}")

print(f"\n{'=' * 80}")
print(f"Testing {len(models_to_test)} models...")
print(f"{'=' * 80}\n")

all_passed = True

for model_name, create_func in models_to_test:
    try:
        print(f"Testing {model_name}...")
        
        # Create model
        model = create_func()
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  [OK] Model created: {param_count:,} parameters")
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            emb1, emb2, similarity = model(x1, x2)
        
        # Verify output shapes
        assert emb1.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Expected embedding shape ({BATCH_SIZE}, {EMBEDDING_DIM}), got {emb1.shape}"
        assert emb2.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Expected embedding shape ({BATCH_SIZE}, {EMBEDDING_DIM}), got {emb2.shape}"
        assert similarity.shape == (BATCH_SIZE,), f"Expected similarity shape ({BATCH_SIZE},), got {similarity.shape}"
        
        # Verify similarity values are in valid range
        assert torch.all(similarity >= 0) and torch.all(similarity <= 1), "Similarity values should be in [0, 1]"
        
        print(f"  [OK] Forward pass successful")
        print(f"    Embedding 1: {emb1.shape}, Embedding 2: {emb2.shape}, Similarity: {similarity.shape}")
        print(f"    Similarity range: [{similarity.min():.4f}, {similarity.max():.4f}]")
        print(f"  [PASS] {model_name} PASSED\n")
        
    except Exception as e:
        print(f"  [FAIL] {model_name} FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
        print()

print("=" * 80)
if all_passed:
    print("✅ ALL MODELS VERIFIED SUCCESSFULLY!")
    print("   All 5 models are ready for training.")
else:
    print("❌ SOME MODELS FAILED VERIFICATION")
    print("   Please fix the errors above before training.")
print("=" * 80)
