"""
FastAPI server for AI-Powered Signature Verification System.
Provides REST API endpoints for signature verification and template management.
"""

import os
import sys
import io
import base64
import json
import time
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime

import uvicorn
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import aiofiles

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.siamese_cnn import SiameseCNN
from src.models.model_factory import ModelFactory, load_model_from_checkpoint
from src.models.ensemble_model import EnsembleModel, create_ensemble_model
from src.data.preprocessing import SignaturePreprocessor
from src.security.encryption import create_template_encryption, TemplateEncryption
from src.utils.metrics import calculate_comprehensive_metrics


# Pydantic models
class VerificationRequest(BaseModel):
    """Request model for signature verification."""
    reference_image: str = Field(..., description="Base64 encoded reference signature image")
    test_image: str = Field(..., description="Base64 encoded test signature image")
    threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Similarity threshold")
    user_id: Optional[str] = Field(default=None, description="User identifier for logging")


class VerificationResponse(BaseModel):
    """Response model for signature verification."""
    is_genuine: bool = Field(..., description="Whether the signature is genuine")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Similarity score")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Confidence percentage")
    threshold: float = Field(..., description="Threshold used for decision")
    processing_time: float = Field(..., description="Processing time in seconds")
    timestamp: str = Field(..., description="Timestamp of verification")


class TemplateRequest(BaseModel):
    """Request model for template operations."""
    signature_image: str = Field(..., description="Base64 encoded signature image")
    user_id: str = Field(..., description="User identifier")
    template_name: Optional[str] = Field(default=None, description="Template name")


class TemplateResponse(BaseModel):
    """Response model for template operations."""
    template_id: str = Field(..., description="Template identifier")
    user_id: str = Field(..., description="User identifier")
    created_at: str = Field(..., description="Creation timestamp")
    encrypted: bool = Field(..., description="Whether template is encrypted")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Device being used")
    timestamp: str = Field(..., description="Current timestamp")


class SignatureVerificationAPI:
    """FastAPI application for signature verification."""
    
    def __init__(self, model_type: str = 'siamese_cnn', model_config: Optional[Dict] = None):
        """
        Initialize API server.
        
        Args:
            model_type: Type of model to use ('siamese_cnn', 'cnn_rnn', 'rnn_cnn')
            model_config: Optional configuration dictionary for model parameters
        """
        self.app = FastAPI(
            title="AI Signature Verification API",
            description=f"REST API for AI-powered signature verification using {ModelFactory.MODEL_TYPES.get(model_type, model_type)}",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # Initialize components
        self.model = None
        self.model_type = model_type
        self.model_config = model_config or {}
        self.preprocessor = None
        self.template_encryption = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Security
        self.security = HTTPBearer(auto_error=False)
        
        # Setup
        self._setup_middleware()
        self._setup_routes()
        self._initialize_components()
    
    def _setup_middleware(self):
        """Setup CORS and other middleware."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # Configure appropriately for production
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    def _setup_routes(self):
        """Setup API routes."""
        
        @self.app.get("/", response_model=Dict[str, str])
        async def root():
            """Root endpoint with API information."""
            return {
                "message": "AI Signature Verification API",
                "version": "1.0.0",
                "docs": "/docs",
                "health": "/health"
            }
        
        @self.app.get("/health", response_model=HealthResponse)
        async def health_check():
            """Health check endpoint."""
            return HealthResponse(
                status="healthy" if self.model is not None else "degraded",
                model_loaded=self.model is not None,
                device=self.device,
                timestamp=datetime.now().isoformat()
            )
        
        @self.app.post("/verify", response_model=VerificationResponse)
        async def verify_signature(request: VerificationRequest):
            """Verify signature similarity."""
            try:
                start_time = time.time()
                
                # Decode images
                ref_image = self._decode_base64_image(request.reference_image)
                test_image = self._decode_base64_image(request.test_image)
                
                # Preprocess images
                ref_tensor = self.preprocessor.preprocess_pil_image(ref_image, augment=False)
                test_tensor = self.preprocessor.preprocess_pil_image(test_image, augment=False)
                
                # Predict similarity
                similarity = self._predict_similarity(ref_tensor, test_tensor)
                
                # Determine result
                is_genuine = similarity >= request.threshold
                
                # Calculate proper confidence (0-100%)
                if similarity >= request.threshold:
                    # For genuine signatures, confidence based on how much above threshold
                    confidence = min(100, (similarity - request.threshold) / (1.0 - request.threshold) * 100)
                else:
                    # For forgeries, confidence based on how much below threshold
                    confidence = min(100, (request.threshold - similarity) / request.threshold * 100)
                
                processing_time = time.time() - start_time
                
                return VerificationResponse(
                    is_genuine=is_genuine,
                    similarity_score=similarity,
                    confidence=confidence,
                    threshold=request.threshold,
                    processing_time=processing_time,
                    timestamp=datetime.now().isoformat()
                )
                
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Verification failed: {str(e)}"
                )
        
        @self.app.post("/verify/file", response_model=VerificationResponse)
        async def verify_signature_files(
            reference_file: UploadFile = File(...),
            test_file: UploadFile = File(...),
            threshold: float = 0.5
        ):
            """Verify signature similarity using uploaded files."""
            try:
                start_time = time.time()
                
                # Validate file types
                if not self._is_valid_image_file(reference_file):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid reference file type. Please upload PNG, JPG, or JPEG."
                    )
                
                if not self._is_valid_image_file(test_file):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid test file type. Please upload PNG, JPG, or JPEG."
                    )
                
                # Read and process images
                ref_image = Image.open(io.BytesIO(await reference_file.read()))
                test_image = Image.open(io.BytesIO(await test_file.read()))
                
                # Preprocess images
                ref_tensor = self.preprocessor.preprocess_pil_image(ref_image, augment=False)
                test_tensor = self.preprocessor.preprocess_pil_image(test_image, augment=False)
                
                # Predict similarity
                similarity = self._predict_similarity(ref_tensor, test_tensor)
                
                # Determine result
                is_genuine = similarity >= threshold
                
                # Calculate proper confidence (0-100%)
                if similarity >= threshold:
                    # For genuine signatures, confidence based on how much above threshold
                    confidence = min(100, (similarity - threshold) / (1.0 - threshold) * 100)
                else:
                    # For forgeries, confidence based on how much below threshold
                    confidence = min(100, (threshold - similarity) / threshold * 100)
                
                processing_time = time.time() - start_time
                
                return VerificationResponse(
                    is_genuine=is_genuine,
                    similarity_score=similarity,
                    confidence=confidence,
                    threshold=threshold,
                    processing_time=processing_time,
                    timestamp=datetime.now().isoformat()
                )
                
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Verification failed: {str(e)}"
                )
        
        @self.app.post("/template/create", response_model=TemplateResponse)
        async def create_template(
            request: TemplateRequest,
            credentials: HTTPAuthorizationCredentials = Depends(self.security)
        ):
            """Create encrypted signature template."""
            try:
                # Decode image
                signature_image = self._decode_base64_image(request.signature_image)
                
                # Preprocess image
                signature_tensor = self.preprocessor.preprocess_pil_image(signature_image, augment=False)
                
                # Create template data
                template_data = {
                    "signature_embedding": signature_tensor.tolist(),
                    "image_metadata": {
                        "width": signature_image.width,
                        "height": signature_image.height,
                        "mode": signature_image.mode
                    },
                    "created_at": datetime.now().isoformat()
                }
                
                # Encrypt template
                encrypted_template = self.template_encryption.encrypt_template(
                    template_data, request.user_id
                )
                
                # Save template
                template_id = f"template_{request.user_id}_{int(time.time())}"
                template_path = Path("templates") / f"{template_id}.enc"
                template_path.parent.mkdir(exist_ok=True)
                
                async with aiofiles.open(template_path, 'wb') as f:
                    await f.write(json.dumps(encrypted_template).encode('utf-8'))
                
                return TemplateResponse(
                    template_id=template_id,
                    user_id=request.user_id,
                    created_at=datetime.now().isoformat(),
                    encrypted=True
                )
                
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Template creation failed: {str(e)}"
                )
        
        @self.app.get("/template/{template_id}")
        async def get_template(
            template_id: str,
            user_id: str,
            credentials: HTTPAuthorizationCredentials = Depends(self.security)
        ):
            """Retrieve and decrypt signature template."""
            try:
                template_path = Path("templates") / f"{template_id}.enc"
                
                if not template_path.exists():
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Template not found"
                    )
                
                # Read encrypted template
                async with aiofiles.open(template_path, 'rb') as f:
                    encrypted_data = await f.read()
                
                encrypted_template = json.loads(encrypted_data.decode('utf-8'))
                
                # Verify integrity
                if not self.template_encryption.verify_template_integrity(encrypted_template, user_id):
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Template integrity verification failed"
                    )
                
                # Decrypt template
                template_data = self.template_encryption.decrypt_template(encrypted_template, user_id)
                
                return {
                    "template_id": template_id,
                    "user_id": user_id,
                    "template_data": template_data,
                    "retrieved_at": datetime.now().isoformat()
                }
                
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Template retrieval failed: {str(e)}"
                )
        
        @self.app.delete("/template/{template_id}")
        async def delete_template(
            template_id: str,
            user_id: str,
            credentials: HTTPAuthorizationCredentials = Depends(self.security)
        ):
            """Delete signature template."""
            try:
                template_path = Path("templates") / f"{template_id}.enc"
                
                if not template_path.exists():
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Template not found"
                    )
                
                # Verify ownership (basic check)
                async with aiofiles.open(template_path, 'rb') as f:
                    encrypted_data = await f.read()
                
                encrypted_template = json.loads(encrypted_data.decode('utf-8'))
                
                if encrypted_template.get('user_id') != user_id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Access denied"
                    )
                
                # Delete template
                template_path.unlink()
                
                return {
                    "message": "Template deleted successfully",
                    "template_id": template_id,
                    "deleted_at": datetime.now().isoformat()
                }
                
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Template deletion failed: {str(e)}"
                )
        
        @self.app.get("/templates")
        async def list_templates(
            user_id: str,
            credentials: HTTPAuthorizationCredentials = Depends(self.security)
        ):
            """List user's templates."""
            try:
                templates_dir = Path("templates")
                if not templates_dir.exists():
                    return {"templates": []}
                
                user_templates = []
                
                for template_file in templates_dir.glob("*.enc"):
                    try:
                        async with aiofiles.open(template_file, 'rb') as f:
                            encrypted_data = await f.read()
                        
                        encrypted_template = json.loads(encrypted_data.decode('utf-8'))
                        
                        if encrypted_template.get('user_id') == user_id:
                            user_templates.append({
                                "template_id": template_file.stem,
                                "created_at": encrypted_template.get('created_at'),
                                "encrypted": True
                            })
                    
                    except Exception:
                        continue  # Skip corrupted files
                
                return {
                    "user_id": user_id,
                    "templates": user_templates,
                    "count": len(user_templates)
                }
                
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Template listing failed: {str(e)}"
                )
        
        @self.app.get("/model/info")
        async def get_model_info():
            """Get model information."""
            if self.model is None:
                return {
                    "model_loaded": False,
                    "message": "No model loaded",
                    "available_models": ModelFactory.list_available_models()
                }
            
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            model_class_name = self.model.__class__.__name__
            model_info = ModelFactory.get_model_info(self.model_type)
            
            return {
                "model_loaded": True,
                "model_type": self.model_type,
                "model_class": model_class_name,
                "model_description": model_info['description'],
                "device": self.device,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "model_size_mb": total_params * 4 / 1024 / 1024,
                "embedding_dim": self.model.embedding_dim,
                "available_models": ModelFactory.list_available_models()
            }
        
        @self.app.get("/models/available")
        async def list_available_models():
            """List all available model types."""
            models = {}
            for model_type in ModelFactory.MODEL_TYPES.keys():
                models[model_type] = ModelFactory.get_model_info(model_type)
            return models
    
    def _initialize_components(self):
        """Initialize model and other components."""
        try:
            # Initialize preprocessor
            self.preprocessor = SignaturePreprocessor(target_size=(224, 224))
            
            # Initialize template encryption
            self.template_encryption = create_template_encryption()
            
            # Try to load model
            checkpoint_path = "checkpoints/best_checkpoint.pth"
            if Path(checkpoint_path).exists():
                self._load_model(checkpoint_path)
            else:
                print("Warning: No trained model found. Running in demo mode.")
                
        except Exception as e:
            print(f"Error initializing components: {e}")
    
    def _load_model(self, checkpoint_path: str):
        """Load trained model from checkpoint with PyTorch 2.6 safety handling."""
        try:
            # Use ModelFactory to load model (handles different model types)
            self.model = load_model_from_checkpoint(
                checkpoint_path=checkpoint_path,
                model_type=self.model_type,
                device=self.device,
                input_channels=3,
                embedding_dim=128,
                **self.model_config
            )
            print(f"{self.model_type.upper()} model loaded successfully from {checkpoint_path}")

        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"Attempting fallback to default SiameseCNN...")
            try:
                # Fallback to original loading method for backward compatibility
                import numpy as _np
                try:
                    from torch.serialization import add_safe_globals as _add_safe_globals
                    scalar_type = getattr(_np, 'scalar', None)
                    if scalar_type is None:
                        from numpy.core.multiarray import scalar as _np_scalar  # type: ignore
                        scalar_type = _np_scalar
                    _add_safe_globals([scalar_type])
                except Exception:
                    pass
            except Exception:
                pass

            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            except (TypeError, Exception):
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)  # type: ignore

            embedding_dim = 128
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                try:
                    embedding_dim = checkpoint['config'].get('embedding_dim', 128)
                except Exception:
                    pass

            # Fallback: Create default SiameseCNN
            self.model = SiameseCNN(input_channels=3, embedding_dim=embedding_dim)
            state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            print(f"Fallback: SiameseCNN model loaded from {checkpoint_path}")
    
    def _decode_base64_image(self, base64_string: str) -> Image.Image:
        """Decode base64 string to PIL Image."""
        try:
            # Remove data URL prefix if present
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            # Decode base64
            image_data = base64.b64decode(base64_string)
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return image
            
        except Exception as e:
            raise ValueError(f"Invalid base64 image data: {str(e)}")
    
    def _is_valid_image_file(self, file: UploadFile) -> bool:
        """Check if uploaded file is a valid image."""
        valid_types = ['image/png', 'image/jpeg', 'image/jpg']
        return file.content_type in valid_types
    
    def _predict_similarity(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """Predict similarity between two signature images."""
        if self.model is None:
            # Demo mode - return random similarity
            return np.random.uniform(0.3, 0.9)
        
        try:
            with torch.no_grad():
                img1 = img1.unsqueeze(0).to(self.device)
                img2 = img2.unsqueeze(0).to(self.device)
                
                _, _, similarity = self.model(img1, img2)
                return similarity.cpu().item()
                
        except Exception as e:
            raise RuntimeError(f"Prediction failed: {str(e)}")
    
    def run(self, host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
        """Run the FastAPI server."""
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )


def main():
    """Main function to run the API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run AI Signature Verification API')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload for development')
    parser.add_argument('--model-type', type=str, default='siamese_cnn', 
                       choices=['siamese_cnn', 'fast_cnn', 'rnn', 'cnn_rnn', 'rnn_cnn'],
                       help='Type of model to use (default: siamese_cnn)')
    parser.add_argument('--rnn-hidden-dim', type=int, default=256, 
                       help='RNN hidden dimension for hybrid models (default: 256)')
    parser.add_argument('--rnn-layers', type=int, default=2,
                       help='Number of RNN layers for hybrid models (default: 2)')
    parser.add_argument('--rnn-type', type=str, default='LSTM', choices=['LSTM', 'GRU'],
                       help='Type of RNN for hybrid models (default: LSTM)')
    
    args = parser.parse_args()
    
    # Prepare model configuration
    model_config = {}
    if args.model_type in ['cnn_rnn', 'rnn_cnn']:
        model_config = {
            'rnn_hidden_dim': args.rnn_hidden_dim,
            'rnn_layers': args.rnn_layers,
            'rnn_type': args.rnn_type
        }
    
    # Create and run API
    api = SignatureVerificationAPI(model_type=args.model_type, model_config=model_config)
    
    print(f"Starting AI Signature Verification API on {args.host}:{args.port}")
    print(f"Model type: {args.model_type}")
    print(f"API documentation available at: http://{args.host}:{args.port}/docs")
    
    api.run(host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
