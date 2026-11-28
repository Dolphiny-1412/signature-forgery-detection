# AI Signature Verification Project Report

| Course Title | Student Name(s) | Section | Student ID(s) | Score |
|--------------|-----------------|---------|---------------|-------|
| Deep Learning | *Fill in names* | *Fill in section* | *Fill in IDs* | *Evaluator fills* |

---

## Section 1 – Problem Domain
Handwritten signatures remain a primary means of identity verification in legal, academic, and financial workflows. Manual inspection is slow, subjective, and vulnerable to forgery, especially when signatures vary naturally due to writing speed, pen type, or surface differences. The project addresses this by building an AI-assisted verification pipeline that ingests two signature images (reference and test) and outputs a similarity score with confidence. Core challenges include handling intra-class variability (same user writing differently), inter-class similarity (different users with similar strokes), and the need for fast, explainable decisions suitable for integrations such as electronic form validation or campus administrative systems.

## Section 2 – Project Summary
The solution is implemented as a FastAPI service (`api_server.py`) that exposes REST endpoints for verification, template management, and model inspection. A Siamese Convolutional Neural Network (CNN) generates embeddings for each signature and predicts similarity. The preprocessing stack standardizes input via `SignaturePreprocessor`, while a `TemplateEncryption` utility secures stored embeddings. Key features:

- `/verify` and `/verify/file`: accept Base64 or uploaded images, preprocess them to the CNN’s expected tensor shape, run inference, and return a decision plus confidence.
- `/template/*`: encrypts signature templates per user, allowing creation, retrieval (with integrity checks), listing, and deletion of encrypted artifacts on disk.
- `/health` and `/model/info`: operational telemetry for deployment readiness.

The system selects GPU automatically when available, attempts to load a checkpoint from `checkpoints/best_checkpoint.pth`, and falls back to a “demo mode” with randomized similarity scores if the trained model is absent.

## Section 3 – Source Code
```python
"""FastAPI server for AI-Powered Signature Verification System."""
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
    
    def __init__(self):
        self.app = FastAPI(
            title="AI Signature Verification API",
            description="REST API for AI-powered signature verification using Siamese CNN",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # Initialize components
        self.model = None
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
                    "message": "No model loaded"
                }
            
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            return {
                "model_loaded": True,
                "model_type": "SiameseCNN",
                "device": self.device,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "model_size_mb": total_params * 4 / 1024 / 1024,
                "embedding_dim": self.model.embedding_dim
            }
    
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
            # Prefer safe loading first (weights_only=True) and allowlist needed NumPy globals
            try:
                import numpy as _np
                try:
                    from torch.serialization import add_safe_globals as _add_safe_globals
                    # Allowlist NumPy scalar used in older checkpoints
                    scalar_type = getattr(_np, 'scalar', None)
                    if scalar_type is None:
                        # Fallback path used by the error message
                        from numpy.core.multiarray import scalar as _np_scalar  # type: ignore
                        scalar_type = _np_scalar
                    _add_safe_globals([scalar_type])
                except Exception:
                    # If PyTorch version doesn't expose add_safe_globals, proceed without it
                    pass
            except Exception:
                pass

            # Attempt safe load first
            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            except TypeError:
                # Older torch without weights_only kwarg
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
            except Exception as safe_err:
                # Fall back to explicit unsafe load only if local/trusted
                # print(
                #     "Safe checkpoint load failed; retrying with weights_only=False because the file is local."
                # )
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)  # type: ignore

            # Get model configuration
            embedding_dim = 128
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                try:
                    embedding_dim = checkpoint['config'].get('embedding_dim', 128)
                except Exception:
                    pass

            # Create and load model
            self.model = SiameseCNN(input_channels=3, embedding_dim=embedding_dim)
            state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

            print(f"Model loaded successfully from {checkpoint_path}")

        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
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
    
    args = parser.parse_args()
    
    # Create and run API
    api = SignatureVerificationAPI()
    
    print(f"Starting AI Signature Verification API on {args.host}:{args.port}")
    print(f"API documentation available at: http://{args.host}:{args.port}/docs")
    
    api.run(host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
```

## Section 4 – Visualization Snapshots
1. *API Docs Screenshot*: open `http://localhost:8000/docs`, capture the Swagger UI showing `/verify` and `/template/create` endpoints.
2. *Verification Response*: run a sample request (e.g., via Swagger or `curl`) and capture the JSON output with `is_genuine`, `similarity_score`, and `confidence`.
3. *Template Management*: capture a terminal or UI view showing template creation/listing to demonstrate encrypted file handling.
4. *Model Info*: screenshot of `/model/info` endpoint response indicating whether the Siamese CNN is loaded and on which device.

Insert the actual images in the PDF to replace these placeholders, ensuring captions describe what each figure demonstrates.

