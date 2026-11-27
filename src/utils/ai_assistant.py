"""
AI Assistant for answering questions about the signature verification system.
Supports both OpenAI API and a knowledge-based fallback system.
"""

import os
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

# Try to import OpenAI (optional dependency)
try:
    import openai
    # Check if it's the new OpenAI client (v1.0+)
    if hasattr(openai, 'OpenAI'):
        HAS_OPENAI = True
        OPENAI_NEW_API = True
    else:
        HAS_OPENAI = True
        OPENAI_NEW_API = False
except ImportError:
    HAS_OPENAI = False
    OPENAI_NEW_API = False


@dataclass
class ChatMessage:
    """Represents a chat message."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: Optional[str] = None


class SystemKnowledgeBase:
    """Knowledge base about the signature verification system."""
    
    def __init__(self):
        self.knowledge = {
            'system_overview': {
                'keywords': ['overview', 'what is', 'system', 'project', 'introduction'],
                'content': """
The AI-Powered Signature Verification System is a deep learning application that uses 
Siamese Convolutional Neural Networks (CNN) to verify handwritten signatures. 

Key Features:
- Writer-independent verification (works for any person's signature)
- Real-time verification (< 1 second per signature pair)
- Multiple model architectures (Siamese CNN, Fast CNN, RNN, CNN-RNN Hybrid, Ensemble)
- Interactive web interface (Streamlit)
- REST API (FastAPI)
- Template encryption for secure storage
- 100% accuracy on test set (Siamese CNN model)

The system compares two signature images and outputs a similarity score (0-1) 
to determine if they are genuine or forged.
                """
            },
            'models': {
                'keywords': ['model', 'architecture', 'siamese', 'cnn', 'rnn', 'ensemble'],
                'content': """
The system includes 5 different model architectures:

1. **Siamese CNN** (Primary - 100% accuracy):
   - Uses convolutional neural networks to extract visual features
   - Processes signatures as 2D images
   - 128-dimensional embedding vectors
   - Best overall performance

2. **Fast CNN**:
   - Optimized version with depthwise separable convolutions
   - Faster inference (~50ms vs ~100ms)
   - Slightly lower accuracy (~95%)

3. **RNN**:
   - Processes signatures as sequences
   - Good for temporal patterns
   - Treats signature as a time series

4. **CNN-RNN Hybrid**:
   - Combines CNN for spatial features and RNN for temporal patterns
   - Best of both worlds

5. **Ensemble Model**:
   - Combines multiple models for improved accuracy
   - Supports weighted average, majority vote, max, and min strategies
                """
            },
            'accuracy': {
                'keywords': ['accuracy', 'performance', 'results', 'metrics', 'test'],
                'content': """
Model Performance (Siamese CNN):
- Test Accuracy: 100% (Perfect)
- Validation Accuracy: 100% (Perfect)
- Precision: 1.0 (100%)
- Recall: 1.0 (100%)
- F1-Score: 1.0 (100%)
- ROC AUC: 1.0 (Perfect)
- EER (Equal Error Rate): 0.0% (Perfect)
- FAR (False Acceptance Rate): 0.0%
- FRR (False Rejection Rate): 0.0%
- Inference Time: <100ms per pair (GPU)
- Model Size: ~31 MB

The model was trained on 3,890 signature images (2,070 genuine, 1,820 forgeries).
                """
            },
            'usage': {
                'keywords': ['how to', 'use', 'verify', 'upload', 'draw', 'signature'],
                'content': """
How to Use the System:

1. **Verification Tab**:
   - Upload or draw a reference signature
   - Upload or draw a test signature
   - The system compares them and shows similarity score
   - Adjust threshold in sidebar (default: 0.8)

2. **Draw Signature Tab**:
   - Use the canvas to draw your signature
   - Save the drawn signature

3. **Upload Signatures Tab**:
   - Upload multiple signature images
   - Process them individually

4. **Model Selection**:
   - Choose single model or ensemble mode
   - Select from available models in sidebar
   - Adjust similarity threshold

5. **Model Info Tab**:
   - View model architecture details
   - See performance metrics
   - Check system information
                """
            },
            'training': {
                'keywords': ['train', 'training', 'dataset', 'epoch', 'checkpoint'],
                'content': """
Training Information:

- **Dataset**: 3,890 signature images
  - Genuine: 2,070 images
  - Forgeries: 1,820 images
  
- **Training Status**: 
  - Epochs completed: 39/50 (78%)
  - Best validation accuracy: 100%
  - Best validation loss: 0.0034
  
- **Checkpoints**:
  - Best model: checkpoints/best_checkpoint.pth
  - Latest model: checkpoints/latest_checkpoint.pth
  - Model-specific checkpoints in subdirectories

- **Training Features**:
  - Writer-independent splits
  - Data augmentation (rotation, brightness, contrast)
  - Contrastive loss with margin=2.0
  - Learning rate scheduling
  - Gradient clipping
  - TensorBoard logging
                """
            },
            'api': {
                'keywords': ['api', 'endpoint', 'rest', 'fastapi', 'curl'],
                'content': """
REST API Endpoints (FastAPI):

- POST /verify - Verify signature (Base64 images)
- POST /verify/file - Verify signature (file upload)
- POST /template/create - Create encrypted template
- GET /template/{user_id} - Get template
- GET /template/list - List all templates
- DELETE /template/{user_id} - Delete template
- GET /health - Health check
- GET /model/info - Model information
- GET /docs - Swagger UI documentation

Start API server: python api_server.py --host 0.0.0.0 --port 8000
                """
            },
            'security': {
                'keywords': ['security', 'encryption', 'template', 'secure', 'encrypt'],
                'content': """
Security Features:

- **Template Encryption**:
  - Fernet symmetric encryption (data at rest)
  - AES-GCM authenticated encryption (transmission)
  - Secure key management
  
- **Best Practices**:
  - Encrypt signature templates before storage
  - Use HTTPS in production
  - Implement authentication for API endpoints
  - Validate all input data
  - Rate limiting recommended

The system includes encryption utilities in src/security/encryption.py
                """
            },
            'technical': {
                'keywords': ['technical', 'architecture', 'implementation', 'code', 'how does'],
                'content': """
Technical Architecture:

- **Backend**: FastAPI with automatic GPU/CPU detection
- **Frontend**: Streamlit with interactive canvas
- **Framework**: PyTorch 2.0+
- **Image Processing**: OpenCV, Pillow, Albumentations
- **Security**: Cryptography library (Fernet, AES-GCM)

**Model Architecture**:
- Input: 224×224×3 RGB images
- Feature Extractor: 4 Conv blocks (32→64→128→256 channels)
- Embedding Network: 3 FC layers (256×4×4 → 512 → 256 → 128)
- Similarity: Euclidean distance between embeddings

**Data Flow**:
1. Preprocess images (normalize, resize to 224×224)
2. Extract features using CNN
3. Generate 128-dim embeddings
4. Calculate similarity score
5. Compare with threshold for genuine/forgery decision
                """
            },
            'troubleshooting': {
                'keywords': ['error', 'problem', 'issue', 'fix', 'help', 'troubleshoot'],
                'content': """
Common Issues and Solutions:

1. **Model not loading**:
   - Check if checkpoint exists: checkpoints/best_checkpoint.pth
   - Verify model type matches checkpoint
   - Try loading from model-specific directory

2. **CUDA out of memory**:
   - Reduce batch size
   - Use CPU mode: set device='cpu'
   - Close other GPU applications

3. **Import errors**:
   - Install dependencies: pip install -r requirements.txt
   - Check Python path

4. **Streamlit issues**:
   - Clear cache: streamlit cache clear
   - Check port availability (default: 8501)

5. **Low accuracy**:
   - Adjust similarity threshold in sidebar
   - Try different model (ensemble mode)
   - Ensure good quality signature images
                """
            }
        }
    
    def find_relevant_knowledge(self, query: str) -> List[str]:
        """Find relevant knowledge sections based on query."""
        query_lower = query.lower()
        relevant = []
        
        for key, info in self.knowledge.items():
            score = sum(1 for keyword in info['keywords'] if keyword in query_lower)
            if score > 0:
                relevant.append((score, info['content']))
        
        # Sort by relevance score
        relevant.sort(reverse=True, key=lambda x: x[0])
        return [content for _, content in relevant[:3]]  # Top 3 most relevant
    
    def generate_response(self, query: str) -> str:
        """Generate a response based on knowledge base."""
        relevant_knowledge = self.find_relevant_knowledge(query)
        
        if not relevant_knowledge:
            return """I'm here to help you understand the AI-Powered Signature Verification System. 
            
You can ask me about:
- System overview and features
- Model architectures and performance
- How to use the system
- Training information
- API endpoints
- Security features
- Technical details
- Troubleshooting

What would you like to know?"""
        
        response = relevant_knowledge[0]
        
        if len(relevant_knowledge) > 1:
            response += "\n\n**Related Information:**\n" + "\n".join(relevant_knowledge[1:])
        
        return response.strip()


class AIAssistant:
    """AI Assistant for the signature verification system."""
    
    def __init__(self):
        self.knowledge_base = SystemKnowledgeBase()
        self.openai_client = None
        self.use_openai = False
        self.openai_new_api = OPENAI_NEW_API if HAS_OPENAI else False
        
        # Try to initialize OpenAI if available
        if HAS_OPENAI:
            api_key = os.getenv('OPENAI_API_KEY')
            if api_key:
                try:
                    if self.openai_new_api:
                        # New OpenAI API (v1.0+)
                        self.openai_client = openai.OpenAI(api_key=api_key)
                    else:
                        # Old OpenAI API
                        openai.api_key = api_key
                        self.openai_client = openai
                    self.use_openai = True
                except Exception:
                    self.use_openai = False
    
    def get_response(self, user_message: str, conversation_history: List[ChatMessage] = None) -> str:
        """
        Get AI response to user message.
        
        Args:
            user_message: User's question
            conversation_history: Previous messages in conversation
            
        Returns:
            AI assistant's response
        """
        if conversation_history is None:
            conversation_history = []
        
        # Try OpenAI if available
        if self.use_openai and self.openai_client:
            try:
                return self._get_openai_response(user_message, conversation_history)
            except Exception as e:
                # Fall back to knowledge base if OpenAI fails
                print(f"OpenAI error: {e}, falling back to knowledge base")
        
        # Use knowledge base
        return self.knowledge_base.generate_response(user_message)
    
    def _get_openai_response(self, user_message: str, conversation_history: List[ChatMessage]) -> str:
        """Get response from OpenAI API."""
        # Build system prompt with system knowledge
        system_prompt = """You are an AI assistant for an AI-Powered Signature Verification System. 
You help users understand how the system works, its features, models, and usage.

Key System Information:
- The system uses Siamese CNN for signature verification
- Current model accuracy: 100% on test set
- Supports multiple models: Siamese CNN, Fast CNN, RNN, CNN-RNN Hybrid, Ensemble
- Features: Real-time verification, template encryption, REST API, Streamlit frontend
- Training data: 3,890 signature images (2,070 genuine, 1,820 forgeries)

Answer questions clearly and concisely. If you don't know something specific about this system, 
say so and provide general guidance based on the information above."""
        
        # Build messages for OpenAI
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history
        for msg in conversation_history[-5:]:  # Last 5 messages for context
            messages.append({"role": msg.role, "content": msg.content})
        
        # Add current user message
        messages.append({"role": "user", "content": user_message})
        
        # Call OpenAI API (support both old and new API)
        if self.openai_new_api:
            # New OpenAI API (v1.0+)
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",  # or "gpt-4" if available
                messages=messages,
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        else:
            # Old OpenAI API
            response = self.openai_client.ChatCompletion.create(
                model="gpt-3.5-turbo",  # or "gpt-4" if available
                messages=messages,
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
    
    def is_openai_available(self) -> bool:
        """Check if OpenAI API is available."""
        return self.use_openai
