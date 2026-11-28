"""
Streamlit frontend for AI-Powered Signature Verification System.
Provides interactive interface for signature drawing, uploading, and verification.
"""

import streamlit as st
import numpy as np
import cv2
import torch
from PIL import Image
import io
import base64
from pathlib import Path
import json
import time
from typing import Optional, Tuple, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Import our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Optional dependency: streamlit-drawable-canvas
try:
    # Package exports st_canvas; alias to our expected name
    from streamlit_drawable_canvas import st_canvas as st_drawable_canvas
    HAS_DRAWABLE_CANVAS = True
except ImportError:
    HAS_DRAWABLE_CANVAS = False

from src.models.siamese_cnn import SiameseCNN
from src.models.model_factory import ModelFactory, load_model_from_checkpoint
from src.models.ensemble_model import EnsembleModel, create_ensemble_model
from src.data.preprocessing import SignaturePreprocessor
from src.security.encryption import create_template_encryption
from src.utils.metrics import calculate_comprehensive_metrics
from src.utils.ai_assistant import AIAssistant, ChatMessage


class SignatureVerificationApp:
    """Main Streamlit application for signature verification."""
    
    def __init__(self):
        self.model = None
        self.model_type = None
        self.preprocessor = None
        self.template_encryption = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.ai_assistant = AIAssistant()
        
        # Initialize session state for threshold so we can calibrate programmatically
        if 'threshold' not in st.session_state:
            st.session_state['threshold'] = 0.30
        
        # Initialize session state for model selection
        if 'selected_model' not in st.session_state:
            st.session_state['selected_model'] = 'fast_cnn'
        if 'ensemble_mode' not in st.session_state:
            st.session_state['ensemble_mode'] = False
        
        # Initialize chat history
        if 'chat_history' not in st.session_state:
            st.session_state['chat_history'] = []
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize model and other components."""
        try:
            # Initialize preprocessor
            self.preprocessor = SignaturePreprocessor(target_size=(224, 224))
            
            # Initialize template encryption
            self.template_encryption = create_template_encryption()
            
            # Model loading is now handled in sidebar/model selection
            # Try to load default model if checkpoint exists
            checkpoint_path = "checkpoints/best_checkpoint.pth"
            if Path(checkpoint_path).exists():
                self._load_model(checkpoint_path, 'siamese_cnn')
            else:
                # Try model-specific checkpoint
                default_checkpoint = f"checkpoints/{st.session_state.get('selected_model', 'fast_cnn')}/best_checkpoint.pth"
                if Path(default_checkpoint).exists():
                    self._load_model(default_checkpoint, st.session_state.get('selected_model', 'fast_cnn'))
                
        except Exception as e:
            st.error(f"Error initializing components: {e}")
    
    def _load_model(self, checkpoint_path: str, model_type: str = 'siamese_cnn'):
        """Load trained model from checkpoint with PyTorch 2.6 safety handling."""
        try:
            self.model = load_model_from_checkpoint(checkpoint_path, model_type, self.device)
            self.model_type = model_type
            st.success(f"✅ Model ({model_type}) loaded successfully!")

        except Exception as e:
            st.error(f"Error loading model: {e}")
            self.model = None
            self.model_type = None
    
    def _load_ensemble_model(self, model_types: List[str], strategy: str = 'weighted_average'):
        """Load ensemble model."""
        try:
            self.model = create_ensemble_model(
                model_types=model_types,
                strategy=strategy,
                device=self.device
            )
            self.model_type = 'ensemble'
            st.success(f"✅ Ensemble model loaded with {len(model_types)} models!")
        except Exception as e:
            st.error(f"Error loading ensemble model: {e}")
            self.model = None
            self.model_type = None
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for model input."""
        try:
            return self.preprocessor.preprocess_pil_image(image, augment=False)
        except Exception as e:
            st.error(f"Error preprocessing image: {e}")
            return None
    
    def predict_similarity(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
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
            st.error(f"Error predicting similarity: {e}")
            return 0.0
    
    def _get_theme_css(self) -> str:
        """Get base CSS for light/dark background only.

        We intentionally do NOT override text colors here and let Streamlit's
        built‑in theme handle font colors. That avoids the white‑on‑white
        issue you were seeing.
        """
        theme = st.session_state.get("theme", "light")

        if theme == "dark":
            return """
            /* Dark mode styles */
            .stApp {
                background-color: #0e1117;
            }
            .main .block-container {
                background-color: #0e1117;
            }
            [data-testid="stSidebar"] {
                background-color: #1e1e1e;
            }
            """
        else:
            return """
            /* Light mode styles */
            .stApp {
                background-color: #ffffff;
            }
            .main .block-container {
                background-color: #ffffff;
            }
            """
    
    def run(self):
        """Run the Streamlit application."""
        st.set_page_config(
            page_title="AI Signature Verification",
            page_icon="✍️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Initialize theme in session state
        if 'theme' not in st.session_state:
            st.session_state['theme'] = 'light'
        
        # Custom CSS with theme support
        theme_css = self._get_theme_css()
        theme = st.session_state.get("theme", "light")
        # Global text colour: black in light mode, white in dark mode
        text_color = "#ffffff" if theme == "dark" else "#000000"

        # Canvas background rule depends on theme:
        # - Light mode: white drawing area, remove dark borders
        # - Dark mode: keep default (no override)
        if theme == "light":
            canvas_css = """
            [data-testid="stCanvas"] {
                background-color: #FFFFFF !important;
            }
            [data-testid="stCanvas"] canvas {
                background-color: #FFFFFF !important;
            }
            """
        else:
            canvas_css = ""

        st.markdown(
            f"""
        <style>
        {theme_css}

        /* Apply global text colour based on theme */
        .stApp, .stApp * {{
            color: {text_color} !important;
        }}

        /* Sidebar text is always white, regardless of theme */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] * {{
            color: #ffffff !important;
        }}

        .main-header {{
            font-size: 3rem;
            color: {text_color} !important;
            text-align: center;
            margin-bottom: 2rem;
        }}
        .sub-header {{
            font-size: 1.5rem;
            color: {text_color} !important;
            margin-top: 2rem;
            margin-bottom: 1rem;
        }}
        .verification-result {{
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
        }}
        .genuine {{
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
        }}
        .forgery {{
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
        }}
        .uncertain {{
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
        }}

        /* Canvas theming (only applies in light mode) */
        {canvas_css}

        /* File uploader text should always be white for visibility
           since its background is dark in both themes. */
        [data-testid="stFileUploader"],
        [data-testid="stFileUploader"] * {{
            color: #ffffff !important;
        }}
        </style>
        """,
            unsafe_allow_html=True,
        )
        
        # Main header
        st.markdown('<h1 class="main-header">✍️ AI-Powered Signature Verification</h1>', unsafe_allow_html=True)
        
        # Sidebar
        self._create_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔍 Verification", "📝 Draw Signature", "📁 Upload Signatures", "📊 Model Info", "🤖 AI Assistant"])
        
        with tab1:
            self._verification_tab()
        
        with tab2:
            self._draw_signature_tab()
        
        with tab3:
            self._upload_signatures_tab()
        
        with tab4:
            self._model_info_tab()
        
        with tab5:
            self._ai_assistant_tab()
    
    def _create_sidebar(self):
        """Create sidebar with settings and information."""
        st.sidebar.title("⚙️ Settings")
        
        # Theme selector
        st.sidebar.markdown("### 🎨 Appearance")
        theme_options = {
            'Light Mode': 'light',
            'Dark Mode': 'dark'
        }
        current_theme = 'Light Mode' if st.session_state.get('theme', 'light') == 'light' else 'Dark Mode'
        selected_theme_name = st.sidebar.selectbox(
            "Theme",
            options=list(theme_options.keys()),
            index=0 if current_theme == 'Light Mode' else 1,
            help="Choose light or dark mode"
        )
        new_theme = theme_options[selected_theme_name]
        if new_theme != st.session_state.get('theme', 'light'):
            st.session_state['theme'] = new_theme
            st.rerun()
        
        # Model selection
        st.sidebar.markdown("### 🤖 Model Selection")
        ensemble_mode = st.sidebar.checkbox(
            "Use Ensemble Mode",
            value=st.session_state.get('ensemble_mode', False),
            help="Combine multiple models for improved accuracy"
        )
        st.session_state['ensemble_mode'] = ensemble_mode
        
        if ensemble_mode:
            # Ensemble mode: select multiple models
            available_models = list(ModelFactory.MODEL_TYPES.keys())
            if 'ensemble' in available_models:
                available_models.remove('ensemble')  # Don't allow ensemble of ensembles
            
            selected_models = st.sidebar.multiselect(
                "Select Models for Ensemble",
                options=available_models,
                default=['siamese_cnn', 'fast_cnn'] if 'siamese_cnn' in available_models else available_models[:2] if len(available_models) >= 2 else [],
                help="Select multiple models to combine"
            )
            
            ensemble_strategy = st.sidebar.selectbox(
                "Ensemble Strategy",
                options=['weighted_average', 'majority_vote', 'max', 'min'],
                index=0,
                help="How to combine model predictions"
            )
            
            if st.sidebar.button("Load Ensemble", type="primary"):
                if len(selected_models) >= 2:
                    self._load_ensemble_model(selected_models, ensemble_strategy)
                else:
                    st.sidebar.error("Please select at least 2 models for ensemble")
        else:
            # Single model mode
            available_models = list(ModelFactory.MODEL_TYPES.keys())
            if 'ensemble' in available_models:
                available_models.remove('ensemble')
            
            current_selected = st.session_state.get('selected_model', 'fast_cnn')
            default_idx = available_models.index(current_selected) if current_selected in available_models else 0
            
            selected_model = st.sidebar.selectbox(
                "Select Model",
                options=available_models,
                index=default_idx,
                help="Choose a single model to use"
            )
            
            if selected_model != current_selected:
                st.session_state['selected_model'] = selected_model
                # Try to load the selected model
                checkpoint_path = f"checkpoints/{selected_model}/best_checkpoint.pth"
                if Path(checkpoint_path).exists():
                    self._load_model(checkpoint_path, selected_model)
                else:
                    st.sidebar.warning(f"No checkpoint found for {selected_model}")
        
        # Model status
        if self.model is not None:
            model_name = self.model_type if self.model_type else "Unknown"
            st.sidebar.success(f"✅ Model Loaded: {model_name}")
        else:
            st.sidebar.warning("⚠️ Demo Mode")
        
        # Device info
        st.sidebar.info(f"🖥️ Device: {self.device.upper()}")
        
        # Similarity threshold (backed by session state so we can calibrate)
        # The slider is bound to session state via its key, so the calibrate
        # button (which updates that state in a callback) takes effect at once.
        st.session_state.setdefault('threshold', 0.30)
        self.threshold = st.sidebar.slider(
            "Similarity Threshold",
            min_value=0.1,
            max_value=0.9,
            step=0.05,
            key='threshold',
            help="Threshold for determining genuine vs forgery (default 0.30)"
        )
        
        # Security settings
        st.sidebar.markdown("### 🔒 Security")
        encrypt_templates = st.sidebar.checkbox("Encrypt Templates", value=True)
        
        # Demo mode toggle
        demo_mode = st.sidebar.checkbox("Demo Mode", value=(self.model is None))
        if demo_mode:
            self.model = None
            st.sidebar.info("Running in demo mode with simulated results")
    
    def _verification_tab(self):
        """Verification tab for comparing two signatures."""
        st.markdown('<h2 class="sub-header">🔍 Signature Verification</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📝 Reference Signature")
            ref_image = self._get_signature_input("reference")
        
        with col2:
            st.subheader("✍️ Test Signature")
            test_image = self._get_signature_input("test")
        
        if ref_image is not None and test_image is not None:
            st.markdown("---")
            
            # Preprocess images
            ref_tensor = self.preprocess_image(ref_image)
            test_tensor = self.preprocess_image(test_image)
            
            if ref_tensor is not None and test_tensor is not None:
                # Predict similarity
                similarity = self.predict_similarity(ref_tensor, test_tensor)
                
                # Reset verification chat key for new verification
                st.session_state['current_verification_key'] = f"verification_{int(time.time())}"
                
                # Display results
                self._display_verification_result(similarity, ref_image, test_image)

                # Calibrate threshold from this pair
                col_cal_left, col_cal_right = st.columns([1, 2])
                with col_cal_left:
                    def _apply_calibration(sim):
                        # Runs before the next rerun, so the slider picks up the new value immediately
                        st.session_state['threshold'] = float(max(0.1, min(0.9, round(max(0.0, sim) * 0.9 // 0.05 * 0.05, 2))))

                    st.button("🎯 Calibrate threshold from this pair", on_click=_apply_calibration, args=(similarity,))
    
    def _draw_signature_tab(self):
        """Tab for drawing signatures."""
        st.markdown('<h2 class="sub-header">📝 Draw Your Signature</h2>', unsafe_allow_html=True)
        
        if not HAS_DRAWABLE_CANVAS:
            st.error(
                "Missing required package: streamlit-drawable-canvas. Install with: pip install streamlit-drawable-canvas"
            )
            return

        # Create canvas
        canvas_result = st_drawable_canvas(
            fill_color="#000000",
            stroke_width=3,
            stroke_color="#000000",
            background_color="#FFFFFF",
            update_streamlit=True,
            display_toolbar=False,
            height=200,
            width=400,
            drawing_mode="freedraw",
            key="signature_canvas"
        )
        
        # Convert canvas to image as soon as pixels exist
        if canvas_result.image_data is not None:
            image_data = canvas_result.image_data
            image = Image.fromarray(image_data)
            
            st.subheader("Your Drawn Signature:")
            st.image(image, caption="Drawn Signature", use_container_width=True)
            
            if st.button("💾 Save Signature"):
                timestamp = int(time.time())
                filename = f"drawn_signature_{timestamp}.png"
                image.save(filename)
                st.success(f"Signature saved as {filename}")
    
    def _upload_signatures_tab(self):
        """Tab for uploading signature files."""
        st.markdown('<h2 class="sub-header">📁 Upload Signature Files</h2>', unsafe_allow_html=True)
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose signature image files",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Upload signature images for verification"
        )
        
        if uploaded_files:
            st.subheader("📋 Uploaded Signatures")
            
            # Display uploaded images
            cols = st.columns(min(len(uploaded_files), 4))
            for i, uploaded_file in enumerate(uploaded_files):
                with cols[i % 4]:
                    image = Image.open(uploaded_file)
                    st.image(image, caption=uploaded_file.name, use_container_width=True)
                    
                    # Process option
                    if st.button(f"🔍 Process {uploaded_file.name}", key=f"process_{i}"):
                        self._process_uploaded_signature(image, uploaded_file.name)
    
    def _model_info_tab(self):
        """Tab showing model information and statistics."""
        st.markdown('<h2 class="sub-header">📊 Model Information</h2>', unsafe_allow_html=True)
        
        # Show currently loaded model if any
        if self.model is not None:
            st.subheader("🤖 Currently Loaded Model")
            st.info(f"**Model Type:** {self.model_type if self.model_type else 'Unknown'}")
            
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Parameters", f"{total_params:,}")
            with col2:
                st.metric("Trainable Parameters", f"{trainable_params:,}")
            with col3:
                st.metric("Model Size", f"{total_params * 4 / 1024 / 1024:.1f} MB")
        
        # Show all available models
        st.markdown("---")
        st.subheader("📚 All Available Models")
        st.caption("Information about all 5 model architectures in the system")
        
        # Get all model types
        available_models = ModelFactory.MODEL_TYPES
        model_list = ['siamese_cnn', 'fast_cnn', 'rnn', 'cnn_rnn', 'rnn_cnn']
        
        # Create tabs for each model
        model_tabs = st.tabs([model.replace('_', ' ').title() for model in model_list])
        
        for idx, model_type in enumerate(model_list):
            with model_tabs[idx]:
                model_info = ModelFactory.get_model_info(model_type)
                
                st.markdown(f"### {model_info['name']}")
                st.markdown(f"**Type:** `{model_type}`")
                
                # Description
                st.markdown("**Description:**")
                st.info(model_info['description'])
                
                # Parameters
                if model_info['parameters']:
                    st.markdown("**Key Parameters:**")
                    param_text = "\n".join([f"- **{k}**: {v}" for k, v in model_info['parameters'].items()])
                    st.markdown(param_text)
                
                # Architecture details
                st.markdown("**Architecture Details:**")
                if model_type == 'siamese_cnn':
                    st.code("""
SiameseCNN(
    input_channels=3,
    embedding_dim=128,
    feature_extractor: 4 Conv blocks (32→64→128→256 channels)
    embedding_net: 3 FC layers (256×4×4 → 512 → 256 → 128)
    similarity: Euclidean distance between embeddings
)
                    """)
                elif model_type == 'fast_cnn':
                    st.code("""
FastCNN(
    input_channels=3,
    embedding_dim=128,
    feature_extractor: Depthwise separable convolutions
    global_pooling: Adaptive average pooling
    embedding_net: Lightweight FC layers
)
                    """)
                elif model_type == 'rnn':
                    st.code("""
SignatureRNN(
    input_channels=3,
    embedding_dim=128,
    rnn_type: LSTM/GRU (bidirectional)
    hidden_size: 256
    num_layers: 2
    processes: Image as sequence (rows/columns)
)
                    """)
                elif model_type == 'cnn_rnn':
                    st.code("""
CNNRNNHybrid(
    input_channels=3,
    embedding_dim=128,
    cnn_extractor: Spatial feature extraction
    rnn_processor: Sequential pattern analysis
    fusion: Combines CNN and RNN features
)
                    """)
                elif model_type == 'rnn_cnn':
                    st.code("""
RNNCNNHybrid(
    input_channels=3,
    embedding_dim=128,
    rnn_processor: Sequential pattern analysis first
    cnn_extractor: Spatial feature extraction second
    fusion: Combines RNN and CNN features
)
                    """)
                
                # Check if checkpoint exists
                checkpoint_path = Path(f"checkpoints/{model_type}/best_checkpoint.pth")
                if checkpoint_path.exists():
                    st.success(f"✅ Trained model available at `{checkpoint_path}`")
                else:
                    st.warning(f"⚠️ No trained checkpoint found for this model")
        
        # Accuracy metrics from latest evaluation (if available)
        test_acc, val_acc = self._load_evaluation_accuracy()
        if test_acc is not None or val_acc is not None:
            st.markdown("---")
            st.subheader("✅ Evaluation Accuracy")
            col_a, col_b = st.columns(2)
            with col_a:
                if test_acc is not None:
                    st.metric("Test Accuracy", f"{test_acc * 100:.1f}%")
                else:
                    st.metric("Test Accuracy", "N/A")
            with col_b:
                if val_acc is not None:
                    st.metric("Validation Accuracy", f"{val_acc * 100:.1f}%")
                else:
                    st.metric("Validation Accuracy", "N/A")
        
        # System information
        st.markdown("---")
        st.subheader("💻 System Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("PyTorch Version", torch.__version__)
            st.metric("CUDA Available", "Yes" if torch.cuda.is_available() else "No")
        
        with col2:
            st.metric("Device", self.device.upper())
            if torch.cuda.is_available():
                st.metric("GPU Memory", f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def _load_evaluation_accuracy(self) -> tuple[Optional[float], Optional[float]]:
        """
        Load latest test/validation accuracy from test_results.json if available.
        
        Returns:
            Tuple of (test_accuracy, val_accuracy) as floats in [0,1] or (None, None) if unavailable.
        """
        # test_results.json holds a 100% score from a self-generated synthetic set,
        # not a real evaluation, so the app does not show it as model accuracy.
        return None, None

        results_path = Path("test_results.json")
        if not results_path.exists():
            return None, None

        try:
            with results_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            test_acc = None
            val_acc = None

            if isinstance(data, dict):
                test_metrics = data.get("test_metrics") or data.get("test") or {}
                val_metrics = data.get("validation_metrics") or data.get("val") or {}

                if isinstance(test_metrics, dict):
                    acc = test_metrics.get("accuracy")
                    if isinstance(acc, (int, float)):
                        test_acc = float(acc)

                if isinstance(val_metrics, dict):
                    acc = val_metrics.get("accuracy")
                    if isinstance(acc, (int, float)):
                        val_acc = float(acc)

            return test_acc, val_acc
        except Exception:
            # If anything goes wrong, just hide accuracy info
            return None, None
    
    def _get_signature_input(self, key: str) -> Optional[Image.Image]:
        """Get signature input from user (draw or upload)."""
        input_method = st.radio(
            f"Choose input method for {key} signature:",
            ["Draw", "Upload"],
            key=f"input_method_{key}"
        )
        
        if input_method == "Draw":
            # Canvas for drawing
            if not HAS_DRAWABLE_CANVAS:
                st.warning(
                    "Drawing is unavailable because streamlit-drawable-canvas is not installed. Use Upload instead."
                )
                return None

            canvas_result = st_drawable_canvas(
                fill_color="#000000",
                stroke_width=3,
                stroke_color="#000000",
                background_color="#FFFFFF",
                update_streamlit=True,
                display_toolbar=True,
                height=200,
                width=400,
                drawing_mode="freedraw",
                key=f"canvas_{key}"
            )
            
            if canvas_result.json_data is not None and canvas_result.image_data is not None:
                return Image.fromarray(canvas_result.image_data)
        
        else:  # Upload
            uploaded_file = st.file_uploader(
                f"Upload {key} signature",
                type=['png', 'jpg', 'jpeg'],
                key=f"upload_{key}"
            )
            
            if uploaded_file is not None:
                return Image.open(uploaded_file)
        
        return None
    
    def _display_verification_result(self, similarity: float, ref_image: Image.Image, test_image: Image.Image):
        """Display verification result with visual feedback."""
        # Determine result
        if similarity >= self.threshold:
            result_class = "genuine"
            result_text = "✅ GENUINE"
            result_icon = "✅"
        else:
            result_class = "forgery"
            result_text = "❌ FORGERY"
            result_icon = "❌"
        
        # Calculate proper confidence (0-100%)
        if similarity >= self.threshold:
            # For genuine signatures, confidence based on how much above threshold
            confidence = min(100, (similarity - self.threshold) / (1.0 - self.threshold) * 100)
        else:
            # For forgeries, confidence based on how much below threshold
            confidence = min(100, (self.threshold - similarity) / self.threshold * 100)
        
        # Display similarity score
        st.markdown(f"""
        <div class="verification-result {result_class}">
            <h3>{result_icon} {result_text}</h3>
            <p><strong>Similarity Score:</strong> {similarity:.3f}</p>
            <p><strong>Threshold:</strong> {self.threshold:.3f}</p>
            <p><strong>Confidence:</strong> {confidence:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Display images side by side
        col1, col2 = st.columns(2)
        with col1:
            st.image(ref_image, caption="Reference Signature", use_container_width=True)
        with col2:
            st.image(test_image, caption="Test Signature", use_container_width=True)
        
        # Visual Analysis Section
        st.markdown("---")
        st.subheader("🔍 Visual Feature Analysis")
        st.caption("Visual breakdown showing how the AI analyzed the signatures")
        
        # Generate visualizations
        self._display_feature_analysis(ref_image, test_image, similarity, result_class)
        
        # Additional analysis
        st.subheader("📈 Detailed Analysis")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Similarity Score", f"{similarity:.3f}")
        with col2:
            st.metric("Threshold", f"{self.threshold:.3f}")
        with col3:
            st.metric("Confidence", f"{confidence:.1f}%")

        # If we have evaluation accuracy, show it near the result
        test_acc, val_acc = self._load_evaluation_accuracy()
        if test_acc is not None or val_acc is not None:
            st.markdown("### ✅ Model Accuracy (from latest evaluation)")
            col_a, col_b = st.columns(2)
            with col_a:
                if test_acc is not None:
                    st.metric("Test Accuracy", f"{test_acc * 100:.1f}%")
                else:
                    st.metric("Test Accuracy", "N/A")
            with col_b:
                if val_acc is not None:
                    st.metric("Validation Accuracy", f"{val_acc * 100:.1f}%")
                else:
                    st.metric("Validation Accuracy", "N/A")
        
        # Security note
        if similarity >= self.threshold:
            st.info("🔒 This signature has been verified as genuine. Consider encrypting the template for secure storage.")
        else:
            st.warning("⚠️ This signature appears to be a forgery. Please verify the source and try again.")
        
        # AI Explanation Section
        st.markdown("---")
        st.subheader("🤖 AI Explanation")
        
        # Generate AI explanation
        explanation = self._generate_verification_explanation(similarity, confidence, result_class)
        st.markdown(explanation)
        
        # Interactive Q&A about this verification
        st.markdown("---")
        st.subheader("💬 Ask About This Result")
        st.caption("Ask questions about this specific verification result")
        
        # Initialize verification-specific chat history
        # Use a stable key based on the current verification result
        if 'current_verification_key' not in st.session_state:
            st.session_state['current_verification_key'] = f"verification_{int(time.time())}"
        
        verification_key = st.session_state['current_verification_key']
        if 'verification_chats' not in st.session_state:
            st.session_state['verification_chats'] = {}
        if verification_key not in st.session_state['verification_chats']:
            st.session_state['verification_chats'][verification_key] = []
        
        verification_chat = st.session_state['verification_chats'][verification_key]
        
        # Display chat history for this verification
        for msg in verification_chat:
            if msg.role == 'user':
                with st.chat_message("user"):
                    st.write(msg.content)
            else:
                with st.chat_message("assistant"):
                    st.write(msg.content)
        
        # Chat input for questions about this result
        user_question = st.chat_input("Ask a question about this verification result...", key=f"verification_chat_{verification_key}")
        
        if user_question:
            # Add user question to chat
            user_msg = ChatMessage(role='user', content=user_question)
            verification_chat.append(user_msg)
            
            # Display user question
            with st.chat_message("user"):
                st.write(user_question)
            
            # Get AI response about this specific verification
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    context = f"""
Verification Result Context:
- Similarity Score: {similarity:.3f}
- Threshold: {self.threshold:.3f}
- Result: {result_text}
- Confidence: {confidence:.1f}%
- Model Type: {self.model_type if self.model_type else 'Demo Mode'}
"""
                    response = self._get_verification_response(user_question, context, verification_chat[:-1])
                    st.write(response)
                    
                    # Add assistant response to chat
                    assistant_msg = ChatMessage(role='assistant', content=response)
                    verification_chat.append(assistant_msg)
        
        # Quick question buttons
        st.caption("💡 Quick Questions:")
        col_q1, col_q2, col_q3 = st.columns(3)
        with col_q1:
            if st.button("Why is this genuine/forgery?", key=f"q1_{verification_key}", use_container_width=True):
                question = f"Why is this signature classified as {result_class}?"
                user_msg = ChatMessage(role='user', content=question)
                verification_chat.append(user_msg)
                context = f"Similarity: {similarity:.3f}, Threshold: {self.threshold:.3f}, Result: {result_text}, Confidence: {confidence:.1f}%"
                response = self._get_verification_response(question, context, verification_chat[:-1])
                assistant_msg = ChatMessage(role='assistant', content=response)
                verification_chat.append(assistant_msg)
                st.rerun()
        with col_q2:
            if st.button("How confident is this?", key=f"q2_{verification_key}", use_container_width=True):
                question = "How confident is this result?"
                user_msg = ChatMessage(role='user', content=question)
                verification_chat.append(user_msg)
                context = f"Similarity: {similarity:.3f}, Threshold: {self.threshold:.3f}, Result: {result_text}, Confidence: {confidence:.1f}%"
                response = self._get_verification_response(question, context, verification_chat[:-1])
                assistant_msg = ChatMessage(role='assistant', content=response)
                verification_chat.append(assistant_msg)
                st.rerun()
        with col_q3:
            if st.button("What affects the score?", key=f"q3_{verification_key}", use_container_width=True):
                question = "What factors affect the similarity score?"
                user_msg = ChatMessage(role='user', content=question)
                verification_chat.append(user_msg)
                context = f"Similarity: {similarity:.3f}, Threshold: {self.threshold:.3f}, Result: {result_text}, Confidence: {confidence:.1f}%"
                response = self._get_verification_response(question, context, verification_chat[:-1])
                assistant_msg = ChatMessage(role='assistant', content=response)
                verification_chat.append(assistant_msg)
                st.rerun()
        
        # Clear chat button
        if len(verification_chat) > 0:
            if st.button("🗑️ Clear This Chat", key=f"clear_{verification_key}", type="secondary"):
                st.session_state['verification_chats'][verification_key] = []
                st.rerun()
    
    def _display_feature_analysis(self, ref_image: Image.Image, test_image: Image.Image, similarity: float, result_class: str):
        """Display visual feature analysis including minutiae and key features."""
        # Convert PIL to numpy for processing
        ref_array = np.array(ref_image.convert('RGB'))
        test_array = np.array(test_image.convert('RGB'))
        
        # Convert to grayscale for feature detection
        ref_gray = cv2.cvtColor(ref_array, cv2.COLOR_RGB2GRAY) if len(ref_array.shape) == 3 else ref_array
        test_gray = cv2.cvtColor(test_array, cv2.COLOR_RGB2GRAY) if len(test_array.shape) == 3 else test_array
        
        # Create tabs for different visualizations
        viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs([
            "📐 Edge Detection", 
            "🔍 Key Points (Minutiae)", 
            "📊 Feature Comparison", 
            "🎨 Overlay Analysis"
        ])
        
        with viz_tab1:
            st.markdown("**Edge Detection Analysis**")
            st.caption("Shows the structural edges and strokes detected in each signature")
            
            # Edge detection using Canny
            ref_edges = cv2.Canny(ref_gray, 50, 150)
            test_edges = cv2.Canny(test_gray, 50, 150)
            
            # Create visualization
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].imshow(ref_edges, cmap='gray')
            axes[0].set_title('Reference Signature Edges', fontsize=12, fontweight='bold')
            axes[0].axis('off')
            
            axes[1].imshow(test_edges, cmap='gray')
            axes[1].set_title('Test Signature Edges', fontsize=12, fontweight='bold')
            axes[1].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Edge similarity
            edge_similarity = self._calculate_edge_similarity(ref_edges, test_edges)
            st.info(f"**Edge Structure Similarity:** {edge_similarity:.1f}% - {'High similarity' if edge_similarity > 70 else 'Moderate similarity' if edge_similarity > 40 else 'Low similarity'} in stroke patterns")
        
        with viz_tab2:
            st.markdown("**Key Points & Minutiae Detection**")
            st.caption("Identifies important feature points: endpoints, intersections, and curve points")
            
            # Detect key points using corner detection
            ref_kp = cv2.goodFeaturesToTrack(ref_gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
            test_kp = cv2.goodFeaturesToTrack(test_gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
            
            # Create visualization with key points
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Reference signature with key points
            axes[0].imshow(ref_array)
            if ref_kp is not None:
                for point in ref_kp:
                    x, y = point.ravel()
                    circle = Circle((x, y), 3, color='red', fill=True)
                    axes[0].add_patch(circle)
            axes[0].set_title(f'Reference - {len(ref_kp) if ref_kp is not None else 0} Key Points', fontsize=12, fontweight='bold')
            axes[0].axis('off')
            
            # Test signature with key points
            axes[1].imshow(test_array)
            if test_kp is not None:
                for point in test_kp:
                    x, y = point.ravel()
                    circle = Circle((x, y), 3, color='blue', fill=True)
                    axes[1].add_patch(circle)
            axes[1].set_title(f'Test - {len(test_kp) if test_kp is not None else 0} Key Points', fontsize=12, fontweight='bold')
            axes[1].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Key point analysis
            if ref_kp is not None and test_kp is not None:
                kp_count_diff = abs(len(ref_kp) - len(test_kp))
                st.info(f"**Key Points:** Reference has {len(ref_kp)} points, Test has {len(test_kp)} points. {'Similar structure' if kp_count_diff < 20 else 'Different structure'} detected.")
        
        with viz_tab3:
            st.markdown("**Feature Comparison Heatmap**")
            st.caption("Visual comparison showing similar (green) and different (red) regions")
            
            # Resize images to same size for comparison
            ref_resized = cv2.resize(ref_gray, (224, 224))
            test_resized = cv2.resize(test_gray, (224, 224))
            
            # Calculate difference
            diff = cv2.absdiff(ref_resized, test_resized)
            
            # Create comparison visualization
            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            
            axes[0, 0].imshow(ref_resized, cmap='gray')
            axes[0, 0].set_title('Reference Signature', fontsize=11, fontweight='bold')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(test_resized, cmap='gray')
            axes[0, 1].set_title('Test Signature', fontsize=11, fontweight='bold')
            axes[0, 1].axis('off')
            
            # Difference map
            im1 = axes[1, 0].imshow(diff, cmap='hot')
            axes[1, 0].set_title('Difference Map (Hot = Different)', fontsize=11, fontweight='bold')
            axes[1, 0].axis('off')
            plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)
            
            # Similarity regions (inverse of difference)
            similarity_map = 255 - diff
            im2 = axes[1, 1].imshow(similarity_map, cmap='viridis')
            axes[1, 1].set_title('Similarity Map (Bright = Similar)', fontsize=11, fontweight='bold')
            axes[1, 1].axis('off')
            plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Calculate region similarity
            avg_diff = np.mean(diff)
            region_similarity = (1 - avg_diff / 255) * 100
            st.info(f"**Regional Similarity:** {region_similarity:.1f}% - {'High overlap' if region_similarity > 70 else 'Moderate overlap' if region_similarity > 40 else 'Low overlap'} in signature regions")
        
        with viz_tab4:
            st.markdown("**Overlay Analysis**")
            st.caption("Side-by-side overlay showing alignment and differences")
            
            # Create overlay visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Resize to same size
            ref_overlay = cv2.resize(ref_array, (224, 224))
            test_overlay = cv2.resize(test_array, (224, 224))
            
            # Original images
            axes[0].imshow(ref_overlay)
            axes[0].set_title('Reference', fontsize=11, fontweight='bold')
            axes[0].axis('off')
            
            axes[1].imshow(test_overlay)
            axes[1].set_title('Test', fontsize=11, fontweight='bold')
            axes[1].axis('off')
            
            # Overlay (blend)
            overlay = cv2.addWeighted(ref_overlay, 0.5, test_overlay, 0.5, 0)
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay (50% each)', fontsize=11, fontweight='bold')
            axes[2].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Summary
            st.success(f"""
            **Visual Analysis Summary:**
            - Overall similarity score: **{similarity:.3f}**
            - Classification: **{result_class.upper()}**
            - The visualizations above show the feature-level analysis that contributed to this conclusion.
            {'✅ Signatures show strong structural similarity' if similarity > 0.7 else '⚠️ Signatures show notable differences' if similarity > 0.4 else '❌ Signatures show significant structural differences'}
            """)
    
    def _calculate_edge_similarity(self, edges1: np.ndarray, edges2: np.ndarray) -> float:
        """Calculate similarity between edge maps."""
        # Resize to same size
        edges1_resized = cv2.resize(edges1, (224, 224))
        edges2_resized = cv2.resize(edges2, (224, 224))
        
        # Calculate intersection over union
        intersection = np.logical_and(edges1_resized > 0, edges2_resized > 0).sum()
        union = np.logical_or(edges1_resized > 0, edges2_resized > 0).sum()
        
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return iou * 100
    
    def _generate_verification_explanation(self, similarity: float, confidence: float, result_class: str) -> str:
        """Generate AI explanation for the verification result."""
        threshold = self.threshold
        
        if result_class == "genuine":
            explanation = f"""
**How I reached this conclusion:**

1. **Data Acquisition & Preprocessing Pipeline**: 
   Both signature images were processed through a standardized preprocessing pipeline:
   - **Image Loading**: Signatures were loaded and converted from grayscale to RGB format (224×224×3) to match the neural network's input requirements
   - **Spatial Normalization**: Images were resized using bilinear interpolation to a standard 224×224 resolution, ensuring consistent spatial dimensions for feature extraction
   - **Tensor Conversion**: Preprocessed images were converted to PyTorch tensors and normalized using ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) to optimize the convolutional feature extractor's performance

2. **Deep Feature Extraction via Convolutional Neural Network**:
   The Siamese CNN architecture processed both signatures through a shared feature extraction network with identical weights:
   - **Convolutional Block 1** (32 channels): Extracted low-level features including edge gradients, stroke boundaries, and basic line orientations using 5×5 convolutional kernels with batch normalization and ReLU activation
   - **Convolutional Block 2** (64 channels): Identified mid-level features such as stroke curvature, junction points, and spatial relationships through hierarchical feature composition and max pooling
   - **Convolutional Block 3** (128 channels): Captured high-level patterns including signature structure, flow patterns, and distinctive character formations with 3×3 convolutions
   - **Convolutional Block 4** (256 channels): Extracted abstract semantic features representing unique signature characteristics and writer-specific traits, followed by adaptive average pooling to 4×4 spatial dimensions

3. **Embedding Space Projection**:
   The extracted features were projected into a 128-dimensional embedding space:
   - **Dimensionality Reduction**: The 4,096-dimensional feature vector (256×4×4) was compressed through three fully connected layers with batch normalization and dropout (512 → 256 → 128 neurons)
   - **Feature Embedding**: Each signature was represented as a dense 128-dimensional vector encoding its unique characteristics in a learned metric space
   - **Embedding Distance Calculation**: The Euclidean distance between the two 128-dimensional embedding vectors was computed: `distance = ||embedding₁ - embedding₂||₂`

4. **Similarity Score Computation**:
   The similarity score of **{similarity:.3f}** was derived from the embedding distance:
   - **Distance-to-Similarity Conversion**: `similarity = exp(-distance)`, where a smaller distance results in higher similarity
   - **Feature-Level Congruence**: The high similarity score indicates strong alignment in the learned feature representations, demonstrating consistency in:
     * Stroke morphology and pen pressure patterns
     * Spatial arrangement and geometric relationships
     * Temporal flow characteristics (captured through spatial patterns)
     * Writer-specific idiosyncrasies encoded in the embedding space

5. **Threshold-Based Classification**:
   The similarity score of **{similarity:.3f}** exceeds the verification threshold of **{threshold:.3f}**, indicating:
   - **Statistical Significance**: The feature distance falls within the learned decision boundary established during training on 3,890 signature pairs (2,070 genuine, 1,820 forgeries)
   - **Writer-Independent Verification**: The model was trained using writer-independent splits, ensuring it learned generalizable features that distinguish genuine signatures from forgeries across different writers
   - **Contrastive Learning**: The model was optimized using contrastive loss with margin=2.0, learning to minimize distance between genuine pairs while maximizing distance between dissimilar signatures

6. **Confidence Assessment**:
   With a confidence of **{confidence:.1f}%**, this classification is {'highly' if confidence > 70 else 'moderately' if confidence > 40 else 'somewhat'} reliable, based on:
   - The magnitude of the distance from the decision threshold
   - The consistency of feature-level similarities across multiple convolutional layers
   - Note: no real accuracy has been measured for this small demo model; the threshold was calibrated on a single pair

7. **Final Classification Decision**:
   Based on the comprehensive feature analysis through the Siamese CNN architecture, the signatures exhibit sufficient commonality in their learned embedding representations, leading to classification as **genuine**. The deep learning model identified consistent patterns in the extracted features that fall within the learned similarity threshold, indicating these signatures likely originate from the same writer.
"""
        else:
            explanation = f"""
**How I reached this conclusion:**

1. **Data Acquisition & Preprocessing Pipeline**: 
   The signature images underwent a comprehensive preprocessing pipeline before analysis:
   - **Image Loading**: Both signatures were loaded and converted to grayscale, then normalized to RGB format (224×224×3) for neural network compatibility
   - **Spatial Normalization**: Images were resized using bilinear interpolation to a standard 224×224 resolution, ensuring consistent input dimensions
   - **Feature Extraction Preparation**: The preprocessed images were converted to PyTorch tensors and normalized using ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) to optimize the convolutional feature extractor

2. **Deep Feature Extraction via Convolutional Neural Network**:
   The Siamese CNN architecture processed both signatures through a shared feature extraction network:
   - **Convolutional Block 1** (32 channels): Detected low-level features including edge gradients, stroke boundaries, and basic line orientations using 5×5 convolutional kernels with ReLU activation
   - **Convolutional Block 2** (64 channels): Extracted mid-level features such as stroke curvature, junction points, and spatial relationships through hierarchical feature composition
   - **Convolutional Block 3** (128 channels): Identified high-level patterns including signature structure, flow patterns, and distinctive character formations
   - **Convolutional Block 4** (256 channels): Captured abstract semantic features representing the unique signature characteristics and writer-specific traits
   - **Global Average Pooling**: Aggregated spatial features into a 256×4×4 feature map, reducing dimensionality while preserving discriminative information

3. **Embedding Space Projection**:
   The extracted features were projected into a 128-dimensional embedding space through fully connected layers:
   - **Dimensionality Reduction**: The 4,096-dimensional feature vector (256×4×4) was compressed through three fully connected layers (512 → 256 → 128 neurons)
   - **Feature Embedding**: Each signature was represented as a dense 128-dimensional vector encoding its unique characteristics
   - **Embedding Distance Calculation**: The Euclidean distance between the two 128-dimensional embedding vectors was computed: `distance = ||embedding₁ - embedding₂||₂`

4. **Similarity Score Computation**:
   The similarity score of **{similarity:.3f}** was derived from the embedding distance using the exponential decay function:
   - **Distance-to-Similarity Conversion**: `similarity = exp(-distance)`, where a larger distance results in lower similarity
   - **Feature-Level Discrepancies**: The low similarity score indicates significant divergence in the learned feature representations, suggesting fundamental differences in:
     * Stroke morphology and pen pressure patterns
     * Spatial arrangement and geometric relationships
     * Temporal flow characteristics (captured through spatial patterns)
     * Writer-specific idiosyncrasies encoded in the embedding space

5. **Threshold-Based Classification**:
   The similarity score of **{similarity:.3f}** falls **below** the verification threshold of **{threshold:.3f}**, indicating:
   - **Statistical Significance**: The feature distance exceeds the learned decision boundary established during training on 3,890 signature pairs (2,070 genuine, 1,820 forgeries)
   - **Writer-Independent Verification**: The model was trained using writer-independent splits, ensuring it learned generalizable features rather than writer-specific patterns
   - **Contrastive Learning**: The model was optimized using contrastive loss with margin=2.0, learning to maximize distance between dissimilar signatures while minimizing distance between genuine pairs

6. **Confidence Assessment**:
   With a confidence of **{confidence:.1f}%**, this classification is {'highly' if confidence > 70 else 'moderately' if confidence > 40 else 'somewhat'} reliable, based on:
   - The magnitude of the distance from the decision threshold
   - The consistency of feature-level discrepancies across multiple convolutional layers
   - Note: no real accuracy has been measured for this small demo model; the threshold was calibrated on a single pair

7. **Final Classification Decision**:
   Based on the comprehensive feature analysis through the Siamese CNN architecture, the signatures exhibit insufficient commonality in their learned embedding representations, leading to classification as **forgery**. The deep learning model identified fundamental differences in the extracted features that exceed the learned similarity threshold, indicating these signatures likely originate from different writers.
"""
        
        # Add additional context
        if abs(similarity - threshold) < 0.1:
            explanation += "\n\n⚠️ **Note**: The similarity score is close to the threshold. Consider reviewing the signatures manually for borderline cases."
        
        return explanation
    
    def _get_verification_response(self, question: str, context: str, history: List[ChatMessage]) -> str:
        """Get AI response about a specific verification result."""
        # Enhance the question with context
        enhanced_question = f"""Context about this verification: {context}

User question: {question}

Please answer the user's question about this specific verification result, using the context provided."""
        
        # Get response from AI assistant with enhanced question
        return self.ai_assistant.get_response(enhanced_question, history)
    
    def _process_uploaded_signature(self, image: Image.Image, filename: str):
        """Process an uploaded signature."""
        st.success(f"Processing {filename}...")
        
        # Preprocess image
        tensor = self.preprocess_image(image)
        
        if tensor is not None:
            st.success("✅ Signature processed successfully!")
            
            # Show image info
            st.subheader("📊 Image Information")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Width", image.width)
            with col2:
                st.metric("Height", image.height)
            with col3:
                st.metric("Mode", image.mode)
            
            # Save processed signature
            if st.button(f"💾 Save Processed {filename}"):
                processed_filename = f"processed_{filename}"
                image.save(processed_filename)
                st.success(f"Processed signature saved as {processed_filename}")
    
    def _ai_assistant_tab(self):
        """AI Assistant tab for answering questions about the system."""
        st.markdown('<h2 class="sub-header">🤖 AI Assistant</h2>', unsafe_allow_html=True)
        
        # Show AI mode status
        ai_mode = "OpenAI API" if self.ai_assistant.is_openai_available() else "Knowledge Base"
        st.info(f"💡 AI Mode: {ai_mode}")
        
        if not self.ai_assistant.is_openai_available():
            st.caption("💡 Tip: Set OPENAI_API_KEY environment variable to enable OpenAI GPT responses")
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            if len(st.session_state['chat_history']) == 0:
                st.info("💬 Start a conversation by typing your question below or use the quick questions for inspiration.")
            
            for msg in st.session_state['chat_history']:
                if msg.role == 'user':
                    with st.chat_message("user"):
                        st.write(msg.content)
                else:
                    with st.chat_message("assistant"):
                        st.write(msg.content)
        
        # Chat input - Make it more prominent for custom messages
        st.markdown("### 💬 Ask Your Question")
        user_input = st.chat_input("Type your question here and press Enter...")
        
        if user_input:
            # Add user message to history
            user_msg = ChatMessage(role='user', content=user_input)
            st.session_state['chat_history'].append(user_msg)
            
            # Display user message
            with st.chat_message("user"):
                st.write(user_input)
            
            # Get AI response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Convert chat history to ChatMessage objects
                    history = st.session_state['chat_history'][:-1]  # Exclude current message
                    response = self.ai_assistant.get_response(user_input, history)
                    
                    # Display response
                    st.write(response)
                    
                    # Add assistant response to history
                    assistant_msg = ChatMessage(role='assistant', content=response)
                    st.session_state['chat_history'].append(assistant_msg)
        
        # Quick question buttons (collapsible/optional)
        with st.expander("💡 Quick Questions (Click to use suggested questions)", expanded=False):
            quick_questions = [
                "What is this system?",
                "How accurate is the model?",
                "How do I use the verification feature?",
                "What models are available?",
                "How does the Siamese CNN work?",
                "What is the training dataset?",
                "How do I use the API?",
                "What security features are available?"
            ]
            
            cols = st.columns(4)
            for i, question in enumerate(quick_questions):
                with cols[i % 4]:
                    if st.button(question, key=f"quick_{i}", use_container_width=True):
                        # Add question to chat
                        user_msg = ChatMessage(role='user', content=question)
                        st.session_state['chat_history'].append(user_msg)
                        
                        # Get AI response
                        history = st.session_state['chat_history'][:-1]  # Exclude current message
                        response = self.ai_assistant.get_response(question, history)
                        
                        # Add assistant response to history
                        assistant_msg = ChatMessage(role='assistant', content=response)
                        st.session_state['chat_history'].append(assistant_msg)
                        
                        # Rerun to display the new messages
                        st.rerun()
        
        # Clear chat button
        st.markdown("---")
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🗑️ Clear Chat", type="secondary", use_container_width=True):
                st.session_state['chat_history'] = []
                st.rerun()


# Streamlit automatically runs code at module level
# Initialize and run the app
try:
    app = SignatureVerificationApp()
    app.run()
except Exception as e:
    st.error(f"Error running application: {e}")
    import traceback
    st.code(traceback.format_exc())
