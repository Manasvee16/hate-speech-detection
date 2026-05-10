import streamlit as st
import numpy as np
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.clean_text import clean_text
from src.models.baseline import predict_text as predict_baseline
from src.models.context_model import predict_with_context
from src.explainability.shap_explainer import explain_prediction

# Configure page
st.set_page_config(
    page_title="Hate Speech Detector",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-size: 1.1rem;
    }
    .hate-box {
        background-color: #ffcccc;
        border-left: 5px solid #ff0000;
    }
    .non-hate-box {
        background-color: #ccffcc;
        border-left: 5px solid #00cc00;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_baseline_model():
    """Load and cache baseline model and vectorizer."""
    try:
        from src.models.baseline import train_baseline
        import pickle
        
        # Try to load saved model
        model_path = project_root / 'models' / 'baseline_model.pkl'
        vectorizer_path = project_root / 'models' / 'baseline_vectorizer.pkl'
        
        if model_path.exists() and vectorizer_path.exists():
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(vectorizer_path, 'rb') as f:
                vectorizer = pickle.load(f)
            st.success("✓ Loaded saved baseline model")
        else:
            st.warning("⚠ Saved model not found. Using demo model.")
            # Use demo model
            X_train = np.array([
                "I love this movie", "You are so stupid", "Great day today",
                "I hate you all", "This is amazing", "Go die", "Beautiful sunset",
                "Seriously hate this", "Wonderful experience", "You should die",
            ])
            y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
            model, vectorizer = train_baseline(X_train, y_train)
        
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading baseline model: {str(e)}")
        return None, None


@st.cache_resource
def load_transformer_model():
    """Load and cache transformer model and tokenizer."""
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        model_path = project_root / 'models' / 'transformer_model'
        
        if model_path.exists():
            tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
            st.success("✓ Loaded saved transformer model")
        else:
            st.warning("⚠ Saved transformer model not found. Using XLM-RoBERTa.")
            tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')
            model = AutoModelForSequenceClassification.from_pretrained('xlm-roberta-base')
        
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading transformer model: {str(e)}")
        return None, None


def preprocess_input_text(text: str, keep_emojis: bool = False) -> str:
    """Preprocess input text."""
    return clean_text(text, keep_emojis=keep_emojis)


def get_prediction_color(is_hate: bool) -> str:
    """Get color for prediction display."""
    return "#ff0000" if is_hate else "#00cc00"


def display_prediction_result(prediction: str, confidence: float, model_type: str):
    """Display prediction result with styling."""
    if prediction == "HATE":
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"""
                <div class="prediction-box hate-box">
                    <strong>🚨 Prediction: HATE SPEECH DETECTED</strong><br>
                    <strong>Confidence: {confidence:.2%}</strong>
                </div>
                """, unsafe_allow_html=True)
    else:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"""
                <div class="prediction-box non-hate-box">
                    <strong>✓ Prediction: NON-HATE (Safe)</strong><br>
                    <strong>Confidence: {confidence:.2%}</strong>
                </div>
                """, unsafe_allow_html=True)


def main():
    """Main Streamlit app."""
    
    # Header
    st.title("🚨 Hate Speech Detection System")
    st.markdown("""
        Detect and analyze hate speech using Machine Learning and SHAP explainability.
        This system uses state-of-the-art NLP models to identify potentially harmful content.
    """)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        model_type = st.radio(
            "Select Model Type:",
            ["Baseline (TF-IDF + LR)", "Transformer (XLM-RoBERTa)"],
            help="Baseline is faster, Transformer is more accurate"
        )
        
        preprocess = st.checkbox(
            "Preprocess Text",
            value=True,
            help="Clean URLs, mentions, hashtags, extra whitespace"
        )
        
        keep_emojis = st.checkbox(
            "Keep Emojis",
            value=False,
            help="Preserve emojis in preprocessing"
        )
        
        use_context = st.checkbox(
            "Use Context Mode",
            value=False,
            help="Include previous messages for better context understanding"
        )
        
        show_explanation = st.checkbox(
            "Show SHAP Explanation",
            value=True,
            help="Display which words/tokens contributed to the prediction"
        )
        
        st.divider()
        st.markdown("### About")
        st.markdown("""
            **Hate Speech Detection** - Hinglish Edition
            - Supports code-mixed English-Hindi text
            - Multiple model architectures
            - SHAP-based explainability
            - Context-aware predictions
        """)
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Detector", "📚 Batch Analysis", "ℹ️ Help"])
    
    with tab1:
        st.header("Text Analysis")
        
        # Input section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            user_text = st.text_area(
                "Enter text to analyze:",
                placeholder="Type or paste your text here...",
                height=120,
                key="main_input"
            )
        
        with col2:
            st.markdown("**Input Stats**")
            if user_text:
                st.info(f"""
                    - **Length**: {len(user_text)} chars
                    - **Words**: {len(user_text.split())}
                    - **Status**: Ready ✓
                """)
            else:
                st.warning("No text provided")
        
        # Context section (if enabled)
        previous_messages = []
        if use_context:
            st.markdown("---")
            st.subheader("📝 Conversation Context (Optional)")
            st.markdown("Provide previous messages for better context understanding")
            
            num_messages = st.number_input(
                "Number of previous messages:",
                min_value=0, max_value=5, value=0
            )
            
            for i in range(num_messages):
                msg = st.text_input(
                    f"Previous message {i+1}:",
                    key=f"prev_msg_{i}"
                )
                if msg:
                    previous_messages.append(msg)
        
        # Analyze button
        st.markdown("---")
        if st.button("🔍 Analyze Text", use_container_width=True, type="primary"):
            if not user_text or user_text.strip() == "":
                st.error("Please enter some text to analyze!")
            else:
                # Preprocess if enabled
                processed_text = user_text
                if preprocess:
                    processed_text = preprocess_input_text(user_text, keep_emojis)
                    with st.expander("📝 Preprocessed Text"):
                        st.write(processed_text)
                
                # Load model and make prediction
                with st.spinner(f"Loading {model_type} model..."):
                    if "Baseline" in model_type:
                        model, vectorizer = load_baseline_model()
                        if model is None:
                            st.error("Could not load baseline model")
                            return
                        
                        # Make prediction
                        result = predict_baseline(
                            processed_text,
                            model,
                            vectorizer
                        )
                        
                        prediction = result['label']
                        confidence = result['probability_hate'] if result['label'] == 'HATE' else result['probability_non_hate']
                        
                    else:  # Transformer
                        model, tokenizer = load_transformer_model()
                        if model is None:
                            st.error("Could not load transformer model")
                            return
                        
                        if use_context:
                            result = predict_with_context(
                                previous_messages,
                                processed_text,
                                model,
                                tokenizer
                            )
                        else:
                            from src.models.transformer import predict_text
                            result = predict_text(
                                processed_text,
                                model,
                                tokenizer
                            )
                        
                        prediction = result['label']
                        confidence = result['probability_hate'] if result['label'] == 'HATE' else result['probability_non_hate']
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                display_prediction_result(prediction, confidence, model_type)
                
                # Show probabilities
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Hate Probability", f"{result['probability_hate']:.2%}")
                with col2:
                    st.metric("Non-Hate Probability", f"{result['probability_non_hate']:.2%}")
                
                # Show explanation if enabled
                if show_explanation:
                    st.markdown("---")
                    st.subheader("🔬 SHAP Explanation")
                    st.markdown("*Which words/tokens contributed to this prediction?*")
                    
                    try:
                        with st.spinner("Computing SHAP values..."):
                            if "Baseline" in model_type:
                                explanation = explain_prediction(
                                    processed_text,
                                    model,
                                    vectorizer,
                                    model_type='baseline',
                                    plot=False
                                )
                            else:
                                explanation = explain_prediction(
                                    processed_text,
                                    model,
                                    tokenizer,
                                    model_type='transformer',
                                    plot=False
                                )
                            
                            # Display important features
                            st.markdown("#### Top Contributing Words/Tokens:")
                            
                            if "Baseline" in model_type:
                                for i, feature in enumerate(explanation['important_features'][:8], 1):
                                    shap_val = feature['shap_value']
                                    impact = "🔴 Hate" if shap_val > 0 else "🟢 Non-Hate"
                                    st.markdown(f"{i}. **{feature['feature']}** - {impact} (SHAP: {shap_val:.4f})")
                            else:
                                for i, token in enumerate(explanation['important_tokens'][:8], 1):
                                    st.markdown(f"{i}. **{token['token']}** (Importance: {token['importance']:.4f})")
                    
                    except Exception as e:
                        st.warning(f"Could not compute SHAP explanation: {str(e)}")
    
    with tab2:
        st.header("📚 Batch Analysis")
        st.markdown("Analyze multiple texts at once")
        
        batch_input = st.text_area(
            "Enter texts (one per line):",
            placeholder="Text 1\nText 2\nText 3\n...",
            height=200
        )
        
        if st.button("Analyze Batch", use_container_width=True):
            if not batch_input.strip():
                st.error("Please enter some texts")
            else:
                texts = [t.strip() for t in batch_input.split('\n') if t.strip()]
                
                with st.spinner(f"Analyzing {len(texts)} texts..."):
                    if "Baseline" in model_type:
                        model, vectorizer = load_baseline_model()
                        predictions = []
                        for text in texts:
                            result = predict_baseline(
                                preprocess_input_text(text) if preprocess else text,
                                model,
                                vectorizer
                            )
                            predictions.append({
                                'Text': text[:50] + '...' if len(text) > 50 else text,
                                'Prediction': result['label'],
                                'Confidence': f"{max(result['probability_hate'], result['probability_non_hate']):.2%}"
                            })
                    else:
                        model, tokenizer = load_transformer_model()
                        predictions = []
                        for text in texts:
                            from src.models.transformer import predict_text
                            result = predict_text(
                                preprocess_input_text(text) if preprocess else text,
                                model,
                                tokenizer
                            )
                            predictions.append({
                                'Text': text[:50] + '...' if len(text) > 50 else text,
                                'Prediction': result['label'],
                                'Confidence': f"{max(result['probability_hate'], result['probability_non_hate']):.2%}"
                            })
                
                # Display results as table
                st.dataframe(predictions, use_container_width=True)
                
                # Summary statistics
                hate_count = sum(1 for p in predictions if p['Prediction'] == 'HATE')
                st.markdown(f"""
                    ### Summary
                    - **Total Analyzed**: {len(predictions)}
                    - **Hate Speech**: {hate_count} ({hate_count/len(predictions):.1%})
                    - **Non-Hate**: {len(predictions) - hate_count} ({(len(predictions) - hate_count)/len(predictions):.1%})
                """)
    
    with tab3:
        st.header("ℹ️ Help & Information")
        
        st.markdown("""
            ### How it Works
            1. **Input**: Enter text in English, Hindi, or code-mixed Hinglish
            2. **Preprocessing**: Optional cleaning of URLs, mentions, hashtags
            3. **Analysis**: ML model predicts if text contains hate speech
            4. **Explanation**: SHAP shows which words drove the prediction
            
            ### Model Types
            
            **Baseline (TF-IDF + Logistic Regression)**
            - Fast and lightweight
            - Uses word frequency features
            - Works well for explicit hate speech
            - Faster inference time
            
            **Transformer (XLM-RoBERTa)**
            - More accurate and nuanced
            - Understands context and semantic meaning
            - Handles code-mixed text well
            - Slightly slower but better results
            
            ### Context Mode
            - Include previous messages in the conversation
            - Helps distinguish hate speech from legitimate criticism
            - Considers conversation flow and intent
            
            ### SHAP Explanation
            - 🔴 **Red**: Words that increase hate prediction
            - 🟢 **Green**: Words that decrease hate prediction
            - Shows contribution of each word to final prediction
            
            ### Text Preprocessing
            - Removes URLs, @mentions, #hashtags
            - Handles extra whitespace
            - Converts to lowercase
            - Optional emoji preservation
            
            ### Supported Languages
            - English (EN)
            - Hindi (HI)
            - Code-mixed Hinglish (EN-HI)
        """)
        
        st.markdown("---")
        st.markdown("### About This Project")
        st.markdown("""
            Built with:
            - **Streamlit** - Web UI
            - **Transformers** - NLP models
            - **SHAP** - Explainability
            - **scikit-learn** - Baseline models
        """)


if __name__ == "__main__":
    main()
