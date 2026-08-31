import streamlit as st
import os
import pandas as pd
from pathlib import Path
import time
from PIL import Image
import base64
import sys

# Import project modules
from src.predictor import FakeNewsPredictor
from src.config import MODEL_SAVE_PATH

# Page configuration
st.set_page_config(
    page_title="Fake News Detector AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
def load_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Poppins', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }

    .hero-section {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 3rem;
        border-radius: 20px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 12px 40px rgba(245, 87, 108, 0.3);
    }

    .detection-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .result-card-real {
        background: linear-gradient(135deg, #4CAF50, #45a049);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(76, 175, 80, 0.3);
        animation: pulse 2s infinite;
    }

    .result-card-fake {
        background: linear-gradient(135deg, #f44336, #d32f2f);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(244, 67, 54, 0.3);
        animation: shake 0.5s;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .stButton>button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 12px 30px;
        font-size: 16px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.3);
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }

    .stTextInput>div>div>input {
        border-radius: 15px;
        border: 2px solid #e0e0e0;
        padding: 12px;
        font-size: 16px;
    }

    .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }

    .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa, #e9ecef);
        padding: 1rem;
        border-radius: 15px;
        margin: 1rem 0;
    }

    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }

    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        10%, 30%, 50%, 70%, 90% { transform: translateX(-5px); }
        20%, 40%, 60%, 80% { transform: translateX(5px); }
    }

    .footer {
        background: #343a40;
        color: white;
        padding: 2rem;
        text-align: center;
        border-radius: 15px;
        margin-top: 2rem;
    }

    .confidence-meter {
        width: 100%;
        height: 20px;
        background: #e0e0e0;
        border-radius: 10px;
        overflow: hidden;
        margin: 1rem 0;
    }

    .confidence-fill-real {
        height: 100%;
        background: linear-gradient(90deg, #4CAF50, #66BB6A);
        transition: width 1s ease;
    }

    .confidence-fill-fake {
        height: 100%;
        background: linear-gradient(90deg, #f44336, #EF5350);
        transition: width 1s ease;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None
if 'history' not in st.session_state:
    st.session_state.history = []
if 'model_error' not in st.session_state:
    st.session_state.model_error = None

# Load model if available
@st.cache_resource(show_spinner=False)
def load_model():
    """Load model with comprehensive error handling and caching."""
    if not os.path.exists(MODEL_SAVE_PATH):
        return None, f"Model file not found at: {MODEL_SAVE_PATH}"
    
    try:
        predictor = FakeNewsPredictor(model_path=MODEL_SAVE_PATH)
        return predictor, None
    except FileNotFoundError as e:
        return None, f"Model file missing: {str(e)}"
    except RuntimeError as e:
        if "CUDA" in str(e):
            try:
                import torch
                predictor = FakeNewsPredictor(
                    model_path=MODEL_SAVE_PATH, 
                    device=torch.device('cpu')
                )
                return predictor, "GPU unavailable, using CPU"
            except Exception as cpu_error:
                return None, f"CPU loading failed: {str(cpu_error)}"
        else:
            return None, f"Model loading error: {str(e)}"
    except Exception as e:
        return None, f"Unexpected error loading model: {type(e).__name__}: {str(e)}"

# Demo prediction function with improved accuracy
@st.cache_data(show_spinner=False)
def demo_predict(text):
    """Enhanced demo prediction - improved keyword analysis (cached for speed)"""
    text_lower = text.lower()
    
    # Strong fake news indicators (weight: 3)
    fake_strong = {'conspiracy', 'hoax', 'cover up', 'deep state', 'illuminati', 'reptilians',
                   'chemtrails', 'bill gates', 'microchip', 'depopulation', 'new world order',
                   'all lies', 'fake stream', 'mainstream media lie', 'wake up'}
    
    # Weak fake news indicators (weight: 1)
    fake_weak = {'claims', 'allegedly', 'supposedly', 'unconfirmed', 'rumor', 'viral', 
                 'shocking', 'you won\'t believe', 'they don\'t want'}
    
    # Strong real news indicators (weight: 3)
    real_strong = {'according to', 'researchers', 'study shows', 'evidence', 'published',
                   'peer reviewed', 'scientist', 'data', 'analysis', 'investigation',
                   'official statement', 'sources say', 'confirmed'}
    
    # Emotional language (often fake - weight: 2)
    emotional_fake = {'shocking', 'disgusting', 'outrageous', 'evil', 'destroyed', 'absolutely', 'must watch'}
    
    # Calculate weighted scores (using sets for faster lookup)
    fake_total = (sum(3 for phrase in fake_strong if phrase in text_lower) +
                  sum(1 for phrase in fake_weak if phrase in text_lower) +
                  sum(2 for phrase in emotional_fake if phrase in text_lower))
    
    real_total = (sum(3 for phrase in real_strong if phrase in text_lower) +
                  sum(1 for phrase in fake_weak if phrase in text_lower))
    
    # Text quality checks
    if len(text) < 80:
        fake_total += 2
    if '\"' in text and real_total > 0:
        real_total += 1
    
    # Determine prediction
    total = fake_total + real_total + 1
    if fake_total > real_total:
        prediction = 'Fake News'
        confidence = min(0.92, 0.52 + (fake_total / total) * 0.38)
    else:
        prediction = 'Real News'
        confidence = min(0.92, 0.52 + (real_total / total) * 0.38)
    
    return {
        'prediction': prediction,
        'confidence': max(0.53, confidence),
        'probabilities': {
            'real': 1 - confidence if prediction == 'Fake News' else confidence,
            'fake': confidence if prediction == 'Fake News' else 1 - confidence
        }
    }

# Main app
def main():
    load_css()

    # Sidebar navigation
    with st.sidebar:
        st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
        st.title("📰 Fake News Detector AI")

        menu = st.radio(
            "Navigation",
            ["Home", "Analyze News", "History", "Analytics", "About"],
            index=0
        )

        st.markdown("---")

        # Model status
        predictor, model_error = load_model()
        model_available = predictor is not None
        
        if model_available:
            st.success("✅ AI Model Loaded - Full Analysis Available")
        else:
            st.warning("⚠️ Demo Mode - Rule-based Analysis")
            if model_error:
                with st.expander("📋 Error Details"):
                    st.error(model_error)
                st.info("**To train the model:** `python src/train.py`")
        
        # Store in session state for use in other functions
        st.session_state.predictor = predictor
        st.session_state.model_error = model_error

        st.markdown("---")
        st.markdown("**Quick Stats**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Analyzed", len(st.session_state.history))
        with col2:
            fake_count = sum(1 for item in st.session_state.history if item.get('prediction') == 'Fake News')
            st.metric("Fake News Found", fake_count)

        st.markdown('</div>', unsafe_allow_html=True)

    # Main content based on menu selection
    if menu == "Home":
        show_home()
    elif menu == "Analyze News":
        show_analyze()
    elif menu == "History":
        show_history()
    elif menu == "Analytics":
        show_analytics()
    elif menu == "About":
        show_about()

def show_home():
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <h1>🕵️‍♂️ Detect Fake News Instantly with AI</h1>
        <p style="font-size: 18px; margin: 20px 0;">
            Our advanced AI-powered platform uses cutting-edge Natural Language Processing
            and BERT technology to analyze news authenticity in real-time.
        </p>
        <p style="font-size: 16px;">
            🔍 Analyze headlines, articles, or URLs<br>
            📊 Get detailed confidence scores and explanations<br>
            🛡️ Protect yourself from misinformation
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Features section
    st.markdown("## ✨ Key Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 AI-Powered Analysis</h3>
            <p>Advanced BERT model trained on millions of news articles</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>⚡ Real-time Detection</h3>
            <p>Get instant results with confidence scores and explanations</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📱 Multi-format Support</h3>
            <p>Analyze text, URLs, and uploaded documents</p>
        </div>
        """, unsafe_allow_html=True)

    # CTA Button
    if st.button("🚀 Start Analyzing News", key="cta_button"):
        st.session_state.menu_selection = "Analyze News"
        st.rerun()

def show_analyze():
    st.markdown('<div class="main-header"><h1>🔍 News Analysis</h1></div>', unsafe_allow_html=True)

    # Get model from session state (already loaded in sidebar)
    model_available = st.session_state.predictor is not None
    
    if not model_available:
        st.info("ℹ️ Using demo mode with rule-based analysis. For AI-powered analysis, train the model first with: `python src/train.py`")

    # Input section
    st.markdown('<div class="detection-card">', unsafe_allow_html=True)
    st.markdown("### 📝 Enter News Content")

    # Text input
    news_text = st.text_area(
        "Paste your news article, headline, or URL here:",
        height=150,
        placeholder="Enter the news content you want to analyze...",
        help="You can paste news articles, headlines, or URLs for analysis"
    )

    # File upload
    uploaded_file = st.file_uploader(
        "Or upload a document (PDF, TXT, etc.)",
        type=['pdf', 'txt', 'docx'],
        help="Upload news documents for analysis"
    )

    # Character count
    if news_text:
        st.info(f"📊 Character count: {len(news_text)}")

    # Analyze button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button("🔍 Analyze News", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Analysis logic
    if analyze_button:
        if not news_text and not uploaded_file:
            st.error("Please enter text or upload a file to analyze.")
            return

        # Process uploaded file if provided
        if uploaded_file:
            # Simple text extraction (for demo)
            if uploaded_file.type == "text/plain":
                news_text = uploaded_file.read().decode("utf-8")
            else:
                st.error("File type not supported yet. Please paste text directly.")
                return

        # Show loading animation
        with st.spinner("🤖 Analyzing news content..."):
            # Make prediction
            try:
                if model_available:
                    try:
                        result = st.session_state.predictor.predict(news_text)
                    except Exception as model_error:
                        # If model prediction fails, show error and offer fallback
                        st.warning(f"⚠️ AI model prediction failed: {str(model_error)}")
                        st.info("Falling back to rule-based analysis...")
                        result = demo_predict(news_text)
                else:
                    result = demo_predict(news_text)
                
                st.session_state.analysis_result = result

                # Add to history
                history_item = {
                    'text': news_text[:100] + "..." if len(news_text) > 100 else news_text,
                    'prediction': result['prediction'],
                    'confidence': result['confidence'],
                    'timestamp': time.time()
                }
                st.session_state.history.insert(0, history_item)
                if len(st.session_state.history) > 50:  # Keep only last 50
                    st.session_state.history = st.session_state.history[:50]

            except Exception as e:
                st.error(f"❌ Critical error during analysis: {type(e).__name__}: {str(e)}")
                st.info("Please try again with different text, or check the error log.")
                import traceback
                with st.expander("📋 Technical Details"):
                    st.code(traceback.format_exc())
                return

    # Results section
    if st.session_state.analysis_result:
        result = st.session_state.analysis_result

        st.markdown("### 📊 Analysis Results")

        # Result card
        if result['prediction'] == 'Real News':
            st.markdown(f"""
            <div class="result-card-real">
                <h2>✅ {result['prediction']}</h2>
                <h3>{result['confidence']:.1%} Confidence</h3>
                <p>This news appears to be authentic and trustworthy.</p>
            </div>
            """, unsafe_allow_html=True)

            # Confidence meter
            st.markdown("**Confidence Level:**")
            st.markdown(f"""
            <div class="confidence-meter">
                <div class="confidence-fill-real" style="width: {result['confidence']*100}%"></div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-card-fake">
                <h2>🚨 {result['prediction']}</h2>
                <h3>{result['confidence']:.1%} Confidence</h3>
                <p>This news may contain misinformation or fake content.</p>
            </div>
            """, unsafe_allow_html=True)

            # Confidence meter
            st.markdown("**Confidence Level:**")
            st.markdown(f"""
            <div class="confidence-meter">
                <div class="confidence-fill-fake" style="width: {result['confidence']*100}%"></div>
            </div>
            """, unsafe_allow_html=True)

        # Detailed breakdown
        st.markdown("### 🔍 Detailed Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Real News Probability:**")
            st.metric("", f"{result['probabilities']['real']:.1%}")

        with col2:
            st.markdown("**Fake News Probability:**")
            st.metric("", f"{result['probabilities']['fake']:.1%}")

        # Explanation section
        st.markdown("### 💡 Analysis Insights")
        st.info("""
        **Note:** This is a demonstration. In a full implementation, this section would show:
        - Suspicious words or phrases detected
        - Source credibility analysis
        - Emotional tone assessment
        - Fact-checking against reliable sources
        - Linguistic pattern analysis
        """)

        # Action buttons
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 Analyze Another"):
                st.session_state.analysis_result = None
                st.rerun()
        with col2:
            st.button("📥 Download Report")
        with col3:
            st.button("🔖 Bookmark")

def show_history():
    st.markdown('<div class="main-header"><h1>📚 Analysis History</h1></div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No analysis history yet. Start by analyzing some news!")
        return

    st.markdown(f"**Total Analyses:** {len(st.session_state.history)}")

    for i, item in enumerate(st.session_state.history):
        with st.expander(f"{item['prediction']} - {item['text']}", expanded=(i==0)):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Prediction", item['prediction'])
            with col2:
                st.metric("Confidence", f"{item['confidence']:.1%}")
            with col3:
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(item['timestamp']))
                st.metric("Time", timestamp)

def show_analytics():
    st.markdown('<div class="main-header"><h1>📈 Analytics Dashboard</h1></div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No data available for analytics. Analyze some news first!")
        return

    # Calculate stats
    total_analyses = len(st.session_state.history)
    fake_count = sum(1 for item in st.session_state.history if item['prediction'] == 'Fake News')
    real_count = total_analyses - fake_count
    avg_confidence = sum(item['confidence'] for item in st.session_state.history) / total_analyses

    # Metrics cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Total Analyzed</h3>
            <h2>{}</h2>
        </div>
        """.format(total_analyses), unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>✅ Real News</h3>
            <h2>{}</h2>
        </div>
        """.format(real_count), unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🚨 Fake News</h3>
            <h2>{}</h2>
        </div>
        """.format(fake_count), unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Avg Confidence</h3>
            <h2>{:.1%}</h2>
        </div>
        """.format(avg_confidence), unsafe_allow_html=True)

    # Charts
    st.markdown("### 📈 Analysis Trends")

    # Simple bar chart
    chart_data = pd.DataFrame({
        'Category': ['Real News', 'Fake News'],
        'Count': [real_count, fake_count]
    })

    st.bar_chart(chart_data.set_index('Category'))

    # Recent activity table
    st.markdown("### 📋 Recent Activity")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history[:10])  # Show last 10
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df = df[['timestamp', 'prediction', 'confidence', 'text']]
        df.columns = ['Time', 'Prediction', 'Confidence', 'Content']
        st.dataframe(df, use_container_width=True)

def show_about():
    st.markdown('<div class="main-header"><h1>ℹ️ About Fake News Detector AI</h1></div>', unsafe_allow_html=True)

    st.markdown("""
    ## 🤖 Technology

    This application uses state-of-the-art AI and Natural Language Processing to detect fake news:

    - **BERT Model**: Bidirectional Encoder Representations from Transformers
    - **Fine-tuned Classification**: Trained on large datasets of real and fake news
    - **Real-time Analysis**: Instant results with confidence scores
    - **Multi-format Support**: Text, URLs, and document analysis

    ## 🎯 Mission

    Our mission is to combat misinformation and promote media literacy by providing
    accessible tools for news verification.

    ## 📞 Contact

    For questions or feedback, please reach out to our team.

    ---

    **Powered by AI and NLP** | **Built with Streamlit**
    """)

    # Footer
    st.markdown("""
    <div class="footer">
        <p>© 2024 Fake News Detector AI. All rights reserved.</p>
        <p>Privacy Policy | Terms of Service | FAQ</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()