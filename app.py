import streamlit as st
import pandas as pd
import time
from utils.sentiment_analyzer import analyze_sentiment, get_analyzer
from utils.response_generator import generate_response

# ----------------- PAGE CONFIGURATION -----------------
st.set_page_config(
    page_title="Sentiment & Empathy Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- CUSTOM STYLE INJECTION -----------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Global Font Settings */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Styles */
    .title-container {
        padding: 1.5rem;
        background: linear-gradient(135deg, #6C63FF, #8E8D9A);
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(108, 99, 255, 0.2);
    }
    
    .title-text {
        font-weight: 800;
        font-size: 2.5rem;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .subtitle-text {
        font-weight: 300;
        font-size: 1.1rem;
        margin: 5px 0 0 0;
        opacity: 0.9;
    }

    /* Sentiment Alert Cards with glassmorphic borders */
    .sentiment-card {
        border-radius: 12px;
        padding: 1.25rem;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .sentiment-card:hover {
        transform: translateY(-2px);
    }
    
    .sentiment-card-Positive {
        background: rgba(46, 213, 115, 0.12);
        border-left: 6px solid #2ed573;
        box-shadow: 0 8px 20px rgba(46, 213, 115, 0.15);
    }
    
    .sentiment-card-Negative {
        background: rgba(255, 71, 87, 0.12);
        border-left: 6px solid #ff4757;
        box-shadow: 0 8px 20px rgba(255, 71, 87, 0.15);
    }
    
    .sentiment-card-Neutral {
        background: rgba(116, 125, 140, 0.12);
        border-left: 6px solid #747d8c;
        box-shadow: 0 8px 20px rgba(116, 125, 140, 0.15);
    }
    
    .sentiment-header {
        font-weight: 600;
        font-size: 1.2rem;
        display: flex;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    
    /* Stats Panels */
    .stat-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    
    .stat-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        color: #8E8D9A;
        letter-spacing: 1px;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------- CACHE MODEL LOADING -----------------
@st.cache_resource(show_spinner=False)
def initialize_model():
    """Trigger pipeline load once and keep it in Streamlit memory cache."""
    return get_analyzer()

# ----------------- INITIALIZE SESSION STATE -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "stats" not in st.session_state:
    st.session_state.stats = {"Positive": 0, "Negative": 0, "Neutral": 0, "Total": 0}
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False

# Prefill chat with a greeting if empty
if not st.session_state.messages:
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Hi there! I am your AI-powered Sentiment & Empathy Chatbot. Type anything, and I will analyze the emotional tone of your message and reply with empathy.",
        "sentiment": "Neutral",
        "score": 1.0,
        "probabilities": {"Positive": 0.0, "Negative": 0.0, "Neutral": 1.0},
        "source": "greeting"
    })

# ----------------- SIDEBAR DESIGN -----------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=80)
    st.markdown("## Sentiment Dashboard")
    st.markdown("Monitor and tune the AI Sentiment parameters here.")
    
    st.divider()
    
    # Model Loading Status
    st.markdown("### Model Config")
    with st.spinner("Warming up models..."):
        model_ref = initialize_model()
        
    if model_ref == "fallback":
        st.error("⚠️ Running in Lexicon Fallback Mode (Offline/Resource Constraint)")
    else:
        st.success("🤖 HuggingFace RoBERTa Model Active")
        
    st.divider()
    
    # Live stats
    st.markdown("### Session Statistics")
    
    # Grid of stats
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
            <div class="stat-box">
                <p class="stat-number">{st.session_state.stats['Total']}</p>
                <p class="stat-label">Total Chats</p>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div class="stat-box" style="border-left: 3px solid #2ed573;">
                <p class="stat-number">{st.session_state.stats['Positive']}</p>
                <p class="stat-label">Positive</p>
            </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown(f"""
            <div class="stat-box" style="border-left: 3px solid #ff4757;">
                <p class="stat-number">{st.session_state.stats['Negative']}</p>
                <p class="stat-label">Negative</p>
            </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
            <div class="stat-box" style="border-left: 3px solid #747d8c;">
                <p class="stat-number">{st.session_state.stats['Neutral']}</p>
                <p class="stat-label">Neutral</p>
            </div>
        """, unsafe_allow_html=True)
        
    st.divider()
    
    # Export options
    st.markdown("### Export Session Logs")
    if len(st.session_state.messages) > 1:
        log_data = []
        for msg in st.session_state.messages[1:]: # exclude initial greeting
            log_data.append({
                "Role": msg["role"],
                "Text": msg["content"],
                "Sentiment": msg.get("sentiment", "N/A"),
                "Confidence": msg.get("score", 0.0),
                "Source": msg.get("source", "N/A")
            })
        df_logs = pd.DataFrame(log_data)
        csv = df_logs.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Logs (CSV)",
            data=csv,
            file_name="sentiment_chatbot_logs.csv",
            mime="text/csv"
        )
    else:
        st.info("Start chatting to generate logs.")

# ----------------- MAIN INTERFACE -----------------
# Header
st.markdown("""
    <div class="title-container">
        <h1 class="title-text">Sentiment Analysis Chatbot</h1>
        <p class="subtitle-text">Internship Project • Powered by HuggingFace RoBERTa & Streamlit</p>
    </div>
""", unsafe_allow_html=True)

# Layout: 2 Columns (Left: Chat Window, Right: Real-time Sentiment Analytics)
col_chat, col_analytics = st.columns([2, 1])

# ----------------- COLUMN 1: CHAT WINDOW -----------------
with col_chat:
    st.markdown("### Conversation")
    
    # Container for scrollable chat
    chat_container = st.container(height=500)
    
    # Render historical messages in container
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["content"])
            else:
                st.chat_message("assistant").write(msg["content"])

    # User Input
    if user_input := st.chat_input("How are you feeling today?", key="chat_input_field"):
        # Display user message immediately
        with chat_container:
            st.chat_message("user").write(user_input)
            
        # Run Sentiment Analysis
        with st.spinner("Analyzing emotion..."):
            # artificial sleep for UI smooth animation
            time.sleep(0.3)
            analysis = analyze_sentiment(user_input)
            
        # Generate Chatbot Response
        bot_reply = generate_response(user_input, analysis["sentiment"], analysis["score"])
        
        # Save user message to session state
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "sentiment": analysis["sentiment"],
            "score": analysis["score"],
            "probabilities": analysis["probabilities"],
            "source": analysis["source"]
        })
        
        # Save assistant reply to session state
        st.session_state.messages.append({
            "role": "assistant",
            "content": bot_reply,
            "sentiment": analysis["sentiment"],
            "score": analysis["score"],
            "probabilities": analysis["probabilities"],
            "source": analysis["source"]
        })
        
        # Update session stats
        st.session_state.stats["Total"] += 1
        st.session_state.stats[analysis["sentiment"]] += 1
        
        # Display response
        with chat_container:
            st.chat_message("assistant").write(bot_reply)
            
        # Trigger UI refresh to update stats & analytics col
        st.rerun()

# ----------------- COLUMN 2: REAL-TIME ANALYTICS -----------------
with col_analytics:
    st.markdown("### Real-time Analytics")
    
    # Retrieve the last user message if any exists
    user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
    
    if user_msgs:
        last_msg = user_msgs[-1]
        sentiment = last_msg["sentiment"]
        score = last_msg["score"]
        probs = last_msg["probabilities"]
        source = last_msg["source"]
        
        # Sentiment Emoji & Colors
        emoji_map = {"Positive": "😊", "Negative": "😔", "Neutral": "😐"}
        emoji = emoji_map.get(sentiment, "😐")
        
        # Card detailing current sentiment
        st.markdown(f"""
            <div class="sentiment-card sentiment-card-{sentiment}">
                <div class="sentiment-header">
                    <span style='font-size:1.8rem; margin-right:10px;'>{emoji}</span>
                    <div>
                        <strong>{sentiment} Sentiment</strong><br/>
                        <span style='font-size:0.8rem; color:#8E8D9A;'>Confidence: {score*100:.1f}%</span>
                    </div>
                </div>
                <div style='font-size:0.9rem; margin-top:5px; color:#4a4a4a;'>
                    Last text: <em>"{last_msg['content']}"</em>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Probability Breakdown
        st.write("#### Confidence Breakdown")
        
        st.write(f"Positive: {probs['Positive']*100:.1f}%")
        st.progress(probs['Positive'])
        
        st.write(f"Negative: {probs['Negative']*100:.1f}%")
        st.progress(probs['Negative'])
        
        st.write(f"Neutral: {probs['Neutral']*100:.1f}%")
        st.progress(probs['Neutral'])
        
        st.caption(f"Engine Backend: {source.upper()}")
        
    else:
        st.info("No inputs analyzed yet. Send a message in the chat to see real-time sentiment metrics.")
        
    st.divider()
    
    st.markdown("""
        <div style="background-color:rgba(108, 99, 255, 0.05); padding:1rem; border-radius:10px; border:1px dashed rgba(108, 99, 255, 0.3);">
            <h5 style="margin-top:0; color:#6C63FF;">How it works:</h5>
            <ol style="font-size:0.85rem; padding-left:1.2rem; margin-bottom:0; color:#555;">
                <li>The chatbot reads your typed statement.</li>
                <li>It queries the <strong>RoBERTa Sentiment model</strong>, pre-trained on 124 million tweets.</li>
                <li>It outputs the percentage likelihoods for positive, negative, and neutral emotions.</li>
                <li>The chatbot rules evaluate the emotion to form a highly targeted, empathetic response.</li>
            </ol>
        </div>
    """, unsafe_allow_html=True)
