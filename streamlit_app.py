import streamlit as st
import os
from app.bot import ChatBot
from app.utils import logger
from config import Config

st.set_page_config(
    page_title="Intern Support Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stChatMessage { margin-bottom: 1rem; }
    .chat-container { max-width: 700px; margin: 0 auto; }
    .typing-indicator { 
        display: flex; align-items: center; gap: 8px; 
        padding: 12px 16px; color: #718096; font-size: 0.9rem;
    }
    .typing-dot {
        width: 8px; height: 8px; background: #667eea; border-radius: 50%;
        animation: typingBounce 1.4s ease-in-out infinite;
    }
    .typing-dot:nth-child(1) { animation-delay: 0s; }
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes typingBounce {
        0%, 60%, 100% { transform: translateY(0); }
        30% { transform: translateY(-6px); }
    }
    .stButton>button { width: 100%; }
    .sidebar .sidebar-content { padding-top: 2rem; }
    .model-info { 
        background: #f0f4ff; padding: 12px; border-radius: 8px; 
        border-left: 4px solid #667eea; margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_chatbot(use_retrieval):
    """Load the chatbot once and cache it."""
    # =============================================================
    # FIX: Multi-line spinner text to prevent UI truncation!
    # The full model name stays visible and wraps beautifully.
    # =============================================================
    spinner_text = (
        f"**Loading Model:** {Config.MODEL_NAME}\n\n"  # Bold and line break
        f"**Size:** ~{Config.MODEL_SIZE_MB} MB\n\n"
        f"⏳ First run downloads model to cache..."
    )
    with st.spinner(spinner_text):
        bot = ChatBot(use_retrieval=use_retrieval)
    return bot

def main():
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    st.title("🤖 Intern Support Bot")
    st.caption("Ask me about internship duration, stipend, work hours, policies, and more!")
    
    # Initialize session state
    defaults = {
        "messages": [
            {"role": "assistant", "content": "Hello! I'm your Intern Support Assistant. Ask me about the internship, stipend, work hours, policies, or anything else!"}
        ],
        "use_retrieval": Config.USE_RETRIEVAL,
        "temperature": Config.TEMPERATURE,
        "max_new_tokens": Config.MAX_NEW_TOKENS,
        "repetition_penalty": Config.REPETITION_PENALTY,
        "top_p": Config.TOP_P,
        "top_k": Config.TOP_K,
        "typing": False,
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    
    # Load bot
    if "bot" not in st.session_state:
        st.session_state.bot = load_chatbot(st.session_state.use_retrieval)
    
    # Sidebar
    with st.sidebar:
        st.markdown(f"""
        <div class="model-info">
            <strong>Model:</strong> SmolLM2-135M<br>
            <strong>Size:</strong> ~{Config.MODEL_SIZE_MB}MB<br>
            <strong>Device:</strong> CPU (float16)  <!-- UPDATED to match your config -->
        </div>
        """, unsafe_allow_html=True)
        
        st.header("⚙️ Settings")
        
        use_retrieval = st.checkbox(
            "📚 FAQ Strict Mode", 
            value=st.session_state.use_retrieval,
            help="✅ ON: Bot will ONLY answer internship-related FAQs. Unrelated questions will be politely refused.\n\n❌ OFF: Bot will try to answer ANY question using the AI model (free chat)."
        )
        
        if use_retrieval != st.session_state.use_retrieval:
            st.session_state.use_retrieval = use_retrieval
            load_chatbot.clear()
            if "bot" in st.session_state:
                del st.session_state.bot
            st.rerun()
        
        st.session_state.temperature = st.slider(
            "🌡️ Temperature", 
            min_value=0.1, max_value=1.5, 
            value=st.session_state.temperature, step=0.1,
            help="Higher = more creative, Lower = more focused"
        )
        
        st.session_state.max_new_tokens = st.slider(
            "📝 Max New Tokens", 
            min_value=20, max_value=300, 
            value=st.session_state.max_new_tokens, step=10,
            help="Maximum length of generated response"
        )
        
        st.session_state.repetition_penalty = st.slider(
            "🔁 Repetition Penalty", 
            min_value=1.0, max_value=2.0, 
            value=st.session_state.repetition_penalty, step=0.05,
            help="Penalize repeated tokens"
        )
        
        st.session_state.top_p = st.slider(
            "🎯 Top-p (Nucleus)", 
            min_value=0.1, max_value=1.0, 
            value=st.session_state.top_p, step=0.05,
            help="Cumulative probability cutoff"
        )
        
        st.session_state.top_k = st.slider(
            "🔢 Top-k", 
            min_value=1, max_value=100, 
            value=st.session_state.top_k, step=5,
            help="Limit to top-k tokens"
        )
        
        st.divider()
        
        st.header("🛠️ Actions")
        if st.button("🔄 Reset Conversation", use_container_width=True):
            st.session_state.bot.reset_history()
            st.session_state.messages = [
                {"role": "assistant", "content": "Conversation reset. How can I help you?"}
            ]
            st.rerun()
        
        if st.button("🗑️ Clear Cache & Reload", use_container_width=True):
            load_chatbot.clear()
            if "bot" in st.session_state:
                del st.session_state.bot
            st.rerun()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    typing_placeholder = st.empty()
    
    # Chat input
    if prompt := st.chat_input("Type your question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        st.session_state.typing = True
        with typing_placeholder.container():
            with st.chat_message("assistant"):
                st.markdown("""
                <div class="typing-indicator">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-text">Bot is thinking...</span>
                </div>
                """, unsafe_allow_html=True)
        
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            try:
                gen_params = {
                    'temperature': st.session_state.temperature,
                    'max_new_tokens': st.session_state.max_new_tokens,
                    'repetition_penalty': st.session_state.repetition_penalty,
                    'top_p': st.session_state.top_p,
                    'top_k': st.session_state.top_k,
                }
                
                for chunk in st.session_state.bot.get_response(prompt, **gen_params):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                
                response_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                logger.error(f"Error: {e}")
                error_msg = "⚠️ Error generating response. Please try again."
                response_placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        st.session_state.typing = False
        typing_placeholder.empty()
        st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()