import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # ===================================================
    # SmolLM2-135M-Instruct (270 MB in FP16)
    # ===================================================
    MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceTB/SmolLM2-135M-Instruct")
    
    # Conversation settings
    MAX_HISTORY = 5
    TEMPERATURE = 0.7
    MAX_NEW_TOKENS = 150
    REPETITION_PENALTY = 1.15
    TOP_P = 0.9
    TOP_K = 50
    
    # Device settings (CPU-only, no quantization needed)
    DEVICE_MAP = "auto"
    DTYPE = "float16"   # Halves memory and load time
    
    # Retrieval settings (FAQ)
    USE_RETRIEVAL = True
    FAQ_THRESHOLD = 0.65
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Streamlit settings
    STREAMLIT_PORT = 8501
    
    # Model info for UI
    MODEL_SIZE_MB = 270
    
    # Logging
    LOG_LEVEL = "INFO"