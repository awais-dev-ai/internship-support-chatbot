# Intern Support Chatbot

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?logo=opensourceinitiative&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.30%2B-FFD21E?logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Enabled-9B59B6?logo=databricks&logoColor=white)
![Model](https://img.shields.io/badge/Model-SmolLM2--135M-FF6B6B?logo=huggingface&logoColor=white)
![Device](https://img.shields.io/badge/Device-CPU%20%7C%20GPU-lightgrey?logo=linux&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?logo=github&logoColor=white)

A lightweight, CPU-friendly chatbot for internship-related queries powered by **SmolLM2-135M-Instruct** with **Retrieval-Augmented Generation (RAG)** for accurate FAQ responses.

## Features

- **RAG-Powered FAQ Mode**: Uses semantic search with `sentence-transformers` (all-MiniLM-L6-v2) to retrieve exact answers from a curated FAQ knowledge base
- **Dual Operation Modes**:
  - **FAQ Strict Mode (RAG)**: Only answers internship-related questions from the knowledge base; politely refuses off-topic queries
  - **Free Chat Mode**: Uses the LLM for open-ended conversation
- **Streaming Responses**: Real-time token streaming with typing indicator
- **Configurable Generation**: Adjustable temperature, top-p, top-k, repetition penalty, and max tokens
- **CPU Optimized**: Runs on CPU with float16 precision (~270 MB model size)
- **Streamlit UI**: Clean, responsive web interface with sidebar controls

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Streamlit UI                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        ChatBot                              │
│  ┌─────────────────┐    ┌─────────────────────────────────┐ │
│  │  KnowledgeBase  │    │      SmolLM2-135M-Instruct      │ │
│  │   (RAG Layer)   │    │    (HuggingFaceTB/SmolLM2)      │ │
│  │                 │    │                                 │ │
│  │ • Embed FAQs    │    │ • AutoModelForCausalLM          │ │
│  │ • Semantic      │    │ • TextIteratorStreamer          │ │
│  │   Search        │    │ • Chat template                 │ │
│  │ • Threshold: 0.65           │                             │ │
│  └─────────────────┘    └─────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### RAG Implementation

The Retrieval-Augmented Generation pipeline:

1. **Indexing** (at startup): All FAQ questions are embedded using `all-MiniLM-L6-v2` and stored as dense vectors
2. **Retrieval** (at query time): User query is embedded and cosine similarity is computed against FAQ embeddings
3. **Threshold Filtering**: Only matches with similarity ≥ `0.65` are accepted
4. **Response**: Exact FAQ answer is returned (no LLM generation) for factual accuracy

```python
# KnowledgeBase.retrieve_answer(query)
query_emb = encoder.encode(query)
scores = cos_sim(query_emb, faq_embeddings)
best_idx = argmax(scores)
if scores[best_idx] >= FAQ_THRESHOLD:  # 0.65
    return faqs[best_idx]["answer"]
return None  # Triggers refusal in strict mode
```

## Quick Start

### Prerequisites

- Python 3.10+
- 4 GB+ RAM (model + embeddings)

### Installation

```bash
git clone https://github.com/awais-dev-ai/internship-support-chatbot.git
cd internship-support-chatbot

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser.

## Configuration

Edit `config.py` or create a `.env` file:

```env
MODEL_NAME=HuggingFaceTB/SmolLM2-135M-Instruct
USE_RETRIEVAL=true
FAQ_THRESHOLD=0.65
EMBEDDING_MODEL=all-MiniLM-L6-v2
TEMPERATURE=0.7
MAX_NEW_TOKENS=150
DEVICE_MAP=auto
DTYPE=float16
MAX_HISTORY=5
LOG_LEVEL=INFO
```

## Project Structure

```
Internship Support Chatbot/
├── streamlit_app.py          # Streamlit UI entry point
├── config.py                 # Configuration (env-overridable)
├── requirements.txt          # Python dependencies
├── data/
│   └── faqs.json             # FAQ knowledge base (13 Q&A pairs)
├── app/
│   ├── __init__.py
│   ├── bot.py                # ChatBot: model + RAG orchestration
│   ├── knowledge_base.py     # KnowledgeBase: embedding + retrieval
│   └── utils.py              # Logging setup
└── logs/
    └── chatbot.log           # Runtime logs
```

## FAQ Knowledge Base

The `data/faqs.json` contains 13 curated Q&A pairs covering:

- Internship duration & start dates
- Stipend & compensation
- Working hours & remote/hybrid policy
- Leave & holiday policy
- Technology stack
- Certificate & completion
- HR contact & interview process
- Probation/orientation period
- Bond/service agreement

Add or modify entries in `data/faqs.json` — the RAG index rebuilds automatically on restart.

## Usage Modes

| Mode | Behavior | Use Case |
|------|----------|----------|
| **FAQ Strict Mode** ✅ | RAG-only; refuses off-topic | Production: guaranteed factual answers |
| **Free Chat Mode** ❌ | Full LLM generation | Testing, open conversation |

Toggle via the sidebar checkbox "📚 FAQ Strict Mode".

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI |
| `transformers` | Model loading & generation |
| `torch` | Inference backend (CPU) |
| `sentence-transformers` | Embedding model (all-MiniLM-L6-v2) |
| `accelerate` | Device mapping & low-memory loading |
| `bitsandbytes` | Quantization support (optional) |
| `python-dotenv` | Environment config |

## Performance Notes

- **First run**: Downloads ~270 MB model + ~90 MB embedding model to HF cache
- **Subsequent runs**: Loads from cache (~2-3 seconds)
- **Memory**: ~1.5 GB RAM peak (model + embeddings + KV cache)
- **Latency**: ~50-150 ms/token on modern CPU (streaming)

## License

MIT License — free for personal and commercial use.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add/modify FAQs in `data/faqs.json` or improve RAG logic in `app/knowledge_base.py`
4. Submit a pull request

---

**Built with** 🤗 Hugging Face Transformers, 🔍 Sentence Transformers, and 🎈 Streamlit.