import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
from config import Config
from app.utils import logger

class KnowledgeBase:
    def __init__(self, faq_path="data/faqs.json"):
        logger.info("Loading FAQ knowledge base...")
        self.encoder = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.faqs = self._load_faqs(faq_path)
        self._embed_faqs()
        logger.info(f"Loaded {len(self.faqs)} FAQs.")

    def _load_faqs(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data
        except FileNotFoundError:
            logger.warning("faqs.json not found. Using empty knowledge base.")
            return []

    def _embed_faqs(self):
        if not self.faqs:
            self.questions = []
            self.embeddings = None
            return
        self.questions = [item["question"] for item in self.faqs]
        self.embeddings = self.encoder.encode(self.questions, convert_to_tensor=True)

    def retrieve_answer(self, query):
        if not self.faqs:
            return None
        
        query_emb = self.encoder.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_emb, self.embeddings)[0]
        best_idx = int(np.argmax(scores.cpu().numpy()))
        best_score = scores[best_idx].item()
        
        if best_score >= Config.FAQ_THRESHOLD:
            logger.info(f"FAQ match: '{self.questions[best_idx]}' (score: {best_score:.3f})")
            return self.faqs[best_idx]["answer"]
        return None