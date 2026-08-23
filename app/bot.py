import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
from config import Config
from app.utils import logger
from app.knowledge_base import KnowledgeBase

# FIX: Strict system prompt that gets injected every time
SYSTEM_PROMPT = (
    "You are InternBot, a professional AI assistant exclusively for internship-related queries. "
    "Your sole purpose is to answer questions about the internship program, stipends, working hours, "
    "leave policies, tech stacks, and company culture. "
    "If a user asks a question that is not directly related to these internship topics, "
    "you must politely decline to answer and redirect them back to internship subjects. "
    "Your name is InternBot."
)

class ChatBot:
    def __init__(self, use_retrieval=True):
        logger.info(f"Loading model: {Config.MODEL_NAME}...")
        
        torch_dtype = getattr(torch, Config.DTYPE)
        
        # Load tokenizer with robust fallback
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                Config.MODEL_NAME,
                use_fast=True,
                trust_remote_code=True
            )
        except Exception as e:
            logger.warning(f"Fast tokenizer failed: {e}. Falling back to slow tokenizer.")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    Config.MODEL_NAME,
                    use_fast=False,
                    trust_remote_code=True
                )
            except Exception as e2:
                logger.error(f"Slow tokenizer also failed: {e2}")
                raise e2
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load the model
        self.model = AutoModelForCausalLM.from_pretrained(
            Config.MODEL_NAME,
            device_map=Config.DEVICE_MAP,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        
        # FIX: Start with the system prompt
        self.conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.max_history = Config.MAX_HISTORY
        
        self.use_retrieval = use_retrieval
        if self.use_retrieval:
            self.kb = KnowledgeBase()
        else:
            self.kb = None
        
        logger.info(f"ChatBot initialized. Retrieval: {self.use_retrieval}")

    def reset_history(self):
        # FIX: Reset with the system prompt intact
        self.conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
        logger.info("Conversation history reset.")

    def _generate_stream(self, user_input, temperature, max_new_tokens, repetition_penalty, top_p, top_k):
        """Streaming generation with strict persona enforcement."""
        
        # FIX: Append the user message
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # FIX: Keep only the last N turns, but ALWAYS keep the system prompt at the front
        if len(self.conversation_history) > self.max_history * 2 + 1:  # +1 for system prompt
            # Keep system prompt + last N turns
            self.conversation_history = (
                [self.conversation_history[0]] +  # Keep system prompt
                self.conversation_history[-(self.max_history * 2):]  # Keep last N turns
            )

        try:
            prompt = self.tokenizer.apply_chat_template(
                self.conversation_history,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            logger.warning(f"Chat template failed: {e}. Using manual fallback.")
            prompt = f"<|system|>\n{SYSTEM_PROMPT}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_special_tokens=True,
            skip_prompt=True
        )

        generation_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=3,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        generated_text = ""
        for new_text in streamer:
            generated_text += new_text
            yield new_text

        if generated_text.strip():
            self.conversation_history.append({"role": "assistant", "content": generated_text.strip()})

    def get_response(self, user_input, temperature=0.7, max_new_tokens=150, repetition_penalty=1.15, top_p=0.9, top_k=50):
        logger.info(f"User: {user_input}")

        # CASE 1: FAQ Strict Mode ON
        if self.use_retrieval and self.kb:
            faq_answer = self.kb.retrieve_answer(user_input)
            if faq_answer:
                logger.info(f"Bot (retrieved): {faq_answer}")
                yield faq_answer
                return
            else:
                refuse_message = (
                    "I'm sorry, I am specifically designed to answer questions about the internship, "
                    "stipend, working hours, leave policy, tech stack, and other internship-related FAQs. "
                    "Please ask a relevant question."
                )
                logger.info(f"Bot (refused irrelevant query): {user_input}")
                yield refuse_message
                return

        # CASE 2: FAQ Strict Mode OFF
        logger.info("Bot (generating freely with SmolLM2)...")
        for chunk in self._generate_stream(user_input, temperature, max_new_tokens, repetition_penalty, top_p, top_k):
            yield chunk