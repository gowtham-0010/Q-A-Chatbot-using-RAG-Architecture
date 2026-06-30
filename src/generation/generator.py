"""
src/generation/generator.py
============================
Handles answer generation using an LLM augmented with retrieved context.

Supports THREE providers:
  1. Groq        — FREE, fast, no billing needed (RECOMMENDED)
  2. OpenAI      — GPT-3.5-turbo (paid)
  3. HuggingFace — Flan-T5 (fully local, no API key at all)
"""

import logging
import os
from typing import List, Dict
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


RAG_PROMPT_TEMPLATE = """You are a helpful and factual Q&A assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say "I don't have enough information to answer this."
Do not make up facts. Always be concise and direct.

Context:
{context}

Question: {question}

Answer:"""


class Generator:
    """
    Generates answers by augmenting an LLM prompt with retrieved context.

    Provider options:
      1. groq        — FREE, instant setup, Llama3 model (RECOMMENDED)
      2. openai      — paid, GPT-3.5
      3. huggingface — fully local, no internet needed
    """

    def __init__(
        self,
        provider: str = "groq",
        groq_model: str = "llama3-8b-8192",
        openai_model: str = "gpt-3.5-turbo",
        huggingface_model: str = "google/flan-t5-base",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ):
        """
        Args:
            provider          : "groq", "openai", or "huggingface"
            groq_model        : Groq model name (llama3-8b-8192 is free)
            openai_model      : OpenAI model name
            huggingface_model : HuggingFace model name
            max_tokens        : Max tokens in the generated answer
            temperature       : Sampling temperature (lower = more factual)
        """
        self.provider = provider
        self.max_tokens = max_tokens
        self.temperature = temperature

        if provider == "groq":
            self._init_groq(groq_model)
        elif provider == "openai":
            self._init_openai(openai_model)
        elif provider == "huggingface":
            self._init_huggingface(huggingface_model)
        else:
            raise ValueError(
                f"Unknown provider: '{provider}'. "
                "Choose from: 'groq', 'openai', 'huggingface'."
            )

    # ── Initialization ────────────────────────────────────────────────────────

    def _init_groq(self, model_name: str) -> None:
        """
        Initialize Groq client.

        WHY GROQ:
          - Completely FREE — no credit card, no billing setup needed
          - Very fast inference (runs on custom LPU hardware)
          - Uses Llama 3 open source model (high quality answers)
          - Free limits: 14,400 requests/day, 30 req/min

        HOW TO GET KEY (takes 2 minutes):
          1. Go to https://console.groq.com
          2. Sign up with Google or GitHub — no credit card required
          3. Click "API Keys" in left sidebar
          4. Click "Create API Key" → copy the key
          5. Add to your .env file:  GROQ_API_KEY=gsk_your_key_here

        Available free models:
          - llama3-8b-8192      (fast, good quality)        <- default
          - llama3-70b-8192     (slower, better quality)
          - mixtral-8x7b-32768  (good for long context)
          - gemma2-9b-it        (Google Gemma via Groq)
        """
        load_dotenv()

        
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "Groq SDK not installed.\n"
                "Run: pip install groq"
            )

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found in environment.\n"
                "Get your free key at: https://console.groq.com\n"
                "Then add to .env file:  GROQ_API_KEY=gsk_your_key_here"
            )

        self.groq_client = Groq(api_key=api_key)
        self.model_name = model_name
        logger.info(f"Groq generator initialized: {model_name}")

    def _init_openai(self, model_name: str) -> None:
        """Initialize OpenAI client (paid — requires billing)."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Run: pip install openai")

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not found. Set it in your .env file."
            )
        self.openai_client = OpenAI(api_key=api_key)
        self.model_name = model_name
        logger.info(f"OpenAI generator initialized: {model_name}")

    def _init_huggingface(self, model_name: str) -> None:
        """
        Initialize HuggingFace pipeline.
        Runs 100% locally — no API key, no internet needed after first download.
        Answer quality is lower than cloud LLMs but always works offline.
        """
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError("Run: pip install transformers torch")

        logger.info(f"Loading HuggingFace model: {model_name} (may take a minute on first run)...")
        self.hf_pipeline = pipeline(
            "text2text-generation",
            model=model_name,
            max_new_tokens=self.max_tokens,
        )
        self.model_name = model_name
        logger.info(f"HuggingFace generator initialized: {model_name}")

    # ── Main Generate Method ──────────────────────────────────────────────────

    def generate(
        self,
        question: str,
        retrieved_chunks: List[Dict],
    ) -> Dict[str, str]:
        """
        Generate a grounded answer from the question and retrieved context.

        Args:
            question         : User's natural language question
            retrieved_chunks : List of chunk dicts from the retriever

        Returns:
            Dict with keys:
              - answer  : Generated answer string
              - prompt  : The full prompt sent to the LLM (for explainability)
              - context : The joined context string
        """
        context = self._build_context(retrieved_chunks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

        if self.provider == "groq":
            answer = self._generate_groq(prompt)
        elif self.provider == "openai":
            answer = self._generate_openai(prompt)
        else:
            answer = self._generate_huggingface(prompt)

        return {
            "answer": answer,
            "prompt": prompt,
            "context": context,
        }

    # ── Provider-specific generation ──────────────────────────────────────────

    def _generate_groq(self, prompt: str) -> str:
        """Call Groq API — free, fast Llama 3 inference."""
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Groq generation error: {e}")
            raise

    def _generate_openai(self, prompt: str) -> str:
        """Call OpenAI Chat Completions API."""
        response = self.openai_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content.strip()

    def _generate_huggingface(self, prompt: str) -> str:
        """Run inference with local HuggingFace model."""
        result = self.hf_pipeline(prompt, max_new_tokens=self.max_tokens)
        return result[0]["generated_text"].strip()

    # ── Helper ────────────────────────────────────────────────────────────────

    def _build_context(self, chunks: List[Dict]) -> str:
        """
        Join retrieved chunks into a numbered context string for the prompt.

        Args:
            chunks : List of chunk dicts (must have "text" key)

        Returns:
            Formatted multi-source context string
        """
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"[Source {i}]\n{chunk['text']}")
        return "\n\n".join(parts)