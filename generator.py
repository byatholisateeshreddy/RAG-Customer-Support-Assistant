"""
generator.py — LLM Answer Generation Layer
Builds prompts from retrieved context and calls the LLM to generate answers.
Also computes a simple confidence score based on retrieval quality.
"""

import os
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# ── LLM Config ────────────────────────────────────────────────────────────────
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.2
MAX_TOKENS = 512

# Initialize Groq LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
)

SYSTEM_PROMPT = """
You are a helpful customer support assistant.

Answer the user's question using ONLY the context provided below.

If the context does not contain enough information to answer the question,
say exactly:
"I don't have enough information to answer that."

Be concise, factual, and friendly.
"""


def compute_confidence(chunks: List[Document]) -> float:
    """
    Heuristic confidence score (0.0 to 1.0)
    """

    n = len(chunks)

    if n == 0:
        return 0.0

    if n == 1:
        return 0.4

    if n == 2:
        return 0.7

    if n == 3:
        return 0.85

    return 1.0


def generate_answer(query: str, context: str) -> Tuple[str, float]:
    """
    Generate an answer from the LLM given the query and context.
    Returns:
        (answer_text, confidence_score)
    """

    # No context retrieved
    if not context.strip():
        return "I don't have enough information to answer that.", 0.0

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Context:\n{context}\n\nQuestion: {query}"
        ),
    ]

    response = llm.invoke(messages)

    answer = response.content.strip()

    # Detect uncertain answers
    uncertain_phrases = [
        "i don't have enough information",
        "not enough information",
        "i cannot answer",
        "no information",
    ]

    if any(p in answer.lower() for p in uncertain_phrases):
        return answer, 0.3

    return answer, 1.0


def should_escalate(confidence: float, query: str) -> bool:
    """
    Decide whether query should escalate to human agent.
    """

    ESCALATION_KEYWORDS = [
        "urgent",
        "legal",
        "lawsuit",
        "refund dispute",
        "compensation",
        "fraud",
        "abuse",
        "manager",
        "supervisor",
        "complaint",
        "threatening",
        "dying",
        "emergency",
    ]

    # Low confidence escalation
    if confidence < 0.3:
        return True

    # Keyword-based escalation
    for kw in ESCALATION_KEYWORDS:
        if kw in query.lower():
            return True

    return False