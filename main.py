"""
main.py — Customer Support Assistant CLI
The main entry point for the RAG-based chatbot.

Usage:
  python main.py

Prerequisites:
  1. Set OPENAI_API_KEY in your .env file
  2. Run ingest.py first to load your PDF knowledge base
"""

import os
import uuid
import sys
from dotenv import load_dotenv


# Load environment variables from .env
load_dotenv()

# Check for API key early
if not os.getenv("GROQ_API_KEY"):
    print("Error: GROQ_API_KEY not found.")
    sys.exit(1)

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))
from workflow import run_query

# ── Banner ──────────────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════╗
║      RAG Customer Support Assistant  v1.0                ║
║      Powered by LangGraph + ChromaDB + Groq            ║
║      Type 'quit' or 'exit' to stop                       ║
╚══════════════════════════════════════════════════════════╝
"""


def print_response(result: dict):
    """Pretty-print the assistant's response."""
    answer     = result["answer"]
    confidence = result["confidence"]
    escalated  = result["escalated"]

    print("\n" + "─"*60)
    if escalated:
        print(f"🔴  [ESCALATED TO HUMAN AGENT]")
    else:
        bar = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
        print(f"🟢  Confidence: [{bar}] {confidence:.0%}")

    print(f"\n{answer}")
    print("─"*60 + "\n")


def main():
    print(BANNER)
    session_id = str(uuid.uuid4())[:8]
    print(f"Session ID: {session_id}\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  Goodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "bye", "q"):
            print("👋  Goodbye!")
            break

        print("⏳  Thinking …")
        result = run_query(query, session_id=session_id)
        print_response(result)


if __name__ == "__main__":
    main()
