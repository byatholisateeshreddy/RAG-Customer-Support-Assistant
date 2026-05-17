"""
workflow.py — LangGraph Graph-Based Workflow Engine
Defines the complete RAG pipeline as a stateful directed graph with:
  - Input Node       : validates and accepts user query
  - Retrieve Node    : fetches relevant chunks from ChromaDB
  - Generate Node    : calls LLM with retrieved context
  - Router           : conditional edge — auto-answer or escalate
  - Output Node      : formats and returns final answer
  - HITL Node        : Human-in-the-Loop escalation handler

Graph flow:
  input → retrieve → [router] → generate → output
                              ↘ hitl → output
"""

import json
import datetime
from typing import TypedDict, List, Optional
from langchain_core.documents import Document

# LangGraph
from langgraph.graph import StateGraph, END

# Local modules
from retriever  import retrieve_chunks, format_context
from generator  import generate_answer, compute_confidence, should_escalate

# ── State Schema ───────────────────────────────────────────────────────────────
class GraphState(TypedDict):
    """
    Shared state object passed between every node in the graph.
    Each node receives the full state and returns a partial dict to update it.
    """
    query:       str                    # Original user query
    chunks:      List[Document]         # Retrieved document chunks
    context:     str                    # Formatted context string
    answer:      str                    # Final answer to return to user
    confidence:  float                  # Confidence score (0.0–1.0)
    escalated:   bool                   # Whether HITL escalation was triggered
    escalation_reason: Optional[str]    # Why escalation was triggered
    session_id:  Optional[str]          # For logging / tracing


# ── Node Definitions ──────────────────────────────────────────────────────────

def input_node(state: GraphState) -> dict:
    """
    Node 1 — Input
    Validates the incoming query. Strips whitespace, checks it is non-empty.
    """
    query = state.get("query", "").strip()
    if not query:
        return {
            "query":      "",
            "answer":     "Please enter a valid question.",
            "confidence": 0.0,
            "escalated":  False,
            "chunks":     [],
            "context":    "",
            "escalation_reason": None,
        }
    return {"query": query}


def retrieve_node(state: GraphState) -> dict:
    """
    Node 2 — Retrieve
    Queries ChromaDB for the top-k most relevant document chunks.
    Builds the formatted context string for the LLM.
    """
    query  = state["query"]
    chunks = retrieve_chunks(query)
    context = format_context(chunks)
    confidence = compute_confidence(chunks)

    return {
        "chunks":     chunks,
        "context":    context,
        "confidence": confidence,
    }


def generate_node(state: GraphState) -> dict:
    """
    Node 3 — Generate
    Calls the LLM with the query + retrieved context.
    Updates the answer and refines the confidence score.
    """
    answer, llm_confidence = generate_answer(state["query"], state["context"])

    # Blend retrieval confidence with LLM confidence
    final_confidence = min(state["confidence"], llm_confidence) if llm_confidence < 1.0 else state["confidence"]

    return {
        "answer":     answer,
        "confidence": final_confidence,
        "escalated":  False,
    }


def hitl_node(state: GraphState) -> dict:
    """
    Node 4 — Human-in-the-Loop (HITL)
    Triggered when the router decides the query needs human handling.
    In production: sends to a ticketing system (Zendesk, Freshdesk, etc.)
    In this demo: prompts for input on the CLI and logs the escalation.
    """
    query  = state["query"]
    reason = state.get("escalation_reason", "low confidence or complex query")

    print("\n" + "="*60)
    print("🚨  ESCALATION TO HUMAN AGENT")
    print("="*60)
    print(f"Query   : {query}")
    print(f"Reason  : {reason}")
    print(f"Confidence score: {state.get('confidence', 0):.2f}")
    print("-"*60)

    # Log the escalation to a file
    _log_escalation(state)

    # Simulate human agent response (in production, this waits for an API callback)
    human_answer = input("👤 Human Agent — type your response: ").strip()
    if not human_answer:
        human_answer = "Our support team will contact you shortly via email."

    print("="*60 + "\n")

    return {
        "answer":    f"[Human Agent]: {human_answer}",
        "escalated": True,
    }


def output_node(state: GraphState) -> dict:
    """
    Node 5 — Output
    Final node. Formats and surfaces the answer.
    Adds metadata like escalation flag for downstream consumers.
    """
    return {
        "answer":    state["answer"],
        "escalated": state.get("escalated", False),
    }


# ── Router (Conditional Edge) ──────────────────────────────────────────────────

def router(state: GraphState) -> str:
    """
    Conditional routing function.
    Returns the name of the next node: "generate" or "hitl".
    """
    # Empty query was caught in input_node — skip directly to output
    if not state.get("query"):
        return END

    escalate = should_escalate(state["confidence"], state["query"])

    if escalate:
        # Set the reason before routing
        if state["confidence"] < 0.3:
            reason = f"Low retrieval confidence ({state['confidence']:.2f}) — insufficient context found"
        else:
            reason = "Query matched escalation keyword — requires human judgement"

        # Inject reason into state (LangGraph allows state mutation in the router
        # by returning a dict, but conditional edges must return a string node name.
        # We write reason directly — LangGraph merges it on next node entry.)
        state["escalation_reason"] = reason
        return "hitl"

    return "generate"


# ── Graph Construction ─────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Assemble the LangGraph StateGraph with all nodes and edges.
    Returns a compiled, runnable graph.
    """
    graph = StateGraph(GraphState)

    # Register nodes
    graph.add_node("input",    input_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("hitl",     hitl_node)
    graph.add_node("output",   output_node)

    # Entry point
    graph.set_entry_point("input")

    # Fixed edges
    graph.add_edge("input",    "retrieve")
    graph.add_edge("generate", "output")
    graph.add_edge("hitl",     "output")
    graph.add_edge("output",   END)

    # Conditional edge: retrieve → router → generate OR hitl
    graph.add_conditional_edges(
        "retrieve",
        router,
        {
            "generate": "generate",
            "hitl":     "hitl",
            END:        END,        # empty query shortcut
        },
    )

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────────

def run_query(query: str, session_id: str = None) -> dict:
    """
    Main entry point. Run a single query through the RAG pipeline.

    Args:
        query:      The user's question.
        session_id: Optional ID for logging/tracing.

    Returns:
        dict with keys: answer, confidence, escalated, escalation_reason
    """
    app = build_graph()

    initial_state: GraphState = {
        "query":             query,
        "chunks":            [],
        "context":           "",
        "answer":            "",
        "confidence":        0.0,
        "escalated":         False,
        "escalation_reason": None,
        "session_id":        session_id,
    }

    result = app.invoke(initial_state)
    return {
        "answer":            result.get("answer", ""),
        "confidence":        result.get("confidence", 0.0),
        "escalated":         result.get("escalated", False),
        "escalation_reason": result.get("escalation_reason"),
    }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _log_escalation(state: GraphState):
    """Append escalation details to a local log file."""
    import os
    os.makedirs("logs", exist_ok=True)
    log_entry = {
        "timestamp":  datetime.datetime.utcnow().isoformat() + "Z",
        "session_id": state.get("session_id"),
        "query":      state.get("query"),
        "confidence": state.get("confidence"),
        "reason":     state.get("escalation_reason"),
        "chunks_retrieved": len(state.get("chunks", [])),
    }
    with open("logs/escalations.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
