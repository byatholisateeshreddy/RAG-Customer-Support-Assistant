# 🤖 RAG Customer Support Assistant

A Retrieval-Augmented Generation (RAG) based AI Customer Support Assistant built using LangGraph, ChromaDB, HuggingFace Embeddings, Groq Llama 3.1, and Streamlit.

This project simulates an intelligent customer support system capable of:
- retrieving relevant information from a PDF knowledge base
- generating AI-powered answers
- escalating sensitive or low-confidence queries to a human agent

---

# 🚀 Features

- Retrieval-Augmented Generation (RAG)
- PDF Knowledge Base Ingestion
- ChromaDB Vector Database
- HuggingFace Sentence Transformer Embeddings
- Groq Llama 3.1 Integration
- LangGraph Workflow Orchestration
- Human-in-the-Loop (HITL) Escalation
- Streamlit Web Interface
- Confidence-Based Routing
- Escalation Logging System

---

# 🏗️ Architecture

```plaintext
User Query
    ↓
Streamlit UI
    ↓
LangGraph Workflow
    ↓
Retriever (ChromaDB)
    ↓
Relevant Context Chunks
    ↓
Groq Llama 3.1 LLM
    ↓
Generated Response
    ↓
Confidence Evaluation
    ↓
├── Normal Response
└── Human Escalation
```

---

# 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Workflow Engine | LangGraph |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace |
| LLM | Groq Llama 3.1 |
| Document Loader | PyPDFLoader |
| Language | Python |

---

# 📂 Project Structure

```plaintext
RAG_Project/
│
├── app.py
├── ingest.py
├── retriever.py
├── generator.py
├── workflow.py
├── main.py
├── requirements.txt
├── README.md
├── .env
│
├── data/
│   └── knowledge_base.pdf
│
├── chroma_db/
├── logs/
│
├── docs/
│   ├── HLD.docx
│   ├── LLD.docx
│   └── TechnicalDocumentation.docx
│
└── screenshots/
```

---

# ⚙️ Installation Guide

## 1. Clone Repository

```bash
git clone <your-github-repo-link>
cd RAG_Project
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

---

## 3. Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Setup Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

# 📥 Ingest PDF Knowledge Base

Run:

```bash
python ingest.py data/knowledge_base.pdf
```

Expected Output:

```plaintext
[1/4] Loading PDF
[2/4] Chunking text
[3/4] Generating embeddings
[4/4] Persisted chunks

✅ Ingestion complete
```

---

# ▶️ Run Streamlit Application

```bash
streamlit run app.py
```

Application opens at:

```plaintext
http://localhost:8501
```

---

# 💬 Example Queries

## Normal Query

```plaintext
What is refund policy?
```

---

## Shipping Query

```plaintext
What is shipping time?
```

---

## Escalation Query

```plaintext
I want legal compensation
```

---

# 🔄 Workflow Explanation

## Step 1 — User Query

The user enters a question through the Streamlit interface.

---

## Step 2 — Retrieval

Relevant document chunks are retrieved from ChromaDB using vector similarity search.

---

## Step 3 — Context Building

Retrieved chunks are formatted into a context prompt.

---

## Step 4 — Answer Generation

Groq Llama 3.1 generates a contextual response.

---

## Step 5 — Confidence Evaluation

The system calculates retrieval confidence.

---

## Step 6 — Conditional Routing

- High confidence → AI response
- Low confidence / sensitive query → Human escalation

---

# 🚨 Human-in-the-Loop (HITL)

Sensitive queries are escalated to a human agent based on:

- low retrieval confidence
- legal keywords
- compensation requests
- complaints
- emergency-related terms

Escalations are logged into:

```plaintext
logs/escalations.jsonl
```

---

# 📸 Screenshots

Add screenshots here:

- Home Screen
- AI Response
- HITL Escalation
- Folder Structure
- Terminal Output

---

# 📈 Future Improvements

- Multi-PDF support
- Conversation memory
- Voice assistant integration
- Cloud deployment
- Authentication system
- Admin analytics dashboard
- Multi-agent workflows

---

# 🧠 Key Learnings

Through this project, I learned:

- Retrieval-Augmented Generation (RAG)
- Vector Databases
- Embedding Models
- LangGraph Workflow Design
- Human-in-the-Loop Systems
- LLM Integration
- Streamlit Deployment
- AI Workflow Debugging

---

# 🎯 Internship Project Outcome

This project demonstrates:

- end-to-end GenAI workflow implementation
- practical RAG architecture
- intelligent query routing
- real-world AI support system design
- modular backend engineering

--- 
