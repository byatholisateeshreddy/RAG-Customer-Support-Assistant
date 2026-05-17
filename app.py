import streamlit as st
from workflow import run_query

# Page config
st.set_page_config(
    page_title="RAG Customer Support Assistant",
    page_icon="🤖",
    layout="wide"
)

# Header
st.title("🤖 RAG Customer Support Assistant")
st.markdown("Powered by LangGraph + ChromaDB + Groq")

# Sidebar
st.sidebar.header("Project Information")

st.sidebar.markdown("""
### Tech Stack
- LangGraph
- ChromaDB
- HuggingFace Embeddings
- Groq Llama3
- Streamlit
- RAG Architecture
- HITL Escalation
""")

st.sidebar.markdown("---")
st.sidebar.success("Internship Project Demo")

# User input
query = st.text_input(
    "Ask your question:",
    placeholder="Example: What is refund policy?"
)

# Submit button
if st.button("Generate Response"):

    if not query.strip():
        st.warning("Please enter a valid question.")

    else:
        with st.spinner("Thinking..."):
            result = run_query(query)

        answer = result["answer"]
        confidence = result["confidence"]
        escalated = result["escalated"]

        st.markdown("---")

        # Escalation case
        if escalated:
            st.error("🚨 Escalated to Human Agent")
            st.write(answer)

        # Normal response
        else:
            st.success("✅ AI Generated Response")
            st.write(answer)

            st.progress(float(confidence))
            st.caption(f"Confidence Score: {confidence:.2f}")

# Footer
st.markdown("---")
st.caption("Built using Retrieval-Augmented Generation (RAG) + LangGraph")