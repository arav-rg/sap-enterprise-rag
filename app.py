import streamlit as st
from rag_engine import ask_sap_analyst

# 1. Page configuration
st.set_page_config(
    page_title="SAP Enterprise AI Analyst",
    page_icon="📊",
    layout="wide"
)

# 2. Sidebar with project context & one-click sample questions
with st.sidebar:
    st.title("📊 SAP AI Analyst")
    st.markdown(
        "**Enterprise RAG Assistant** grounded strictly in SAP's official filings and Business AI whitepapers."
    )
    st.divider()
    st.subheader("Sample Analyst Prompts")
    sample_questions = [
        "What is SAP's 2026 cloud revenue outlook and how do Joule and Business Data Cloud drive growth?",
        "What are the primary risk factors highlighted in SAP's Integrated Report?",
        "How does SAP position Joule Agents across SAP and non-SAP systems?",
        "What will SAP's exact stock price be next Tuesday?"
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["selected_prompt"] = q

    st.divider()
    st.caption("Built with Python, ChromaDB, Gemini 3.5 Flash-Lite & Streamlit.")

# 3. Main Chat Header
st.title("SAP Enterprise Document Q&A Assistant")
st.markdown("Ask strategic, financial, or product questions. Every answer enforces **page-level source citations** and refuses unverified speculation.")

# 4. Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display prior messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"] and "cannot verify this" not in msg["content"].lower():
            with st.expander("📄 View Retrieved Document Pages"):
                for src in set(msg["sources"]):
                    st.write(f"- {src}")

# 5. Handle user input (either typed in chat box or clicked from sidebar)
prompt = st.chat_input("Ask a question about SAP's strategy, financials, or Joule AI...")
if "selected_prompt" in st.session_state:
    prompt = st.session_state.pop("selected_prompt")

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching SAP filings and verifying citations..."):
            answer, sources = ask_sap_analyst(prompt)
            st.markdown(answer)
            if sources and "cannot verify this" not in answer.lower():
                with st.expander("📄 View Retrieved Document Pages"):
                    for src in set(sources):
                        st.write(f"- {src}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
