# SAP Enterprise Document Q&A Assistant (Applied RAG)

An enterprise Retrieval-Augmented Generation (RAG) web application built to query SAP's official financial filings (2025 Integrated Report, Q3 2026 Quarterly Statement) and Business AI / Joule whitepapers with strict anti-hallucination guardrails.

## Key Features
- **Document Ingestion & Chunking (`ingest.py`):** Parses multi-hundred-page corporate PDFs into overlapping 1,000-character chunks while preserving exact document and page-number metadata.
- **Semantic Vector Search (`build_db.py` & `sap_chroma_db`):** Embeds text chunks via `gemini-embedding-001` and stores vectors locally in ChromaDB for millisecond semantic retrieval.
- **Enterprise AI Governance (`rag_engine.py`):** Uses `gemini-3.5-flash-lite` with deterministic temperature (`0.1`) and system prompt guardrails to enforce inline page citations and refuse unverified queries.
- **Interactive Analyst UI (`app.py`):** Streamlit web interface with one-click executive prompts and expandable source-page verification drawers.

## Tech Stack
- **Language:** Python 3
- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Database:** ChromaDB
- **PDF Processing:** PyPDF, LangChain Text Splitters
- **Frontend:** Streamlit
