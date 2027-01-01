import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# 1. Load API key and connect to your saved ChromaDB
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./sap_chroma_db")
collection = chroma_client.get_collection(name="sap_documents")

# 2. Define strict Enterprise AI Guardrails (prevents hallucinations)
SYSTEM_PROMPT = """
You are a senior SAP Enterprise Strategy & Financial Analyst assistant.
Your job is to answer user questions strictly using ONLY the provided SAP document excerpts.

RULES:
1. Do NOT use outside knowledge or guess.
2. Every key claim or number MUST include an inline citation in this exact format: [Source: filename.pdf, Page X].
3. If the provided context does not contain enough information to answer the question, respond ONLY with:
   "I cannot verify this from the provided SAP records."
4. Keep your tone executive, concise, and structured with bullet points where helpful.
"""

def ask_sap_analyst(question, top_k=5):
    # Step A: Convert the user's question into a search embedding
    q_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_embedding = q_response.embeddings[0].values

    # Step B: Retrieve the top 5 most relevant chunks from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    # Step C: Package the retrieved chunks + page citations for Gemini to read
    context_blocks = []
    sources_used = []
    for idx in range(len(results["documents"][0])):
        doc = results["documents"][0][idx]
        meta = results["metadatas"][0][idx]
        source_label = f"{meta['source']} (Page {meta['page']})"
        sources_used.append(source_label)
        context_blocks.append(f"--- EXCERPT {idx+1} | Source: {meta['source']} | Page: {meta['page']} ---\n{doc}")

    combined_context = "\n\n".join(context_blocks)

    # Step D: Ask Gemini 2.5 Flash to synthesize the answer under strict guardrails
    user_prompt = f"""
    CONTEXT EXCERPTS:
    {combined_context}

    USER QUESTION:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1  # Low temperature keeps answers factual and deterministic
        )
    )

    return response.text, sources_used

if __name__ == "__main__":
    # Test 1: Real SAP Strategy Question
    q1 = "What is SAP's 2026 cloud revenue outlook and how do Joule and Business Data Cloud drive growth?"
    print(f"\nQUESTION 1: {q1}\n" + "="*60)
    ans1, _ = ask_sap_analyst(q1)
    print(ans1)

    # Test 2: Hallucination / Trick Question (Not in the PDFs)
    q2 = "What will SAP's exact stock price be next Tuesday?"
    print(f"\nQUESTION 2 (GUARDRAIL TEST): {q2}\n" + "="*60)
    ans2, _ = ask_sap_analyst(q2)
    print(ans2)
