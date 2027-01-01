import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./sap_chroma_db")
collection = chroma_client.get_collection(name="sap_documents")

def search_sap_docs(question):
    print(f"\nSaved chunks in database: {collection.count()}")
    print(f"Question: {question}\n" + "-"*50)
    
    q_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_embedding = q_response.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    for idx in range(len(results["documents"][0])):
        doc = results["documents"][0][idx]
        meta = results["metadatas"][0][idx]
        print(f"[Result {idx+1}] Source: {meta['source']} | Page: {meta['page']}")
        print(f"{doc[:300]}...\n")

if __name__ == "__main__":
    search_sap_docs("What are SAP's key growth drivers for cloud revenue and Joule AI?")
