import os
import time
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv
from ingest import load_and_chunk_pdfs

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./sap_chroma_db")
collection = chroma_client.get_or_create_collection(name="sap_documents")

def build_vector_database():
    chunks = load_and_chunk_pdfs("data")
    
    # Check how many chunks are ALREADY saved so we don't repeat work
    already_saved = collection.count()
    print(f"Total chunks: {len(chunks)} | Already saved: {already_saved}")
    
    if already_saved >= len(chunks):
        print("All chunks are already embedded and saved!")
        return

    # Start right where it left off, in batches of 100
    batch_size = 100
    for i in range(already_saved, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        texts = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]
        ids = [f"chunk_{i + j}" for j in range(len(batch))]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )
        
        embeddings = [emb.values for emb in response.embeddings]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"Saved chunks {i + 1} to {min(i + batch_size, len(chunks))}...")
        
        # Pause 65 seconds after each batch of 100 to stay under the 100/min free tier cap
        if i + batch_size < len(chunks):
            print("Pausing 65 seconds for free-tier rate limit...")
            time.sleep(65)

    print("\nSuccess! Your SAP Vector Database is completely built and saved.")

if __name__ == "__main__":
    build_vector_database()
