import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Point to the folder containing your SAP PDFs
DATA_FOLDER = "data"

def load_and_chunk_pdfs(folder_path):
    all_chunks = []
    
    # Configure the text splitter (1,000 characters per chunk, 150-character overlap)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    # Loop through every PDF in the data folder
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            print(f"Reading: {filename}...")
            
            reader = PdfReader(file_path)
            
            # Extract text page-by-page so we keep exact page citations
            for page_num, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text()
                
                if raw_text:
                    # Break the page into smaller chunks
                    chunks = text_splitter.split_text(raw_text)
                    
                    # Attach metadata (source file + page number) to every chunk
                    for chunk in chunks:
                        all_chunks.append({
                            "text": chunk,
                            "metadata": {
                                "source": filename,
                                "page": page_num
                            }
                        })
                        
    return all_chunks

if __name__ == "__main__":
    chunks = load_and_chunk_pdfs(DATA_FOLDER)
    print(f"\nSuccess! Extracted and split {len(chunks)} total text chunks.")
    
    # Print a sample chunk to verify metadata tracking works
    if chunks:
        print("\n--- SAMPLE CHUNK ---")
        print(f"Source: {chunks[0]['metadata']['source']} | Page: {chunks[0]['metadata']['page']}")
        print(f"Text Preview: {chunks[0]['text'][:300]}...")
