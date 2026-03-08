import os
from ingest import ingest_document

def load_and_ingest():
    docs_dir = "./docs"
    
    # Simple chunking logic: 1000 characters with 100 overlap
    chunk_size = 1000
    overlap = 100

    for filename in os.listdir(docs_dir):
        if filename.endswith(".txt") or filename.endswith(".md"):
            with open(os.path.join(docs_dir, filename), 'r') as f:
                content = f.read()
                
                # Manual Chunking Loop
                for i in range(0, len(content), chunk_size - overlap):
                    chunk = content[i : i + chunk_size]
                    ingest_document(chunk)
                    
    print("Ingestion Complete. Graph and Vector stores are populated.")

if __name__ == "__main__":
    load_and_ingest()