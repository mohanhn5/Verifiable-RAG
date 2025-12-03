import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# Configuration
DATA_PATH = "data"
DB_PATH = "chroma_db"

def main():
    # 1. Clean up old database (to avoid conflicts)
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    # 2. Check for PDF
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        
    pdf_files = [f for f in os.listdir(DATA_PATH) if f.endswith('.pdf')]
    if not pdf_files:
        print("❌ No PDF found in 'data' folder. Please add one.")
        return
    
    # 3. Load PDF
    pdf_path = os.path.join(DATA_PATH, pdf_files[0])
    print(f"Loading {pdf_files[0]}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # 4. Split Text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split {len(documents)} pages into {len(chunks)} chunks.")

    # 5. Save to ChromaDB (The Stable Database)
    print("Saving to ChromaDB... (this may take a moment)")
    db = Chroma.from_documents(
        documents=chunks, 
        embedding=OllamaEmbeddings(model="nomic-embed-text"),
        persist_directory=DB_PATH
    )
    print("🎉 Success! Database created.")

if __name__ == "__main__":
    main()