import argparse
import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# Configuration constants
CHROMA_PATH = "chroma_db"
DATA_PATH = "data"


def main():
    """
    Main function to manage the vector database.
    """
    # Check if the database should be cleared (using the --reset flag).
    parser = argparse.ArgumentParser(description="Manage RAG database indexing.")
    parser.add_argument("--reset", action="store_true", help="Reset the database (delete and recreate).")
    args = parser.parse_args()
    
    if args.reset:
        print("✨ Clearing Database (Reset Flag Active)")
        clear_database()

    # Create (or update) the data store.
    documents = load_documents()
    
    if not documents:
        print("✅ No documents found in data/ folder. Exiting.")
        return
        
    chunks = split_documents(documents)
    add_to_chroma(chunks)


def load_documents() -> list[Document]:
    """
    Loads all PDF documents from the DATA_PATH directory.
    """
    # Note: We use PyPDFDirectoryLoader which is why we didn't specify the file 
    # path in previous steps. It loads all PDFs in the directory.
    if not os.path.exists(DATA_PATH):
        print(f"❌ Data folder '{DATA_PATH}' not found.")
        return []
        
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    print(f"Loading documents from '{DATA_PATH}'...")
    return document_loader.load()


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Splits documents into smaller chunks for effective embedding and retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, # Increased chunk size slightly for better context
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def add_to_chroma(chunks: list[Document]):
    """
    Checks the existing database and only adds new/unseen chunks, identified by their unique ID.
    """
    # Load the existing database (or initialize if it doesn't exist).
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=OllamaEmbeddings(model="nomic-embed-text")
    )

    # Calculate unique IDs for all chunks.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Retrieve all IDs from the existing database.
    # Passing `include=[]` is faster as we only need the IDs.
    existing_items = db.get(include=[]) 
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Determine which chunks are new.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    # Add the new chunks to the database.
    if new_chunks:
        print(f"👉 Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        
        # Chroma's add_documents uses the IDs parameter for document upsertion/addition.
        db.add_documents(new_chunks, ids=new_chunk_ids)
        print("🎉 Database successfully updated.")
    else:
        print("✅ No new documents to add (Database is up-to-date).")


def calculate_chunk_ids(chunks: list[Document]) -> list[Document]:
    """
    Assigns unique, predictable IDs to each document chunk.
    ID format: {file_path}:{page_number}:{chunk_index}
    """
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        # Source is usually the file path (e.g., 'data/monopoly.pdf')
        source = chunk.metadata.get("source", "UNKNOWN")
        # Page is usually the 0-indexed page number
        page = chunk.metadata.get("page", 0) 
        
        current_page_id = f"{source}:{page}"

        # Logic to reset chunk index for new pages
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
            
        # Final unique ID
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add the ID to the chunk metadata for persistence
        chunk.metadata["id"] = chunk_id

    return chunks


def clear_database():
    """
    Deletes the ChromaDB directory entirely.
    """
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
        print(f"Directory '{CHROMA_PATH}' removed.")


if __name__ == "__main__":
    main()