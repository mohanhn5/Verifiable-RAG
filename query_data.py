from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Configuration
DB_PATH = "chroma_db"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def query_rag(query_text):
    # 1. Connect to the Database
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)

    # 2. Search for the top 3 most relevant chunks
    results = db.similarity_search_with_score(query_text, k=3)

    # 3. Combine the text from those chunks
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    # 4. Create the Prompt
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.invoke({"context": context_text, "question": query_text})
    
    # 5. Get Answer from Mistral
    model = ChatOllama(model="mistral")
    response = model.invoke(prompt)

    # 6. Extract Page Numbers (The "Verifiable" part)
    sources = [doc.metadata.get("start_index", "Unknown") for doc, _score in results]
    # Note: Depending on how the PDF was read, metadata might store page numbers 
    # as "page" or "start_index". We can check both.
    
    return response.content, sources

if __name__ == "__main__":
    # Test it out!
    print("🤖 AI is thinking...")
    answer, sources = query_rag("What is this document about?")
    print(f"\nAnswer: {answer}")
    print(f"\nSources (approx location): {sources}")