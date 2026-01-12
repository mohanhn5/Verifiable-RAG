import argparse
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Configuration
CHROMA_PATH = "chroma_db"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    # Create CLI interface for testing
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)

def query_rag(query_text: str):
    # 1. Prepare the DB (Directly initializing embedding function here)
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # 2. Search the DB
    results = db.similarity_search_with_score(query_text, k=3)

    # 3. Format Context
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # 4. Generate Response
    model = ChatOllama(model="mistral")
    response = model.invoke(prompt)

    # 5. Extract the Source IDs
    sources = [doc.metadata.get("id", None) for doc, _score in results]
    
    # Print for CLI debugging
    formatted_response = f"Response: {response.content}\nSources: {sources}"
    print(formatted_response)
    
    return response.content, sources

if __name__ == "__main__":
    main()