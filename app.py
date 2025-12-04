import streamlit as st
from query_data import query_rag

st.set_page_config(page_title="Verifiable RAG", page_icon="⚖️")

st.title("⚖️ Verifiable RAG Agent")
st.caption("This agent answers questions based ONLY on your PDF and cites its sources.")

# 1. Input Field
query = st.text_input("Ask a question about your document:")

# 2. Button Action
if query:
    with st.spinner("Thinking and searching the database..."):
        try:
            # Call your backend function
            answer, sources = query_rag(query)
            
            # Display Answer
            st.markdown("### 🤖 Answer")
            st.write(answer)
            
            # Display Citations (The "Trust" Feature)
            st.markdown("---")
            st.subheader("🔍 Sources & Evidence")
            for i, source in enumerate(sources):
                st.info(f"Source {i+1}: Found near character/page index {source}")
                
        except Exception as e:
            st.error(f"An error occurred: {e}")

st.markdown("---")
st.caption("Built with LangChain, Ollama (Mistral), and Streamlit.")