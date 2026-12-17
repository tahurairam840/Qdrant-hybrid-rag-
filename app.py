
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode
)
from langchain_google_genai import ChatGoogleGenerativeAI


# 1. Load Gemini API Key
load_dotenv("secrets.env")

api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🤖"
)

st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Pre-built Qdrant DB (Dense + BM25) + Gemini Flash")

# Check API Key
if not api_key:
    st.error("Gemini API Key not found. Please check your secrets.env file.")
    st.stop()


# 2. Connect to Qdrant Database
@st.cache_resource
def load_retriever():

    dense_embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    qdrant = QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path="./qdrant_db",
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID,
    )

    return qdrant


# 3. Initialize Qdrant and Gemini
try:
    qdrant = load_retriever()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0,
        google_api_key=api_key
    )

    st.success("Gemini API and Qdrant connected successfully!")

except Exception as e:
    st.error(f"Connection Error: {e}")
    st.stop()


# 4. Ask Question
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers?"
)


# 5. Generate Answer
if st.button("Ask") and query:

    with st.spinner("Searching Qdrant Hybrid DB..."):

        try:
            relevant_docs = qdrant.similarity_search(
                query,
                k=3
            )

            context = "\n\n".join(
                [doc.page_content for doc in relevant_docs]
            )

            prompt = f"""
            Answer in clean Markdown using ONLY this context.

            Context:
            {context}

            Question:
            {query}
            """

            response = llm.invoke(prompt)

            answer = response.content

            if isinstance(answer, list):
                answer = "\n".join(
                    item.get("text", "")
                    for item in answer
                    if isinstance(item, dict)
                )

            st.markdown("### Answer")
            st.markdown(answer)

            with st.expander("View Retrieved Hybrid Chunks"):

                for i, doc in enumerate(relevant_docs, 1):

                    st.markdown(f"**Chunk {i}:**")
                    st.write(doc.page_content)

        except Exception as e:
            st.error(f"Error while generating answer: {e}")
