import os
import streamlit as st
from dotenv import load_dotenv
from rag import DEFAULT_RETRIEVAL_K, retrieve_and_generate_answer

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", layout="wide", initial_sidebar_state="expanded")
st.title("📄 RAG Chatbot")

# Sidebar Controls
st.sidebar.header("Configuration")
gemini_model_name = st.sidebar.text_input("Gemini Model Name", value="gemini-1.5-flash")

# Appearance (minimal)
st.sidebar.header("Appearance")
primary_color = st.sidebar.color_picker("Primary color", value="#6C63FF")
accent_color = st.sidebar.color_picker("Accent color", value="#00D1B2")

custom_css = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
  html, body, [data-testid="stAppViewContainer"], .stApp {{
    font-family: 'Poppins', sans-serif !important;
  }}
  .stButton > button {{
    background: {primary_color} !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    box-shadow: 0 6px 16px rgba(0,0,0,0.2);
  }}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Check if vector database exists
if not os.path.exists("./chroma_db") or len(os.listdir("./chroma_db")) == 0:
    st.error("⚠️ No vector database found!")
    st.info("""
    **To get started:**
    1. Place your PDF files in the `uploaded_pdfs` folder
    2. Run: `python create_vector_db.py`
    3. Come back and refresh this page
    """)
    st.stop()

# Q&A Chat
st.header("Ask a Question")
question = st.text_area("Type your question here", height=120, key="chat_question")
retrieval_k_chat = st.number_input(
    "Number of Chunks to Retrieve", min_value=1, max_value=20, value=DEFAULT_RETRIEVAL_K, key="chat_k"
)

if st.button("Get Answer", key="btn_get_answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        # API key is loaded from .env in the backend
        api_key = None
        answer, retrieved_chunks = retrieve_and_generate_answer(
            retrieval_query=question,
            gemini_model_name=gemini_model_name,
            k=retrieval_k_chat,
            api_key=api_key,
        )
        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Chunks"):
            for doc in retrieved_chunks:
                st.markdown(
                    f"**Source:** {doc.metadata.get('source', '-')}, Chunk ID: {doc.metadata.get('chunk_id', '-') }"
                )
                st.write(doc.page_content[:1000] + ("..." if len(doc.page_content) > 1000 else ""))

st.caption("Using Gemini for generation and sentence-transformers for embeddings")


