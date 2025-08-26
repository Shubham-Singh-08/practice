import os
from typing import List, Optional, Tuple

import google.generativeai as genai
from dotenv import load_dotenv
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# =========================
# CONFIGURATION
# =========================
PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "RAG"
DEFAULT_RETRIEVAL_K = 4

# Ensure directories exist
os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

# Load .env once at import
load_dotenv()

# Embeddings (CPU, no external service)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# =========================
# GENERATION (Gemini)
# =========================
def _configure_gemini(api_key: Optional[str]) -> Optional[str]:
    key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        return "Google API key not found. Provide via argument or set GOOGLE_API_KEY in environment."
    try:
        genai.configure(api_key=key)
        return None
    except Exception as exc:
        return f"Failed to configure Gemini: {exc}"


def retrieve_and_generate_answer(
    retrieval_query: str,
    gemini_model_name: str,
    k: int = DEFAULT_RETRIEVAL_K,
    sources: Optional[List[str]] = None,
    generation_instructions: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Query the existing vector database and generate answers using Gemini."""
    
    # Check if vector database exists
    if not os.path.exists(PERSIST_DIRECTORY) or len(os.listdir(PERSIST_DIRECTORY)) == 0:
        return "No vector database found. Please run 'python create_vector_db.py' first to index your PDFs.", []
    
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
    )

    search_kwargs = {"k": k}
    if sources:
        search_kwargs["filter"] = {"source": {"$in": sources}}

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs=search_kwargs)
    retrieved_docs = retriever.get_relevant_documents(retrieval_query)

    if not retrieved_docs:
        return "No relevant documents found in the index.", []

    context_text = "\n\n".join(
        [
            f"Chunk (source={doc.metadata.get('source', 'unknown')}, id={doc.metadata.get('chunk_id')}):\n{doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    system_prompt = (
        "You are Indina, a concise assistant. Answer strictly using the provided context. "
        "If context is insufficient, say so and ask for the minimum follow-up. "
        "Cite inline like [source:chunk] when applicable."
    )

    task_text = generation_instructions or retrieval_query
    user_prompt = f"###Context\n{context_text}\n\n###Task\n{task_text}"

    err = _configure_gemini(api_key)
    if err:
        return err, []

    try:
        model = genai.GenerativeModel(gemini_model_name, system_instruction=system_prompt)
        response = model.generate_content(user_prompt, generation_config={"temperature": 0})
        answer = (response.text or "").strip()
    except Exception as e:
        answer = f"Error calling Gemini API: {e}"

    return answer, retrieved_docs


