import os
from typing import List

from pypdf import PdfReader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# =========================
# CONFIGURATION
# =========================
UPLOAD_DIRECTORY = "./uploaded_pdfs"
PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "RAG"

# Ensure directories exist
os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

# Embeddings (CPU, no external service)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# =========================
# HELPERS (IO & INDEX)
# =========================
def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    reader = PdfReader(file_path)
    extracted_text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_text.append(page_text)
    return "\n".join(extracted_text)


def split_text_into_chunks(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """Split long text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def create_or_update_vectorstore(text_chunks: List[str], source_file_name: str) -> Chroma:
    """Create a new Chroma vectorstore or update an existing one."""
    documents = [
        Document(page_content=chunk, metadata={"source": source_file_name, "chunk_id": i})
        for i, chunk in enumerate(text_chunks)
    ]

    if not os.path.exists(PERSIST_DIRECTORY) or len(os.listdir(PERSIST_DIRECTORY)) == 0:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            collection_name=COLLECTION_NAME,
            persist_directory=PERSIST_DIRECTORY,
        )
    else:
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embedding_model,
        )
        vectorstore.add_documents(documents)

    # Chroma >=0.4 auto-persists, but calling persist() is harmless for older versions
    try:
        vectorstore.persist()
    except Exception:
        pass
    return vectorstore


def main():
    """Create vector database from PDFs in the upload directory."""
    print("🔍 Scanning for PDFs in upload directory...")
    
    # Check if upload directory exists and has PDFs
    if not os.path.exists(UPLOAD_DIRECTORY):
        print(f"❌ Upload directory '{UPLOAD_DIRECTORY}' not found!")
        return
    
    pdf_files = [f for f in os.listdir(UPLOAD_DIRECTORY) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"❌ No PDF files found in '{UPLOAD_DIRECTORY}'")
        print("Please place your PDF files in the 'uploaded_pdfs' folder and run this script again.")
        return
    
    print(f"📚 Found {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files:
        print(f"   - {pdf}")
    
    print("\n🚀 Starting indexing process...")
    
    for i, pdf_file in enumerate(pdf_files, 1):
        print(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_file}")
        
        try:
            # Full path to PDF
            pdf_path = os.path.join(UPLOAD_DIRECTORY, pdf_file)
            
            # Extract text
            print("   📖 Extracting text...")
            pdf_text = extract_text_from_pdf(pdf_path)
            
            if not pdf_text.strip():
                print(f"   ⚠️  No text found in {pdf_file}, skipping...")
                continue
            
            # Split into chunks
            print("   ✂️  Splitting into chunks...")
            chunks = split_text_into_chunks(pdf_text)
            print(f"   📝 Created {len(chunks)} text chunks")
            
            # Create/update vectorstore
            print("   🗄️  Creating vector database...")
            create_or_update_vectorstore(chunks, pdf_file)
            print(f"   ✅ Successfully indexed: {pdf_file}")
            
        except Exception as e:
            print(f"   ❌ Error processing {pdf_file}: {e}")
    
    print(f"\n🎉 Vector database creation complete!")
    print(f"📁 Database stored in: ./chroma_db")
    print(f"💡 You can now run 'streamlit run app.py' to query your documents!")

if __name__ == "__main__":
    main()
