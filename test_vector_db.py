from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =====================================================
# PDF PATH
# =====================================================

pdf_path = r"C:\Users\dell\Desktop\RAG\data\Spandana_D_Resume_fixed.pdf"
# =====================================================
# LOAD PDF
# =====================================================

docs = PDFLoader.load_pdf(pdf_path)

print("Pages loaded:", len(docs))


# =====================================================
# SPLIT DOCUMENT
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300
)

chunks = text_splitter.split_documents(docs)

print("Chunks created:", len(chunks))


# =====================================================
# SHOW SAMPLE CONTENT
# =====================================================

print("\n========== FIRST CHUNK ==========\n")

print(chunks[0].page_content[:2000])


# =====================================================
# CREATE VECTOR DATABASE
# =====================================================

db = VectorDB.create(chunks)

print("\n================================")
print("Database Created Successfully")
print("================================")