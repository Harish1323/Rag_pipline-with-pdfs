from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import shutil
from pathlib import Path
import tempfile
from typing import List
import uvicorn
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from rag_engine import RAGEngine

# Load environment variables
load_dotenv()

app = FastAPI(title="Document Search RAG System")

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize document processor and RAG engine
doc_processor = DocumentProcessor()
rag_engine = RAGEngine()

# Connect RAG engine to document processor's vector store
rag_engine.set_vector_store(doc_processor.get_vector_store())

# Create uploads directory if it doesn't exist
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with document upload and search interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a PDF document"""
    try:
        # Validate file type
        if not file.filename.lower().endswith('.pdf'):
            return {"error": "Only PDF files are supported"}
        
        # Save file temporarily
        temp_file_path = UPLOADS_DIR / file.filename
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the document
        success = await doc_processor.process_document(str(temp_file_path))
        
        if success:
            # Update RAG engine with new vector store
            rag_engine.set_vector_store(doc_processor.get_vector_store())
            
            return {
                "message": f"Document '{file.filename}' uploaded and processed successfully",
                "filename": file.filename
            }
        else:
            return {"error": "Failed to process document"}
            
    except Exception as e:
        return {"error": f"Error processing document: {str(e)}"}

@app.post("/search")
async def search_documents(query: str = Form(...)):
    """Search documents using RAG"""
    try:
        # Get answer from RAG engine
        answer, sources = await rag_engine.get_answer(query)
        
        return {
            "answer": answer,
            "sources": sources,
            "query": query
        }
    except Exception as e:
        return {"error": f"Error searching documents: {str(e)}"}

@app.get("/documents")
async def list_documents():
    """List all processed documents"""
    try:
        documents = doc_processor.list_processed_documents()
        return {"documents": documents}
    except Exception as e:
        return {"error": f"Error listing documents: {str(e)}"}

if __name__ == "__main__":
    test_query = "How can I automatically track developer work time using GitHub commits and VSCode activity linked to Linear issues?"

    try:
        query_vector = doc_processor.embeddings.embed_query(test_query)
        results = doc_processor.get_vector_store().similarity_search(test_query, k=2)

        print("\n=== Retrieval Debug ===")
        print("Query:", test_query)
        print("Embedding length:", len(query_vector))
        print("First 10 dims:", query_vector[:10])

        for i, r in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print("Content:", r.page_content[:300])  # preview first 300 chars
            print("Metadata:", r.metadata)
        print("=======================\n")

    except Exception as e:
        print("Error testing retrieval:", str(e))
        
    uvicorn.run(app, host="0.0.0.0", port=8000) 