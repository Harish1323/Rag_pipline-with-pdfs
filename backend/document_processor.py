from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document
import os, re, hashlib, shutil
from pathlib import Path
from typing import List, Dict, Any

class DocumentProcessor:
    def __init__(self):
        """Initialize the document processor with embeddings and vector store"""
        # self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Improved text splitter with better separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,   
            chunk_overlap=50, 
            separators=["\n\n", "\n• ", "\n- ", "\n", " "],
            length_function=len,
        )
        self.vector_store = None
        self.documents = []
        
        # Create vector store directory
        self.vector_store_path = Path("vector_store")
        self.vector_store_path.mkdir(exist_ok=True)
        
        # Initialize or load existing vector store
        self._initialize_vector_store()
    
    def clean_directory(self, directory):
        """Clean directory with proper error handling"""
        if os.path.exists(directory):
            try:
                # Change permissions before deletion
                for root, dirs, files in os.walk(directory):
                    for d in dirs:
                        os.chmod(os.path.join(root, d), 0o777)
                    for f in files:
                        os.chmod(os.path.join(root, f), 0o777)
                shutil.rmtree(directory)
                print(f"Cleaned existing directory: {directory}")
            except Exception as e:
                print(f"Warning: Could not clean directory {directory}: {e}")
                # Try alternative approach
                try:
                    import tempfile
                    temp_dir = tempfile.mkdtemp()
                    self.vector_store_path = Path(temp_dir)
                    print(f"Using temporary directory: {self.vector_store_path}")
                except Exception as e2:
                    print(f"Could not create temp directory: {e2}")
                    raise
    
    def _initialize_vector_store(self):
        """Initialize or load existing vector store"""
        try:
            if self.vector_store_path.exists() and any(self.vector_store_path.iterdir()):
                # Load existing vector store
                self.vector_store = Chroma(
                    persist_directory=str(self.vector_store_path),
                    embedding_function=self.embeddings
                )
                print("Loaded existing vector store")
            else:
                # Create new vector store
                self.vector_store = Chroma(
                    persist_directory=str(self.vector_store_path),
                    embedding_function=self.embeddings
                )
                print("Created new vector store")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            # Create new vector store as fallback
            self.vector_store = Chroma(
                persist_directory=str(self.vector_store_path),
                embedding_function=self.embeddings
            )
    
    def clean_text(self, text: str) -> str:
        """Clean up noisy whitespace for better retrieval"""
        text = re.sub(r"\s+\n", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    
    def doc_id(self, doc: Document, idx: int, filename: str) -> str:
        """Generate deterministic IDs to prevent duplicates"""
        page = doc.metadata.get("page", 0)
        h = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
        stem = Path(filename).stem
        return f"{stem}_p{page}_c{idx}_{h}"
    
    async def process_document(self, file_path: str) -> bool:
        """Process a PDF document and add it to the vector store"""
        try:
            print(f"Processing document: {file_path}")
            
            # Load PDF
            loader = PyPDFLoader(file_path)
            raw_documents = loader.load()
            
            # Clean text content
            cleaned_docs = [
                Document(
                    page_content=self.clean_text(doc.page_content), 
                    metadata=doc.metadata
                ) for doc in raw_documents
            ]
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(cleaned_docs)
            
            # Generate deterministic IDs
            ids = [self.doc_id(chunk, i, file_path) for i, chunk in enumerate(chunks)]
            
            # Add metadata to chunks
            for chunk in chunks:
                chunk.metadata["source"] = Path(file_path).name
                chunk.metadata["file_path"] = file_path
            
            # Add chunks to vector store with IDs to prevent duplicates
            if self.vector_store is None:
                self._initialize_vector_store()
            
            try:
                # Try using from_documents for better reliability
                self.vector_store = Chroma.from_documents(
                    documents=chunks,
                    embedding=self.embeddings,
                    persist_directory=str(self.vector_store_path),
                    ids=ids
                )
                print(" Created vector store with from_documents")
            except Exception as e:
                print(f"from_documents failed: {e}, trying add_documents...")
                # Fallback approach
                try:
                    self.vector_store.add_documents(chunks, ids=ids)
                    self.vector_store.persist()
                except Exception as e2:
                    print(f"add_documents with IDs failed: {e2}, trying without IDs...")
                    self.vector_store.add_documents(chunks)
                    self.vector_store.persist()
            
            # Store document info
            doc_info = {
                "filename": Path(file_path).name,
                "file_path": file_path,
                "chunks": len(chunks),
                "processed": True
            }
            self.documents.append(doc_info)
            
            print(f"Successfully processed {len(chunks)} chunks from {file_path}")
            return True
            
        except Exception as e:
            print(f"Error processing document {file_path}: {e}")
            return False
    
    def list_processed_documents(self) -> List[Dict[str, Any]]:
        """List all processed documents"""
        return self.documents
    
    def get_vector_store(self):
        """Get the current vector store"""
        return self.vector_store
    
    def clear_vector_store(self):
        """Clear the vector store and documents"""
        try:
            if self.vector_store_path.exists():
                self.clean_directory(str(self.vector_store_path))
            self.vector_store_path.mkdir(exist_ok=True)
            self._initialize_vector_store()
            self.documents = []
            print("Vector store cleared successfully")
        except Exception as e:
            print(f"Error clearing vector store: {e}")