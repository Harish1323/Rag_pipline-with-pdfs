# Document Search RAG System

A powerful document search and question-answering system built with LangChain, Google Gemini AI, and FastAPI. Upload PDF documents and ask questions to get intelligent answers with source references.

## 🚀 Features

- **PDF Document Processing**: Upload and process multiple PDF documents
- **Intelligent Search**: Ask natural language questions about your documents
- **Source Citations**: Get answers with references to specific document sections
- **Modern UI**: Beautiful, responsive web interface with drag-and-drop file upload
- **Real-time Processing**: Instant document processing and search capabilities
- **Vector Storage**: Efficient document storage using Chroma vector database
- **Context-Aware Answers**: AI-powered responses based on document content

## 🏗️ Architecture

- **Backend**: FastAPI with async processing
- **AI Models**: Google Gemini 2.5 Flash for text generation and embeddings
- **Vector Database**: Chroma for document storage and retrieval
- **Document Processing**: LangChain with PyPDF for PDF text extraction
- **Frontend**: Modern HTML/CSS/JavaScript with responsive design

## 📋 Prerequisites

- Python 3.8+
- Google Gemini API key
- Modern web browser

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd document-reader-llm
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp config.env.example .env
   # Edit .env and add your Google Gemini API key and OPEN AI key
   ```

5. **Get Google Gemini API Key**
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Add it to your `.env` file

## 🚀 Usage

### Starting the Application

1. **Run the backend server**
   ```bash
   cd backend
   python main.py

   or quick start with run.py
   ```

2. **Open your browser**
   Navigate to `http://localhost:8000`

### Using the System

1. **Upload Documents**
   - Drag and drop PDF files or click to browse
   - Click "Process Documents" to upload and process
   - Wait for processing confirmation

2. **Ask Questions**
   - Type your question in the search box
   - Press Enter or click "Ask Question"
   - View the AI-generated answer with source references

3. **View Sources**
   - Each answer includes source document information
   - See filename, page number, and content preview
   - Track which documents contributed to each answer

## 🔧 Configuration

### Environment Variables

- `GOOGLE_API_KEY`: Your Google Gemini API key (required)
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)

### Model Configuration

The system uses:
- **Text Generation**: Gemini 2.5 Flash
- **Embeddings**: Google Embedding-001
- **Chunk Size**: 1000 characters with 200 character overlap
- **Retrieval**: Top 5 most relevant document chunks
