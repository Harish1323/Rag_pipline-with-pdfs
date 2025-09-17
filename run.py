"""
Main entry point for the Document Search RAG System
"""

import os
import sys
from pathlib import Path

# Add backend directory to Python path
backend_dir = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_dir))

# Change to backend directory
os.chdir(backend_dir)

if __name__ == "__main__":
    try:
        # Import and run the FastAPI app
        from backend.main import app
        import uvicorn

        print("Google API Key:", os.getenv("GOOGLE_API_KEY"))
        print("🚀 Starting Document Search RAG System...")
        print("📚 Upload PDFs and ask questions about your documents!")
        print("🌐 Open your browser and go to: http://localhost:8000")
        print("⏹️  Press Ctrl+C to stop the server")
        print("-" * 50)
        
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("💡 Make sure you have installed all dependencies:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Error starting the application: {e}")
        sys.exit(1)