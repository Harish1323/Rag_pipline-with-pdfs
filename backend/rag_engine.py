from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from typing import List, Tuple, Dict, Any

class RAGEngine:
    def __init__(self):
        """Initialize the RAG engine with Gemini Flash model and prompt templates"""
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0,
            convert_system_message_to_human=True 
        )
        
        # Build prompt template
        template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer. 
Answer should be in 5 sentences. Keep the answer as concise as possible. 
Always say "thanks for asking!" at the end of the answer.

Context:
{context}

Question: {question}

Helpful Answer:"""

        self.qa_chain_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        
        self.vector_store = None
        self.qa_chain = None
        self.qa_chain_mmr = None
    
    def set_vector_store(self, vector_store):
        """Set the vector store for document retrieval"""
        self.vector_store = vector_store
        if vector_store:
            # Create standard retrieval chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                retriever=vector_store.as_retriever(
                    search_kwargs={"k": 10}  # Retrieve top 3 most relevant chunks
                ),
                return_source_documents=True,
                chain_type_kwargs={"prompt": self.qa_chain_prompt}
            )
            
            # Create MMR retrieval chain for diverse results
            self.qa_chain_mmr = RetrievalQA.from_chain_type(
                llm=self.llm,
                retriever=vector_store.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
                ),
                return_source_documents=True,
                chain_type_kwargs={"prompt": self.qa_chain_prompt}
            )
    
    async def get_answer(self, question: str, use_mmr: bool = False) -> Tuple[str, List[Dict[str, Any]]]:
        """Get answer to a question using RAG"""
        try:
            if not self.qa_chain:
                return "No documents have been uploaded yet. Please upload some PDF documents first.", []
            
            # Choose which chain to use
            chain = self.qa_chain_mmr if use_mmr and self.qa_chain_mmr else self.qa_chain
            
            # Get answer using the chain
            result = chain({"query": question})
            
            # Extract answer
            answer = result["result"]
            
            # Prepare source information
            sources = self._prepare_sources(result.get("source_documents", []))
            
            return answer, sources
            
        except Exception as e:
            print(f"Error in RAG engine: {e}")
            # Fallback to direct vector search
            try:
                return await self._fallback_search(question)
            except Exception as e2:
                return f"An error occurred while processing your question: {str(e)}", []
    
    async def _fallback_search(self, question: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Fallback search method using direct vector store queries"""
        if not self.vector_store:
            return "No vector store available", []
        
        try:
            # Try MMR search first
            results = self.vector_store.max_marginal_relevance_search(
                question, k=3, fetch_k=15, lambda_mult=0.5
            )
            search_type = "MMR"
        except Exception as e:
            print(f"MMR Search error: {e}")
            # Fallback to simple similarity search
            try:
                results = self.vector_store.similarity_search(question, k=3)
                search_type = "Similarity"
            except Exception as e2:
                print(f"Similarity search also failed: {e2}")
                return f"Search failed: {str(e2)}", []
        
        if not results:
            return "I couldn't find any relevant information in the uploaded documents to answer your question.", []
        
        # Prepare context from search results
        context_parts = []
        for i, doc in enumerate(results):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")
            context_parts.append(f"Document {i+1} ({source}, page {page}):\n{doc.page_content}")
        
        context = "\n\n".join(context_parts)
        
        # Generate answer using LLM directly
        prompt = self.qa_chain_prompt.format(context=context, question=question)
        
        try:
            response = await self.llm.ainvoke(prompt)
            answer = response.content + f" (Using {search_type} search)"
        except Exception as e:
            answer = f"Found relevant content but couldn't generate answer: {str(e)}"
        
        # Prepare sources
        sources = self._prepare_sources(results)
        
        return answer, sources
    
    def _prepare_sources(self, documents) -> List[Dict[str, Any]]:
        """Prepare source information for the answer"""
        sources = []
        for doc in documents:
            source_info = {
                "filename": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "Unknown"),
                "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            }
            sources.append(source_info)
        
        return sources
    
    def get_document_count(self) -> int:
        """Get the number of documents in the vector store"""
        if self.vector_store:
            try:
                collection = self.vector_store.get()
                return len(collection["ids"]) if collection.get("ids") else 0
            except Exception as e:
                print(f"Error getting document count: {e}")
                return 0
        return 0
    
    def test_retrieval(self, question: str) -> Dict[str, Any]:
        """Test retrieval without generating answer - useful for debugging"""
        if not self.vector_store:
            return {"error": "No vector store available"}
        
        results = {
            "question": question,
            "mmr_results": [],
            "similarity_results": [],
            "error": None
        }
        
        try:
            # Test MMR search
            mmr_docs = self.vector_store.max_marginal_relevance_search(
                question, k=3, fetch_k=15, lambda_mult=0.5
            )
            results["mmr_results"] = [
                {
                    "page": doc.metadata.get("page", "NA"),
                    "source": doc.metadata.get("source", "Unknown"),
                    "content_preview": doc.page_content[:200] + "..."
                }
                for doc in mmr_docs
            ]
        except Exception as e:
            results["mmr_error"] = str(e)
        
        try:
            # Test similarity search
            sim_docs = self.vector_store.similarity_search(question, k=3)
            results["similarity_results"] = [
                {
                    "page": doc.metadata.get("page", "NA"),
                    "source": doc.metadata.get("source", "Unknown"),
                    "content_preview": doc.page_content[:200] + "..."
                }
                for doc in sim_docs
            ]
        except Exception as e:
            results["similarity_error"] = str(e)
        
        return results