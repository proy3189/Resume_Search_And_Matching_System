
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from rag_retriever_pipeline import RagRetriever
from vectore_store_chromadb import VectoreStore



class LLMRetriever:
    def __init__(self, api_key: str = None):
        "Initialize Groq LLM and Retriever"
        load_dotenv()
        #self.api_key = api_key if api_key else os.getenv("GROQ_API_KEY")
        

        print("GROQ API KEY::", self.api_key)

        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set. Please set it in environment variables or pass as argument.")
        
        #self.llm = ChatGroq(api_key=self.api_key, temperature=0.1, max_tokens=1024, model_name="Qwen3-30B") # 
        self.llm = ChatGroq(api_key=self.api_key, temperature=0.1, max_tokens=1024, model_name="openai/gpt-oss-120b") # 
        print("Groq LLM initialized successfully.")

    
    def generate_response(self, prompt: str) -> str:
        "Generate response from Groq LLM for the given prompt"
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            raise Exception(f"Error generating response from Groq LLM: {e}")
        
    def rag_simple(self, query: str, retriever, llm, top_k=3) -> str:
        "Generate response using RAG approach with retrieved documents"

        results = retriever.retrieve(query, top_k=top_k)
        print("RAG Retrieved Results::", results)
        #context = "\n\n".join([doc.page_content if hasattr(doc, "page_content") else doc["content"] for doc in results])
        context = results
        print("RAG CONTEXT::", context)
        if  not context:
            return "No relevant documents found for the query."
        
        prompt = f"""
                        You are an expert resume parser.

                        The text below may contain MULTIPLE resumes.

                        For EACH resume, extract the following fields.

                        Resume Text:
                        {context}

                        Return ONLY valid JSON as an ARRAY of objects. Each object should contain the following fields:
                        - Name
                        - Email (or null)
                        - Phone (or null)
                        - Skills (array)
                        If a field is missing, use null.
                        """
        return self.generate_response(prompt)



llm_retriever = LLMRetriever()
vec_store = VectoreStore()
vec_store._initialize_chromadb()
retriever = RagRetriever(vec_store)
response = llm_retriever.rag_simple("Give resume with python skill.", retriever, llm_retriever.llm, top_k=3)
print("FINAL Response:\n", response)