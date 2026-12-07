import os
from fastapi import FastAPI, Depends, HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from llama_cpp import Llama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

# Create FastAPI app
app = FastAPI(title="Oziy AI Personal RAG Assistant API", version="1.0")

# Security setup (using a mock API Key for verification)
API_KEY = os.environ.get("OZIY_API_KEY", "oziy_super_secret_key_1337")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def verify_api_key(api_key_header_value: str = Security(api_key_header)):
    if api_key_header_value != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API Key"
        )
    return api_key_header_value

# Global instances
llm_gguf = None
tokenizer = None
retriever = None

@app.on_event("startup")
def startup_event():
    global llm_gguf, tokenizer, retriever
    print("Loading knowledge documents and preparing database...")
    
    pdf_paths = [
        "oziy_ai/data/ozodbek_knowledge_base.pdf",
        "oziy_ai/data/personal_knowledge_dataset_ozodbek.pdf"
    ]
    
    documents = []
    for path in pdf_paths:
        if os.path.exists(path):
            loader = PyPDFLoader(path)
            documents.extend(loader.load())
            
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    print("Loading tokenizer and GGUF model...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    llm_gguf = Llama(
        model_path="oziy_ai/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        n_ctx=2048,
        n_threads=2
    )
    print("Service startup complete!")

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    answer: str

@app.post("/ask", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
def ask_question(request: QueryRequest):
    global llm_gguf, tokenizer, retriever
    if not llm_gguf or not retriever:
        raise HTTPException(status_code=500, detail="Models or retriever not initialized.")
        
    # Retrieve context
    docs = retriever.invoke(request.question)
    context = "\n\n".join(doc.page_content for doc in docs)
    
    # System template integration
    messages = [
        {
            "role": "system",
            "content": (
                "You are a highly capable AI assistant representing Ozodbek. "
                "Answer the question clearly and accurately based only on the provided context. "
                "Keep your answers short, concise, and professional."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {request.question}"
        }
    ]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # Generate
    output = llm_gguf(
        prompt,
        max_tokens=256,
        temperature=0.3,
        stop=["<|im_end|>", "<|endoftext|>"]
    )
    
    answer = output["choices"][0]["text"].strip()
    return QueryResponse(question=request.question, answer=answer)
