from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from typing import List, Dict
import chromadb
from sentence_transformers import SentenceTransformer
import PyPDF2
import io
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import uuid

# -------------------- APP SETUP --------------------
app = FastAPI(title="Legal RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- INIT --------------------
client = chromadb.PersistentClient(path="./chroma_db")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ Load OpenAI key safely
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    print("⚠️ WARNING: OPENAI_API_KEY is not set!")

openai_client = OpenAI(api_key=OPENAI_API_KEY)

# -------------------- SCHEMAS --------------------
class QueryRequest(BaseModel):
    question: str
    collection_id: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    confidence: float


# -------------------- HELPERS --------------------
def get_collection(collection_id: str):
    return client.get_or_create_collection(name=collection_id)


# -------------------- 📤 UPLOAD --------------------
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files allowed")

        collection_id = str(uuid.uuid4())

        pdf_reader = PyPDF2.PdfReader(io.BytesIO(await file.read()))
        text = ""

        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

        # ✅ Handle empty PDFs
        if not text.strip():
            raise HTTPException(status_code=400, detail="PDF has no readable text")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_text(text)

        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks created from document")

        embeddings = embedding_model.encode(chunks).tolist()

        collection = get_collection(collection_id)

        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": file.filename, "chunk": i} for i in range(len(chunks))],
            ids=[f"{collection_id}_{i}" for i in range(len(chunks))]
        )

        return {
            "collection_id": collection_id,
            "chunks": len(chunks),
            "filename": file.filename
        }

    except Exception as e:
        print("🔥 UPLOAD ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))


# -------------------- 🔍 QUERY --------------------
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    try:
        print("\n🔍 Incoming query:", request.question)
        print("📦 Collection ID:", request.collection_id)

        # ✅ Validation
        if not request.collection_id:
            raise HTTPException(status_code=400, detail="Collection ID missing")

        if not request.question:
            raise HTTPException(status_code=400, detail="Question missing")

        if not OPENAI_API_KEY:
            raise HTTPException(status_code=500, detail="OpenAI API key not set")

        collection = get_collection(request.collection_id)

        # ✅ FIX: Use embeddings instead of query_texts
        query_embedding = embedding_model.encode([request.question]).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=5
        )

        print("📊 Raw results:", results)

        # ✅ Safety checks
        if not results or "documents" not in results:
            raise HTTPException(status_code=404, detail="No documents found")

        docs = results["documents"][0]

        if not docs:
            return QueryResponse(
                answer="No relevant information found.",
                sources=[],
                confidence=0.0
            )

        context = "\n\n".join(docs)

        # ✅ OpenAI call
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "You are a legal assistant. Answer ONLY from provided context."
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{request.question}"
                }
            ]
        )

        answer = completion.choices[0].message.content

        # ✅ Format sources
        sources = []
        for doc, meta, doc_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["ids"][0]
        ):
            sources.append({
                "content": doc,
                "metadata": meta,
                "id": doc_id
            })

        confidence = min(1.0, len(docs) * 0.2)

        return QueryResponse(
            answer=answer.strip(),
            sources=sources,
            confidence=confidence
        )

    except Exception as e:
        print("🔥 QUERY ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))


# -------------------- RUN --------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)