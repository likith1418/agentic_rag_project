import shutil
import os
import traceback
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from agent import agent_app
from ingest import ingest_docs

app = FastAPI(title="Agentic RAG API")

class QueryRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        os.makedirs("./data", exist_ok=True)
        file_path = f"./data/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        ingest_docs()
        return {"status": "success", "filename": file.filename}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": str(e)})

@app.post("/ask")
async def ask_agent(req: QueryRequest):
    try:
        result = agent_app.invoke({"question": req.question})
        return {
            "answer": result["generation"],
            "source": result["source"],
            "relevance_passed": result.get("relevance", "N/A")
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": str(e)})