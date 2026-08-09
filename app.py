from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag_pipeline import KnowledgeBaseAssistant
from utils.logger import logger

app = FastAPI(
    title="AI Knowledge Base Assistant",
    description="Advanced RAG assistant for company documents",
    version="1.0.0"
)

assistant = KnowledgeBaseAssistant()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question about the company")


class Source(BaseModel):
    file: str
    page: int | None = None


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float


@app.get("/")
def home():
    return {"message": "AI Knowledge Base Assistant is running"}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QueryRequest):
    try:
        logger.info("Question received: %s", request.question)
        result = assistant.ask(request.question)
        return result
    except ValueError as e:
        logger.warning("Validation error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail="Something went wrong while processing the question.")
