import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import Reranker
from utils.document_loader import load_documents
from utils.logger import logger

load_dotenv()


class FinalAnswer(BaseModel):
    answer: str = Field(description="Answer based only on the supplied company documents.")
    confidence: float = Field(description="Confidence from 0 to 1.")


class KnowledgeBaseAssistant:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is missing. Add it to the .env file.")

        self.llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0
        )

        self.answer_llm = self.llm.with_structured_output(FinalAnswer)

        self.embeddings = HuggingFaceEmbeddings(
            model_name=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

        documents = load_documents("data")
        if not documents:
            raise ValueError("No company documents found in the data folder.")

        self.retriever = HybridRetriever(documents, self.embeddings)
        self.reranker = Reranker()

        logger.info("Knowledge base loaded with %d chunks", len(documents))

    def transform_query(self, question: str) -> str:
        prompt = f"""
Rewrite the user's question into a clear search query for a company knowledge base.
Keep the original meaning. Do not add facts.

User question:
{question}

Return only the rewritten search query.
"""
        response = self.llm.invoke(prompt)
        return response.content.strip()

    def ask(self, question: str):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        transformed_query = self.transform_query(question)

        candidates = self.retriever.search(
            transformed_query,
            top_k=8
        )

        reranked = self.reranker.rerank(
            transformed_query,
            candidates,
            top_k=4
        )

        if not reranked:
            return {
                "answer": "I could not find relevant information in the company documents.",
                "sources": [],
                "confidence": 0.0
            }

        context_parts = []
        for item in reranked:
            doc = item["document"]
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            context_parts.append(
                f"Source: {source}, Page: {page}\n{doc.page_content}"
            )

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""
You are a company knowledge base assistant.

Rules:
1. Answer only from the provided context.
2. Do not invent information.
3. If the context does not contain the answer, say that the information is not available.
4. Give a short, clear answer.
5. The final answer must be suitable for a business user.

Context:
{context}

Question:
{question}
"""

        result = self.answer_llm.invoke(prompt)

        sources = []
        seen = set()

        for item in reranked:
            doc = item["document"]
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            key = (source, page)

            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": source,
                    "page": page
                })

        logger.info(
            "Question answered. transformed_query=%s sources=%s",
            transformed_query,
            len(sources)
        )

        return {
            "answer": result.answer,
            "sources": sources,
            "confidence": max(0.0, min(1.0, result.confidence))
        }
