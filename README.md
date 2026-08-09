# Week 05 - AI Knowledge Base Assistant

## Project

This project is an AI Knowledge Base Assistant built using an Advanced RAG pipeline.

It answers questions from company documents and improves retrieval using:

- Query Transformation
- Hybrid Search
- Reranking
- Structured Outputs
- Logging
- Error Handling
- FastAPI
- LLM-based answer generation

## Folder Structure

```text
Week-05-Advanced-RAG-Knowledge-Base/
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── .env.example
├── README.md
│
├── data/
│   ├── company_overview.txt
│   ├── employee_policies.txt
│   ├── product_information.txt
│   └── security_policy.txt
│
├── retrieval/
│   ├── __init__.py
│   ├── hybrid_search.py
│   └── reranker.py
│
├── utils/
│   ├── __init__.py
│   ├── document_loader.py
│   └── logger.py
│
└── logs/
    └── app.log
```

## 1. Create virtual environment

Windows PowerShell:

```powershell
python -m venv venv
venv\Scripts\activate
```

## 2. Install packages

```powershell
pip install -r requirements.txt
```

## 3. Create .env

Copy `.env.example` to `.env`.

Then add your Gemini API key:

```text
GOOGLE_API_KEY=your_actual_api_key
```

Never upload the real `.env` file to GitHub.

## 4. Run the application

```powershell
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## 5. Test the API

Use:

```text
POST /ask
```

Example request:

```json
{
  "question": "What should employees do if they notice a security incident?"
}
```

Example response:

```json
{
  "answer": "Employees should report suspected security incidents to the appropriate security or IT team.",
  "sources": [
    {
      "file": "employee_policies.txt",
      "page": 1
    },
    {
      "file": "security_policy.txt",
      "page": 1
    }
  ],
  "confidence": 0.92
}
```

## How the Advanced RAG pipeline works

```text
User Question
      |
      v
Query Transformation
      |
      v
Hybrid Search
(Vector Search + BM25 Keyword Search)
      |
      v
Candidate Documents
      |
      v
Cross-Encoder Reranking
      |
      v
Top Relevant Chunks
      |
      v
Gemini LLM
      |
      v
Structured JSON Output
      |
      v
Answer + Sources + Confidence
```

## Features

### Query Transformation

The user's question is rewritten into a better search query before retrieval.

### Hybrid Search

The system combines:

- Semantic/vector similarity
- BM25 keyword matching

This helps when a question contains both meaning-based and exact keywords.

### Reranking

A CrossEncoder reranker scores retrieved candidates again and keeps the most relevant chunks.

### Guardrails

The answer prompt instructs the model to:

- use only the retrieved company context
- avoid inventing facts
- say when information is unavailable
- provide a business-friendly answer

### Structured Output

The final answer follows a Pydantic schema:

```json
{
  "answer": "...",
  "confidence": 0.9
}
```

### Logging

Application activity and errors are stored in:

```text
logs/app.log
```

### Error Handling

The FastAPI endpoint handles:

- empty questions
- missing API keys
- missing documents
- unexpected application errors

## Suggested test questions

1. What departments does the company have?
2. What should employees do when they see a suspicious email?
3. Can employees share confidential information with unauthorized people?
4. What does the AI Knowledge Platform do?
5. What is the principle of least privilege?
6. What should an employee do after losing a company device?
7. Which team maintains software products?

## GitHub

Before pushing:

```powershell
git init
git add .
git commit -m "Week 05 Advanced RAG Knowledge Base Assistant"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Do not commit:

```text
.env
venv/
__pycache__/
logs/app.log
```

Add them to `.gitignore`.
